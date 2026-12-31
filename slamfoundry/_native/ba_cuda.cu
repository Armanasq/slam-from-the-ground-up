// Bundle adjustment on the GPU. Bal is what slamfoundry.ba.solve needs at each iteration of a BAL problem, with the observations,
// the points and the normal equations kept on the device: per iteration only the cameras and the reduced system cross. Unformed
// (in the second half) is the reduced camera matrix that is never formed, for the conjugate gradients of any problem.
//
// Notation of ba.cpp: U, V, W, gc, gp are the blocks of H = J^T J and g = J^T r. Every sum of floats runs in a fixed
// order, so that two runs give the same bits: a list is cut into chunks of CHUNK terms, one thread adds up one chunk, and
// a second pass (fold) or the host adds up the chunks of a group. No thread adds to what another one writes.
#include "ba.h"
#include "cuda.h"
#include <cmath>
#include <vector>

constexpr int CHUNK = 64, THREADS = 128;
using ba::bal_observation, ba::inverse;

// A list of terms in groups (the observations of each camera, the pairs of each block): chunk q holds the terms
// chunk[q] .. chunk[q + 1] - 1, and group g the chunks group[g] .. group[g + 1] - 1.
struct Cut {
    int n = 0, groups = 0;
    int *chunk, *group;
};

struct State {
    double *T, *c, *X;                                       // (C, 16), (C, 3), (P, 3)
};

// The device arrays. Observations are in order of point, then camera: those of point p are start[p] .. start[p + 1] - 1.
struct Data {
    int C, P, m;
    State now, next;                                         // the current state, and the one a step tries
    int *cam, *pt, *start, *of_cam, *pairs;                  // of_cam: observations by camera; pairs: (k, l) by block
    double *z, *w;                                           // pixels, 1 / sigma
    Cut cams, blocks;
    double *J, *W, *Y;                                       // per observation: (r, Jc, Jp) 26, W and W V^-1 (9, 3)
    double *V, *gp, *Vi, *dp, *dc;
    double *part, *sum, *few;                                // sums of chunks, of groups, and of what the host folds
    int *singular;
};

#define EACH(i, n) const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= (n)) return
#define RUN_IN(block, n, kernel, ...) do { if ((n) > 0) { \
    kernel<<<((n) - 1) / (block) + 1, (block)>>>(__VA_ARGS__); check(cudaGetLastError(), #kernel); } } while (0)
#define RUN(n, kernel, ...) RUN_IN(THREADS, n, kernel, __VA_ARGS__)

static int chunks(int n) { return (n + CHUNK - 1) / CHUNK; }

// ---------------------------------------------------------------- the normal equations

__global__ void linearise(const Data d) {                                  // one thread per observation
    EACH(k, d.m);
    double *J = d.J + 26 * k, *W = d.W + 27 * k;
    bal_observation(d.now.T + 16 * d.cam[k], d.now.X + 3 * d.pt[k], d.now.c + 3 * d.cam[k], d.z + 2 * k, J, J + 2, J + 20);
    for (int i = 0; i < 26; ++i) J[i] *= d.w[k];
    for (int x = 0; x < 9; ++x)
        for (int y = 0; y < 3; ++y) W[3 * x + y] = J[2 + x] * J[20 + y] + J[11 + x] * J[23 + y];
}

__global__ void sum_cameras(const Data d) {                                // one per chunk and row x of (U, gc)
    EACH(i, 9 * d.cams.n);
    const int q = i / 9, x = i % 9;
    double s[10] = {};
    for (int j = d.cams.chunk[q]; j < d.cams.chunk[q + 1]; ++j) {
        const double *J = d.J + 26 * d.of_cam[j];
        for (int row = 0; row < 2; ++row) {
            const double *a = J + 2 + 9 * row;
            for (int y = 0; y < 9; ++y) s[y] += a[x] * a[y];
            s[9] += a[x] * J[row];
        }
    }
    for (int y = 0; y < 10; ++y) d.part[10 * i + y] = s[y];
}

__global__ void sum_points(const Data d) {                                 // one per point: V, gp
    EACH(p, d.P);
    double v[9] = {}, g[3] = {};
    for (int k = d.start[p]; k < d.start[p + 1]; ++k)
        for (int row = 0; row < 2; ++row) {
            const double *b = d.J + 26 * k + 20 + 3 * row, e = d.J[26 * k + row];
            for (int x = 0; x < 3; ++x) {
                for (int y = 0; y < 3; ++y) v[3 * x + y] += b[x] * b[y];
                g[x] += b[x] * e;
            }
        }
    for (int i = 0; i < 9; ++i) d.V[9 * p + i] = v[i];
    for (int i = 0; i < 3; ++i) d.gp[3 * p + i] = g[i];
}

BA_HD inline void larger(double &m, double v) { if (v > m || v != v) m = v; }  // the maximum, and NaN if there is one

__global__ void largest_of_points(const Data d) {                          // one per chunk of points: |gp|, diag V
    EACH(q, (d.P + CHUNK - 1) / CHUNK);
    double g = 0, h = 0;
    for (int p = q * CHUNK; p < (q + 1) * CHUNK && p < d.P; ++p)
        for (int x = 0; x < 3; ++x) larger(g, fabs(d.gp[3 * p + x])), larger(h, d.V[9 * p + 4 * x]);
    d.few[2 * q] = g;
    d.few[2 * q + 1] = h;
}

// Adds up the chunks of each group: one thread per group and entry of a block of `width` numbers.
__global__ void fold(const Cut cut, int width, const double *part, double *out) {
    EACH(i, cut.groups * width);
    double s = 0;
    for (int q = cut.group[i / width]; q < cut.group[i / width + 1]; ++q) s += part[q * width + i % width];
    out[i] = s;
}

// ---------------------------------------------------------------- the reduced system

BA_HD inline double damping(const double *v, int x, double mu, bool scaled) { return scaled ? mu * v[4 * x] : mu; }

__global__ void invert(const Data d, double mu, bool scaled) {             // one per point: (V + mu D)^-1
    EACH(p, d.P);
    double v[9];
    for (int i = 0; i < 9; ++i) v[i] = d.V[9 * p + i];
    for (int x = 0; x < 3; ++x) v[4 * x] += damping(d.V + 9 * p, x, mu, scaled);
    if (!inverse(v, d.Vi + 9 * p)) atomicOr(d.singular, 1);
}

__global__ void scale(const Data d) {                                      // one per observation: Y = W V^-1
    EACH(k, d.m);
    const double *W = d.W + 27 * k, *v = d.Vi + 9 * d.pt[k];
    for (int x = 0; x < 9; ++x)
        for (int y = 0; y < 3; ++y)
            d.Y[27 * k + 3 * x + y] = W[3 * x] * v[y] + W[3 * x + 1] * v[3 + y] + W[3 * x + 2] * v[6 + y];
}

__global__ void sum_rhs(const Data d) {                                    // one per chunk and row: Y gp
    EACH(i, 9 * d.cams.n);
    const int q = i / 9, x = i % 9;
    double s = 0;
    for (int j = d.cams.chunk[q]; j < d.cams.chunk[q + 1]; ++j) {
        const int k = d.of_cam[j];
        const double *y = d.Y + 27 * k + 3 * x, *g = d.gp + 3 * d.pt[k];
        s += y[0] * g[0] + y[1] * g[1] + y[2] * g[2];
    }
    d.part[i] = s;
}

__global__ void sum_blocks(const Data d) {                                 // one per chunk and row x of a block Y_k W_l^T
    EACH(i, 9 * d.blocks.n);
    const int q = i / 9, x = i % 9;
    double s[9] = {};
    for (int j = d.blocks.chunk[q]; j < d.blocks.chunk[q + 1]; ++j) {
        const double *y = d.Y + 27 * d.pairs[2 * j] + 3 * x, *w = d.W + 27 * d.pairs[2 * j + 1];
        const double y0 = y[0], y1 = y[1], y2 = y[2];
        for (int z = 0; z < 9; ++z) s[z] += y0 * w[3 * z] + y1 * w[3 * z + 1] + y2 * w[3 * z + 2];
    }
    for (int z = 0; z < 9; ++z) d.part[9 * i + z] = s[z];
}

// ---------------------------------------------------------------- the step

__global__ void substitute(const Data d) {                                 // one per point: dp and the point it leads to
    EACH(p, d.P);
    double b[3];
    for (int y = 0; y < 3; ++y) b[y] = -d.gp[3 * p + y];
    for (int k = d.start[p]; k < d.start[p + 1]; ++k) {
        const double *W = d.W + 27 * k, *dc = d.dc + 9 * d.cam[k];
        for (int x = 0; x < 9; ++x)
            for (int y = 0; y < 3; ++y) b[y] -= W[3 * x + y] * dc[x];
    }
    const double *v = d.Vi + 9 * p;
    for (int i = 0; i < 3; ++i) {
        const double s = v[3 * i] * b[0] + v[3 * i + 1] * b[1] + v[3 * i + 2] * b[2];
        d.dp[3 * p + i] = s;
        d.next.X[3 * p + i] = d.now.X[3 * p + i] + s;
    }
}

__global__ void sum_cost(const Data d, const State at, double *out) {      // one per chunk of observations: |r|^2 / 2
    EACH(q, (d.m + CHUNK - 1) / CHUNK);
    double s = 0;
    for (int k = q * CHUNK; k < (q + 1) * CHUNK && k < d.m; ++k) {
        double r[2];
        bal_observation(at.T + 16 * d.cam[k], at.X + 3 * d.pt[k], at.c + 3 * d.cam[k], d.z + 2 * k, r, nullptr, nullptr);
        r[0] *= d.w[k], r[1] *= d.w[k];
        s += 0.5 * (r[0] * r[0] + r[1] * r[1]);
    }
    out[q] = s;
}

__global__ void sum_model(const Data d, double mu, bool scaled, double *out) {        // one per chunk of points:
    EACH(q, (d.P + CHUNK - 1) / CHUNK);                                               // dp (mu D dp - gp) and |dp|^2
    double s = 0, n = 0;
    for (int p = q * CHUNK; p < (q + 1) * CHUNK && p < d.P; ++p)
        for (int x = 0; x < 3; ++x) {
            const double e = d.dp[3 * p + x];
            s += e * (damping(d.V + 9 * p, x, mu, scaled) * e - d.gp[3 * p + x]);
            n += e * e;
        }
    out[2 * q] = s;
    out[2 * q + 1] = n;
}

// ---------------------------------------------------------------- the reduced matrix that is never formed

// The kernels of ba::Unformed (core/ba.h): S p = U p - F (F^T p) with F = W L of each observation, V^-1 = L L^T. F (m, c, 3) is kept
// in the order of the cameras. Every sum is added term by term in the order the processor's class adds it, so that the card gives its
// bits: near the end of Levenberg-Marquardt the last bit of a step decides whether it is taken, and so how many products a solve
// takes. A sum is therefore one thread's, not chunks and a fold, and what can be done side by side is done first: one thread per
// observation writes its terms, then one thread per sum adds them up from memory in a line. N is c where it is 6 or 9, the two that
// ba.solve has, and 0 otherwise. A thread that adds up is long at work, so those kernels run in blocks of one warp: with few sums,
// larger blocks would leave most of the card idle.
constexpr int WARP = 32;

template <int N>
__global__ void make_f(int m, int width, const double *W, const double *L, const int *order, const int *to, double *F) {
    EACH(q, m);                                                            // one thread per observation
    const int c = N ? N : width;
    const double *w = W + size_t(order[q]) * c * 3, *l = L + 6 * size_t(to[q]);
    double *f = F + size_t(q) * c * 3;
    for (int a = 0; a < c; ++a) {
        f[3 * a] = w[3 * a] * l[0] + w[3 * a + 1] * l[1] + w[3 * a + 2] * l[3];
        f[3 * a + 1] = w[3 * a + 1] * l[2] + w[3 * a + 2] * l[4];
        f[3 * a + 2] = w[3 * a + 2] * l[5];
    }
}

// F F^T of each observation, its lower triangle row by row: (c (c + 1) / 2, m)
template <int N>
__global__ void own_terms(int m, int width, const double *F, double *v) {
    EACH(k, m);
    const int c = N ? N : width;
    const double *f = F + size_t(k) * c * 3;
    for (int a = 0, i = 0; a < c; ++a) {
        const double x = f[3 * a], y = f[3 * a + 1], z = f[3 * a + 2];
        for (int b = 0; b <= a; ++b, ++i) v[size_t(i) * m + k] = x * f[3 * b] + y * f[3 * b + 1] + z * f[3 * b + 2];
    }
}

// Per camera and entry of the lower triangle: D, which comes holding U, minus the sum of F F^T
__global__ void own_blocks(int n, int c, int m, const int *first, const double *v, double *D) {
    EACH(i, n);
    const int entries = c * (c + 1) / 2, x = i / entries;
    int a = 0, b = i % entries;
    while (b > a) b -= ++a;                                                // the row and column of the entry
    double *d = D + (size_t(x) * c + a) * c + b, s = *d;
    const double *u = v + size_t(i % entries) * m;
    for (int k = first[x]; k < first[x + 1]; ++k) s -= u[k];
    *d = s;
}

// Per point and component j: F^T p. The observations of point l are at[first[l]] .. in F, of the cameras cam[..]
template <int N>
__global__ void to_points(int n, int width, const int *first, const double *F, const int *at, const int *cam, const double *p, double *t) {
    EACH(i, n);
    const int c = N ? N : width, l = i / 3, j = i % 3;
    double s = 0;
    for (int o = first[l]; o < first[l + 1]; ++o) {
        const double *f = F + size_t(at[o]) * c * 3 + j, *y = p + size_t(cam[o]) * c;
        for (int a = 0; a < c; ++a) s += f[3 * a] * y[a];
    }
    t[i] = s;
}

// F t of each observation, row by row: (c, m)
template <int N>
__global__ void camera_terms(int m, int width, const double *F, const int *to, const double *t, double *v) {
    EACH(k, m);
    const int c = N ? N : width;
    const double *y = t + 3 * size_t(to[k]);
    const double y0 = y[0], y1 = y[1], y2 = y[2];
    for (int a = 0; a < c; ++a) {
        const double *f = F + (size_t(k) * c + a) * 3;
        v[size_t(a) * m + k] = f[0] * y0 + f[1] * y1 + f[2] * y2;
    }
}

// Per camera and row: s, which comes holding the start, minus the terms
__global__ void to_cameras(int n, int c, int m, const int *first, const double *v, double *s) {
    EACH(i, n);
    const int x = i / c;
    const double *u = v + size_t(i % c) * m;
    double left = s[i];
    for (int k = first[x]; k < first[x + 1]; ++k) left -= u[k];
    s[i] = left;
}

#define BY_WIDTH(block, n, kernel, ...) do { \
    if (c == 6) RUN_IN(block, n, kernel<6>, __VA_ARGS__); else if (c == 9) RUN_IN(block, n, kernel<9>, __VA_ARGS__); \
    else RUN_IN(block, n, kernel<0>, __VA_ARGS__); } while (0)

// ---------------------------------------------------------------- the host's side

// Cuts groups of the given sizes into chunks: the ends of the chunks, and the first chunk of each group.
static void cut(const std::vector<int> &sizes, std::vector<int> &chunk, std::vector<int> &group) {
    chunk.assign(1, 0), group.assign(1, 0);
    for (int n : sizes) {
        for (; n > 0; n -= CHUNK) chunk.push_back(chunk.back() + std::min(n, CHUNK));
        group.push_back(int(chunk.size()) - 1);
    }
}

// Where each group of a list starts, from the sizes.
static std::vector<int> starts(const std::vector<int> &sizes) {
    std::vector<int> at(sizes.size() + 1, 0);
    for (size_t i = 0; i < sizes.size(); ++i) at[i + 1] = at[i] + sizes[i];
    return at;
}

// A BAL problem on the card. One thread at a time may use it.
class Bal {
    Data d{};
    char *memory = nullptr;
    std::vector<int> row, col;                               // the cameras i <= j of each block of the reduced matrix
    std::vector<double> U, gc;                               // of the last linearise, (C, 9, 9) and (C, 9)
    double F = 0;
    int done = 0;                                            // 1 after linearise, 2 after reduce

    void need_done(int n) const {
        if (done < n) throw std::runtime_error(n == 1 ? "slamfoundry._native.ba_cuda: linearise comes first"
                                                      : "slamfoundry._native.ba_cuda: reduce comes first");
    }
    static void up(void *to, const void *from, size_t bytes) {
        check(cudaMemcpy(to, from, bytes, cudaMemcpyHostToDevice), "copy to the device");
    }
    static void down(void *to, const void *from, size_t bytes) {           // waits for the kernels, and sees their errors
        check(cudaMemcpy(to, from, bytes, cudaMemcpyDeviceToHost), "copy from the device");
    }
    static double total(const double *a, int n, int stride) {
        double s = 0;
        for (int i = 0; i < n; ++i) s += a[i * stride];
        return s;
    }

public:
    Bal(const Bal &) = delete;
    ~Bal() { cudaFree(memory); }

    Bal(const Doubles &T, const Doubles &X, const Doubles &c, const Doubles &z, const Doubles &s, const Ints &ci,
        const Ints &pj) {
        if (T.ndim() != 3 || X.ndim() != 2 || z.ndim() != 2) throw py::value_error("slamfoundry._native.ba_cuda: wrong shape");
        const Size C = T.shape(0), P = X.shape(0), m = z.shape(0);
        if (C < 1 || P < 1 || m < 1 || C > 5000 || P > (1 << 26) || m > (1 << 26))      // 81 per block and 27 m fit an int
            throw py::value_error("slamfoundry._native.ba_cuda: no cameras, points or observations, or too many");
        need(T, {C, 4, 4}, "T"); need(X, {P, 3}, "X"); need(c, {C, 3}, "c"); need(z, {m, 2}, "z"); need(s, {m}, "s");
        need(ci, {m}, "ci"); need(pj, {m}, "pj"); need_range(ci, C, "ci"); need_range(pj, P, "pj");
        const double *T_ = T.data(), *X_ = X.data(), *c_ = c.data(), *z_ = z.data(), *s_ = s.data();
        const int64_t *ci_ = ci.data(), *pj_ = pj.data();
        py::gil_scoped_release nogil;

        // Two counting sorts: by camera, then by point, which keeps the order of the first
        std::vector<int> per_cam(C, 0), per_pt(P, 0), by_cam(m), order(m), cam(m), pt(m), of_cam(m);
        for (Size k = 0; k < m; ++k) ++per_cam[ci_[k]], ++per_pt[pj_[k]];
        auto at = starts(per_cam);
        for (Size k = 0; k < m; ++k) by_cam[at[ci_[k]]++] = int(k);
        const auto start = starts(per_pt);
        at = start;
        for (int k : by_cam) order[at[pj_[k]]++] = k;
        std::vector<double> zs(2 * m), w(m);
        for (Size k = 0; k < m; ++k) {
            const int o = order[k];
            cam[k] = int(ci_[o]), pt[k] = int(pj_[o]), zs[2 * k] = z_[2 * o], zs[2 * k + 1] = z_[2 * o + 1], w[k] = 1.0 / s_[o];
        }
        at = starts(per_cam);
        for (Size k = 0; k < m; ++k) of_cam[at[cam[k]]++] = int(k);

        // The pairs (k, l) of observations of one point, k's camera <= l's, by block. Two of the same camera: both orders
        const auto each_pair = [&](auto f) {
            for (Size p = 0; p < P; ++p)
                for (int k = start[p]; k < start[p + 1]; ++k)
                    for (int l = start[p]; l < start[p + 1]; ++l)
                        if (cam[k] <= cam[l]) f(size_t(cam[k]) * C + cam[l], k, l);
        };
        int64_t n_pairs = 0;
        for (Size p = 0; p < P; ++p) n_pairs += int64_t(per_pt[p]) * per_pt[p];
        if (n_pairs > (int64_t(1) << 29)) throw std::runtime_error("slamfoundry._native.ba_cuda: too many pairs of observations");
        std::vector<int> per_block(size_t(C) * C, 0), sizes;
        each_pair([&](size_t b, int, int) { ++per_block[b]; });
        auto first = starts(per_block);
        std::vector<int> pairs(2 * size_t(first.back()));
        each_pair([&](size_t b, int k, int l) { const size_t q = first[b]++; pairs[2 * q] = k, pairs[2 * q + 1] = l; });
        for (size_t b = 0; b < per_block.size(); ++b)
            if (per_block[b]) sizes.push_back(per_block[b]), row.push_back(int(b / C)), col.push_back(int(b % C));
        std::vector<int> cc, cg, bc, bg;
        cut(per_cam, cc, cg);
        cut(sizes, bc, bg);

        d.C = int(C), d.P = int(P), d.m = int(m);
        d.cams.n = int(cc.size()) - 1, d.cams.groups = d.C, d.blocks.n = int(bc.size()) - 1, d.blocks.groups = int(row.size());
        const size_t parts = std::max<size_t>({90 * size_t(d.cams.n), 81 * size_t(d.blocks.n)});
        const size_t few = chunks(d.m) + 2 * size_t(chunks(d.P));
        size_t bytes = 0;
        for (bool place : {false, true}) {                   // once for the size, once for the addresses
            if (place) check(cudaMalloc(&memory, bytes), "allocate");
            bytes = 0;
            const auto room = [&](auto *&p, size_t n) {
                if (place) p = reinterpret_cast<std::remove_reference_t<decltype(p)>>(memory + bytes);
                bytes += (n * sizeof(*p) + 255) / 256 * 256;
            };
            for (State *x : {&d.now, &d.next}) room(x->T, 16 * C), room(x->c, 3 * C), room(x->X, 3 * P);
            room(d.cam, m), room(d.pt, m), room(d.start, P + 1), room(d.of_cam, m), room(d.pairs, pairs.size());
            room(d.z, 2 * m), room(d.w, m);
            room(d.cams.chunk, cc.size()), room(d.cams.group, cg.size());
            room(d.blocks.chunk, bc.size()), room(d.blocks.group, bg.size());
            room(d.J, 26 * m), room(d.W, 27 * m), room(d.Y, 27 * m);
            room(d.V, 9 * P), room(d.gp, 3 * P), room(d.Vi, 9 * P), room(d.dp, 3 * P), room(d.dc, 9 * C);
            room(d.part, parts), room(d.sum, std::max(90 * C, Size(81) * d.blocks.groups)), room(d.few, few);
            room(d.singular, 1);
        }
        try {
            check(cudaMemset(memory, 0, bytes), "clear");    // so that nothing here depends on what was there before
            const auto put = [](auto *to, const auto &from) { up(to, from.data(), from.size() * sizeof(from[0])); };
            up(d.now.T, T_, 16 * C * sizeof(double)), up(d.now.c, c_, 3 * C * sizeof(double)), up(d.now.X, X_, 3 * P * sizeof(double));
            put(d.cam, cam), put(d.pt, pt), put(d.start, start), put(d.of_cam, of_cam), put(d.pairs, pairs);
            put(d.z, zs), put(d.w, w);
            put(d.cams.chunk, cc), put(d.cams.group, cg), put(d.blocks.chunk, bc), put(d.blocks.group, bg);
            RUN(chunks(d.m), sum_cost, d, d.now, d.few);
            std::vector<double> f(chunks(d.m));
            down(f.data(), d.few, f.size() * sizeof(double));
            F = total(f.data(), chunks(d.m), 1);
        } catch (...) {
            cudaFree(memory);                                // no destructor runs when a constructor throws
            throw;
        }
    }

    double cost() const { return F; }                        // of the current state

    // The normal equations at the current state. Returns U, gc and the largest |gp| and diagonal entry of V.
    py::tuple linearise() {
        U.resize(81 * d.C), gc.resize(9 * d.C);
        double g = 0, h = 0;
        {
            py::gil_scoped_release nogil;
            RUN(d.m, ::linearise, d);
            RUN(9 * d.cams.n, sum_cameras, d);
            RUN(90 * d.C, fold, d.cams, 90, d.part, d.sum);
            RUN(d.P, sum_points, d);
            RUN(chunks(d.P), largest_of_points, d);
            std::vector<double> u(90 * d.C), f(2 * chunks(d.P));
            down(u.data(), d.sum, u.size() * sizeof(double));
            down(f.data(), d.few, f.size() * sizeof(double));
            for (int i = 0; i < 9 * d.C; ++i) {
                std::copy_n(&u[10 * i], 9, &U[9 * i]);
                gc[i] = u[10 * i + 9];
            }
            for (size_t q = 0; q < f.size(); q += 2) larger(g, f[q]), larger(h, f[q + 1]);
        }
        done = 1;
        return py::make_tuple(py::array_t<double>({Size(d.C), Size(9), Size(9)}, U.data()),
                              py::array_t<double>({Size(d.C), Size(9)}, gc.data()), g, h);
    }

    // S (9 C, 9 C) and the right-hand side, as ba.cpp's schur gives them, for H + mu D: D = diag(H) (scaled) or 1.
    py::tuple reduce(double mu, bool scaled) {
        need_done(1);
        const Size N = 9 * Size(d.C);
        py::array_t<double> S({N, N}), rhs({N});
        double *S_ = S.mutable_data(), *b = rhs.mutable_data();
        int singular = 0;
        {
            py::gil_scoped_release nogil;
            check(cudaMemset(d.singular, 0, sizeof(int)), "clear");
            RUN(d.P, invert, d, mu, scaled);
            RUN(d.m, scale, d);
            RUN(9 * d.cams.n, sum_rhs, d);
            RUN(9 * d.C, fold, d.cams, 9, d.part, d.sum);
            down(b, d.sum, N * sizeof(double));
            RUN(9 * d.blocks.n, sum_blocks, d);
            RUN(81 * d.blocks.groups, fold, d.blocks, 81, d.part, d.sum);
            std::vector<double> B(81 * row.size());
            down(B.data(), d.sum, B.size() * sizeof(double));
            down(&singular, d.singular, sizeof(int));
            std::fill_n(S_, N * N, 0.0);
            for (Size i = 0; i < N; ++i) {
                const double *u = &U[9 * i];
                double *at = S_ + i * N + i / 9 * 9;
                b[i] -= gc[i];
                for (int y = 0; y < 9; ++y) at[y] = u[y];
                at[i % 9] += scaled ? mu * u[i % 9] : mu;
            }
            for (size_t q = 0; q < row.size(); ++q)
                for (int x = 0; x < 9; ++x)
                    for (int y = 0; y < 9; ++y) {
                        const Size i = 9 * row[q] + x, j = 9 * col[q] + y;
                        if (i > j) continue;                 // the upper triangle, and its copy
                        S_[i * N + j] -= B[81 * q + 9 * x + y];
                        S_[j * N + i] = S_[i * N + j];
                    }
        }
        if (singular) {
            PyErr_SetString(py::module_::import("numpy.linalg").attr("LinAlgError").ptr(),
                            "a point's block is not positive definite");
            throw py::error_already_set();
        }
        done = 2;
        return py::make_tuple(S, rhs);
    }

    // The step dp of the points that belongs to the step dc of the cameras, and the state after both, whose cameras are
    // T, c. Returns the cost there, dp (mu D dp - gp) and |dp|^2. The mu is that of the last reduce.
    py::tuple step(const Doubles &dc, const Doubles &T, const Doubles &c, double mu, bool scaled) {
        need_done(2);
        need(dc, {9 * Size(d.C)}, "dc"); need(T, {d.C, 4, 4}, "T"); need(c, {d.C, 3}, "c");
        const double *dc_ = dc.data(), *T_ = T.data(), *c_ = c.data();
        const int a = chunks(d.m), b = chunks(d.P);
        std::vector<double> f(a + 2 * b);
        {
            py::gil_scoped_release nogil;
            up(d.dc, dc_, 9 * d.C * sizeof(double)), up(d.next.T, T_, 16 * d.C * sizeof(double));
            up(d.next.c, c_, 3 * d.C * sizeof(double));
            RUN(d.P, substitute, d);
            RUN(a, sum_cost, d, d.next, d.few);
            RUN(b, sum_model, d, mu, scaled, d.few + a);
            down(f.data(), d.few, f.size() * sizeof(double));
        }
        return py::make_tuple(total(&f[0], a, 1), total(&f[a], b, 2), total(&f[a + 1], b, 2));
    }

    void accept() { std::swap(d.now, d.next); }              // the state of the last step becomes the current one

    // Per point, (P, 3) each: the current state, gp and diag V of the last linearise, dp of the last step (0 before).
    py::tuple points() const {
        const Size P = d.P;
        py::array_t<double> X({P, Size(3)}), g({P, Size(3)}), h({P, Size(3)}), dp({P, Size(3)});
        std::vector<double> V(9 * P);
        down(X.mutable_data(), d.now.X, 3 * P * sizeof(double)), down(g.mutable_data(), d.gp, 3 * P * sizeof(double));
        down(V.data(), d.V, 9 * P * sizeof(double)), down(dp.mutable_data(), d.dp, 3 * P * sizeof(double));
        for (Size i = 0; i < 3 * P; ++i) h.mutable_data()[i] = V[i / 3 * 9 + i % 3 * 4];
        return py::make_tuple(X, g, h, dp);
    }
};

// The card's form of ba::Unformed, bound as the processor's is (ba.h), which checks the input, numbers the factors and lets one
// thread in at a time. The observations are grouped here, once; W and the vectors cross, F stays on the card. The blocks of the
// points and cameras are factorised, and U p and the conjugate gradients run, on the processor in its own code; the card takes
// the sums over observations. All of its memory is taken when this is made and kept until the object goes.
class CardUnformed {
    template <class T>
    struct Own : Device<T> {                                 // Device is made to live as long as the process, this is not
        ~Own() { cudaFree(this->p); }
    };
    Size C, c, m, P;
    const double *U = nullptr;
    const bool *free = nullptr;
    std::vector<double> D, L, y, s;                          // factors of the cameras' and the points' blocks, -L^T gp, U p or -gc
    std::vector<int64_t> to;                                 // the point of each observation, in the order of the cameras
    Own<double> F, l, in, t, out, v;                         // in: p; t: F^T p, or -L^T gp; v: W, then the terms of a sum
    Own<int> order_, to_, at_, cam_, first_, seen_;

    // s[i] minus the sum of F_q t over the observations q of camera i, into q
    void gather_cameras(double *q) {
        out.put(s.data(), C * c);
        v.room(m * c);                                       // as much as this use takes; the array never shrinks
        BY_WIDTH(THREADS, int(m), camera_terms, int(m), int(c), F.p, to_.p, t.p, v.p);
        RUN_IN(WARP, int(C * c), to_cameras, int(C * c), int(c), int(m), first_.p, v.p, out.p);
        out.get(q, C * c);
    }

public:
    static constexpr const char *module = "slamfoundry._native.ba_cuda";

    CardUnformed(Size C, Size c, Size m, Size P, const int64_t *cam, const int64_t *pt) : C(C), c(c), m(m), P(P), to(m) {
        // the kernels count in int
        if (C > (1 << 22) || m > (1 << 26) || P > (1 << 26)) throw py::value_error(std::string(module) + ": too many for the card");
        std::vector<Size> first, order, seen, at;
        ba::group(cam, m, C, first, order);
        for (Size q = 0; q < m; ++q) to[q] = pt[order[q]];
        ba::group(to.data(), m, P, seen, at);
        std::vector<int> of(m), cameras(m);
        for (Size i = 0; i < C; ++i) std::fill(of.begin() + first[i], of.begin() + first[i + 1], int(i));
        for (Size o = 0; o < m; ++o) cameras[o] = of[at[o]];
        const auto put = [](Own<int> &d, const auto &h) { d.put(std::vector<int>(h.begin(), h.end()).data(), h.size()); };
        put(order_, order), put(to_, to), put(at_, at), put(cam_, cameras), put(first_, first), put(seen_, seen);
        D.resize(C * c * c), L.resize(6 * P), y.resize(3 * P), s.resize(C * c);
        F.room(m * c * 3), l.room(6 * P), in.room(C * c), t.room(3 * P), out.room(C * c * c);
        v.room(m * std::max(3 * c, c * (c + 1) / 2));
    }

    bool factor(const threads::Team &, const double *U, const double *Vi, const double *W, const bool *free) {
        this->U = U, this->free = free;
        bool good = true;
        for (Size p = 0; p < P; ++p) good &= ba::point_cholesky(Vi + 9 * p, &L[6 * p]);
        l.put(L.data(), L.size());
        v.put(W, m * c * 3);
        BY_WIDTH(THREADS, int(m), make_f, int(m), int(c), v.p, l.p, order_.p, to_.p, F.p);
        out.put(U, C * c * c);
        v.room(m * c * (c + 1) / 2);
        BY_WIDTH(THREADS, int(m), own_terms, int(m), int(c), F.p, v.p);
        RUN_IN(WARP, int(C * c * (c + 1) / 2), own_blocks, int(C * c * (c + 1) / 2), int(c), int(m), first_.p, v.p, out.p);
        out.get(D.data(), D.size());
        for (Size i = 0; i < C; ++i) good &= ba::camera_cholesky(c, &D[i * c * c], free + i * c);
        return good;
    }

    void rhs(const threads::Team &, const double *gc, const double *gp, double *b) {
        for (Size p = 0; p < P; ++p) {                       // -L^T gp: what is taken away from -gc
            const double *f = &L[6 * p], *g = gp + 3 * p;
            y[3 * p] = -(f[0] * g[0] + f[1] * g[1] + f[3] * g[2]), y[3 * p + 1] = -(f[2] * g[1] + f[4] * g[2]);
            y[3 * p + 2] = -(f[5] * g[2]);
        }
        t.put(y.data(), y.size());
        for (Size a = 0; a < C * c; ++a) s[a] = -gc[a];
        gather_cameras(b);
    }

    void product(const double *p, double *q) {
        for (Size i = 0; i < C; ++i)
            for (Size a = 0; a < c; ++a) {
                double x = 0;
                for (Size b = 0; b < c; ++b) x += U[(i * c + a) * c + b] * p[i * c + b];
                s[i * c + a] = x;
            }
        in.put(p, C * c);
        BY_WIDTH(WARP, int(3 * P), to_points, int(3 * P), int(c), seen_.p, F.p, at_.p, cam_.p, in.p, t.p);
        gather_cameras(q);
        for (Size a = 0; a < C * c; ++a)
            if (!free[a]) q[a] = 0.0;
    }

    ba::Solved solve(const threads::Team &, const double *b, double eta, Size most, double *x) {
        return ba::conjugate_gradients(C, c, D.data(), free, b, eta, most, x, [this](const double *p, double *q) { product(p, q); });
    }
};

PYBIND11_MODULE(ba_cuda, mod) {
    def_unformed<CardUnformed>(mod);
    py::class_<Bal>(mod, "Bal")
        .def(py::init<const Doubles &, const Doubles &, const Doubles &, const Doubles &, const Doubles &, const Ints &,
                      const Ints &>(), py::arg("T"), py::arg("X"), py::arg("c"), py::arg("z"), py::arg("s"), py::arg("ci"),
             py::arg("pj"))
        .def("cost", &Bal::cost)
        .def("linearise", &Bal::linearise)
        .def("reduce", &Bal::reduce, py::arg("mu"), py::arg("scaled"))
        .def("step", &Bal::step, py::arg("dc"), py::arg("T"), py::arg("c"), py::arg("mu"), py::arg("scaled"))
        .def("accept", &Bal::accept)
        .def("points", &Bal::points);
}
