// Depth images and scans into a distance map, and the mesh of its surface: the twins of slamfoundry.tsdf.tangent_planes, _touched, _fuse,
// _beams and _surface. The sums run in the same order as in NumPy, so the results are equal bit for bit.
#include "threads.h"
#include "tsdf.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
using Dense = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Any = py::array_t<double, py::array::forcecast>;                    // any strides
using Mask = py::array_t<bool, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using Store = py::array_t<float, py::array::c_style>;                     // changed in place, so never converted
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;

static void need(bool ok, const char *what) {
    if (!ok) throw py::value_error(what);
}

// out += c a, for n numbers
static void add(double *__restrict out, const double *__restrict a, double c, int64_t n) {
    for (int64_t i = 0; i < n; ++i) out[i] += c * a[i];
}

__attribute__((flatten)) static py::tuple tangent_planes(const Dense &depth, double fx, double fy, double cx, double cy, int r) {
    need(depth.ndim() == 2, "a depth image (H, W) is needed");
    need(r >= 1 && r < 100, "the window has to have 1 to 99 pixels to each side");
    const int64_t H = depth.shape(0), W = depth.shape(1), n = H * W;
    Dense normal({H, W, int64_t(3)}), cosine({H, W});
    const double *z = depth.data();
    double *M = normal.mutable_data(), *C = cosine.mutable_data();
    if (!n) return py::make_tuple(normal, cosine);          // no pixel: the windows below would index empty vectors
    const threads::Team team;
    py::gil_scoped_release nogil;
    std::fill(M, M + 3 * n, 0.0);
    std::fill(C, C + n, 0.0);
    // The rows from `from` to `to`; each row is that of one sweep over the whole image, whatever the cut.
    team.chunks(H, 1 << 30, [&](int64_t, int64_t from, int64_t to) {
    // sums along the rows: of the mask times 1, du, du^2, and of the inverse depth times 1, du; of the last 2 r + 1 rows
    const int64_t kept = 2 * r + 1;
    std::vector<double> along[5], one(W + 2 * r), inverse(W + 2 * r);
    for (auto &a : along) a.resize(kept * W);
    auto sum_row = [&](int64_t y) {
        for (int64_t x = 0; x < W; ++x) {
            const double d = z[y * W + x];
            const bool seen = d > 0 && d < INFINITY;
            one[x + r] = seen, inverse[x + r] = seen ? 1.0 / d : 0.0;
        }
        const int64_t at = y % kept * W;
        for (auto &a : along) std::fill_n(&a[at], W, 0.0);
        for (int k = 0; k <= 2 * r; ++k) {
            const double c = k - r;
            add(&along[0][at], &one[k], 1.0, W);
            add(&along[3][at], &inverse[k], 1.0, W);
            if (k == r) continue;
            add(&along[1][at], &one[k], c, W);
            add(&along[2][at], &one[k], c * c, W);
            add(&along[4][at], &inverse[k], c, W);
        }
    };
    constexpr int of[9] = {0, 1, 0, 2, 1, 0, 3, 4, 3}, power[9] = {0, 0, 1, 0, 1, 2, 0, 0, 1};
    std::vector<double> sums[9];                                          // n, u, w, uu, uw, ww, r, ru, rw of one row of pixels
    const double full = kept * kept;
    for (int64_t y = std::max<int64_t>(from - r, 0); y < std::min<int64_t>(from + r, H); ++y) sum_row(y);
    for (int64_t y = from; y < to; ++y) {
        if (y + r < H) sum_row(y + r);
        for (int s = 0; s < 9; ++s) {
            sums[s].assign(W, 0.0);
            for (int64_t t = std::max<int64_t>(y - r, 0); t <= std::min(y + r, H - 1); ++t) {
                const double c = t - y;
                if (power[s] == 0 || t != y) add(sums[s].data(), &along[of[s]][t % kept * W], power[s] == 0 ? 1.0 : power[s] == 1 ? c : c * c, W);
            }
        }
        for (int64_t x = 0; x < W; ++x) {
            const double d = z[y * W + x], count = sums[0][x];
            if (!(d > 0 && d < INFINITY) || count < full / 2) continue;
            const double u = sums[1][x], w = sums[2][x], q = sums[6][x];
            const double uu = sums[3][x] - u * u / count, uw = sums[4][x] - u * w / count, ww = sums[5][x] - w * w / count;
            const double qu = sums[7][x] - u * q / count, qw = sums[8][x] - w * q / count, det = uu * ww - uw * uw;
            const double a = (ww * qu - uw * qw) / det, b = (uu * qw - uw * qu) / det, c = (q - a * u - b * w) / count;
            const double nx = a * fx, ny = b * fy, nz = c - a * (double(x) - cx) - b * (double(y) - cy);
            const double size = std::sqrt(nx * nx + ny * ny + nz * nz), p = (double(x) - cx) / fx, s = (double(y) - cy) / fy;
            double *m = M + 3 * (y * W + x);
            m[0] = nx / size, m[1] = ny / size, m[2] = nz / size;
            C[y * W + x] = std::max(c / (size * std::sqrt(p * p + s * s + 1)), 0.0);
        }
    }
    });
    py::gil_scoped_acquire gil;
    return py::make_tuple(normal, cosine);
}

static const double *pose(const Dense &T) {
    need(T.ndim() == 2 && T.shape(0) == 4 && T.shape(1) == 4, "a pose (4, 4) is needed");
    return T.data();
}

static Index touched(const Dense &depth, const Mask &used, const Dense &T_WC, double fx, double fy, double cx, double cy, double trunc,
                     double size) {
    need(depth.ndim() == 2 && used.ndim() == 2 && used.shape(0) == depth.shape(0) && used.shape(1) == depth.shape(1),
         "a depth image (H, W) and a mask of its size are needed");
    const double *T = pose(T_WC), *Z = depth.data();
    const bool *use = used.data();
    const int64_t H = depth.shape(0), W = depth.shape(1);
    constexpr int64_t PIXELS = 16384;
    std::vector<std::vector<int64_t>> part((H * W + PIXELS - 1) / PIXELS);
    std::vector<int64_t> keys;
    std::atomic<bool> fits{true};
    const threads::Team team;
    const auto unique = [](std::vector<int64_t> &k) {
        std::sort(k.begin(), k.end());
        k.erase(std::unique(k.begin(), k.end()), k.end());
    };
    {
        py::gil_scoped_release nogil;
        team.chunks(H * W, PIXELS, [&](int64_t chunk, int64_t from, int64_t to) {
            std::vector<int64_t> &mine = part[chunk], now, before;       // most rays pass through the blocks of the one before
            for (int64_t p = from; p < to && fits; ++p) {
                if (!use[p]) continue;
                const double x = (double(p % W) - cx) / fx, y = (double(p / W) - cy) / fy, z = Z[p];
                const double near = std::max(z - trunc, 0.0), far = z + trunc;
                double o[3], e[3];
                for (int a = 0; a < 3; ++a) {
                    const double r = x * T[4 * a] + y * T[4 * a + 1] + T[4 * a + 2];
                    o[a] = (T[4 * a + 3] + r * near) / size, e[a] = (T[4 * a + 3] + r * far) / size;
                }
                now.clear();
                if (!walk(o, e, [&](const int64_t *c) { now.push_back(pack(c)); })) fits = false;
                for (int64_t k : now)
                    if (std::find(before.begin(), before.end(), k) == before.end()) mine.push_back(k);
                std::swap(now, before);
            }
            unique(mine);
        });
        for (const auto &mine : part) keys.insert(keys.end(), mine.begin(), mine.end());
        unique(keys);
    }
    need(fits, "a point is not finite, or a block index is not below 2^20");
    return Index(keys.size(), keys.data());
}

static void fuse(Store &D, Store &G, const Index &at, const Index &blocks, double v, double trunc, const Dense &T_WC, double fx, double fy,
                 double cx, double cy, const Dense &depth, const Any &normal, const Dense &offset, const Dense &weight) {
    need(D.ndim() == 4 && G.ndim() == 4 && G.shape(0) == D.shape(0), "distances and weights (n, 8, 8, 8) are needed");
    for (int a = 1; a < 4; ++a) need(D.shape(a) == N && G.shape(a) == N, "distances and weights (n, 8, 8, 8) are needed");
    need(at.ndim() == 1 && blocks.ndim() == 2 && blocks.shape(0) == at.shape(0) && blocks.shape(1) == 3, "a place and an index (3,) per block are needed");
    need(depth.ndim() == 2 && normal.ndim() == 3 && normal.shape(2) == 3 && offset.ndim() == 2 && weight.ndim() == 2, "images of one size are needed");
    const int64_t H = depth.shape(0), W = depth.shape(1), n = at.shape(0);
    need(normal.shape(0) == H && normal.shape(1) == W && offset.shape(0) == H && offset.shape(1) == W && weight.shape(0) == H && weight.shape(1) == W,
         "images of one size are needed");
    for (int64_t b = 0; b < n; ++b) need(at.data()[b] >= 0 && at.data()[b] < D.shape(0), "a place is outside the map");
    const double *T = pose(T_WC), *Z = depth.data(), *Q = offset.data(), *w = weight.data();
    const auto m = normal.unchecked<3>();
    float *dist = D.mutable_data(), *total = G.mutable_data();
    std::vector<char> taken(D.shape(0), 0);
    bool distinct = true;                                              // two blocks in one place could not run at the same time
    for (int64_t b = 0; b < n; ++b) distinct &= !taken[at.data()[b]], taken[at.data()[b]] = 1;
    const threads::Team team;
    py::gil_scoped_release nogil;
    const auto part = [&](int64_t, int64_t from, int64_t to) {
    for (int64_t b = from; b < to; ++b) {
        double A[3][3][N];                                                // axis of the block, camera axis, voxel
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < N; ++i) {
                const double x = (double(blocks.data()[3 * b + a] * N + i) + 0.5) * v - T[4 * a + 3];
                for (int c = 0; c < 3; ++c) A[a][c][i] = x * T[4 * a + c];
            }
        float *d = dist + at.data()[b] * N * N * N, *g = total + at.data()[b] * N * N * N;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                const double x0 = A[0][0][i] + A[1][0][j], y0 = A[0][1][i] + A[1][1][j], z0 = A[0][2][i] + A[1][2][j];
                for (int k = 0; k < N; ++k, ++d, ++g) {
                    const double x = x0 + A[2][0][k], y = y0 + A[2][1][k], z = z0 + A[2][2][k];
                    if (!(z > 0)) continue;
                    const double col = fx * x / z + cx + 0.5, row = fy * y / z + cy + 0.5;
                    if (!(col >= 0 && col < W && row >= 0 && row < H)) continue;
                    const int64_t u = int64_t(col), s = int64_t(row), p = s * W + u;
                    if (!(w[p] > 0) || !(Z[p] - z >= -trunc)) continue;
                    const double e = Q[p] - (x * m(s, u, 0) + y * m(s, u, 1) + z * m(s, u, 2));
                    if (!(e >= -trunc)) continue;
                    const double sum = double(*g) + w[p];
                    *d = float((double(*d) * double(*g) + std::min(e, trunc) * w[p]) / sum);
                    *g = float(sum);
                }
            }
    }
    };
    if (distinct) team.chunks(n, 64, part);
    else part(0, 0, n);
}

// The sums of the voxels, in the order in which they were first seen, and a hash table of their places.
struct Sum { int64_t key; double d, w; };
struct Sums {
    std::vector<Sum> all;
    std::vector<int64_t> table = std::vector<int64_t>(4096, -1);          // places in all; a power of 2, at most half full

    size_t slot(int64_t key) const {
        const size_t mask = table.size() - 1;
        size_t s = (uint64_t(key) * 0x9E3779B97F4A7C15u >> 32) & mask;
        while (table[s] >= 0 && all[table[s]].key != key) s = (s + 1) & mask;
        return s;
    }
    void add(int64_t key, double d, double w) {
        size_t s = slot(key);
        if (table[s] < 0) {
            table[s] = int64_t(all.size());
            all.push_back({key, 0.0, 0.0});
            if (2 * all.size() > table.size()) {
                table.assign(2 * table.size(), -1);
                for (size_t k = 0; k < all.size(); ++k) table[slot(all[k].key)] = int64_t(k);
                s = slot(key);
            }
        }
        Sum &sum = all[table[s]];
        sum.d += d;
        sum.w += w;
    }
    void sort() {
        std::sort(all.begin(), all.end(), [](const Sum &a, const Sum &b) { return a.key < b.key; });
    }
};

struct Beams {
    const double *start, *end, *points, *beam, *normal, *weight;          // (n, 3), weight (n,)
    int64_t n;
    double v, trunc;
};

// Calls add(key, w d, w) for every voxel that beam i changes. False: it cannot be walked.
template <class F> static inline bool cast_beam(const Beams &in, int64_t i, F add) {
    const double v = in.v, trunc = in.trunc;
    double o[3], e[3];
    for (int a = 0; a < 3; ++a) o[a] = in.start[3 * i + a] / v, e[a] = in.end[3 * i + a] / v;
    const double *p = in.points + 3 * i, *b = in.beam + 3 * i, *m = in.normal + 3 * i;
    const double w = in.weight[i];
    return walk(o, e, [&](const int64_t *c) {
        const double x = p[0] - (double(c[0]) + 0.5) * v, y = p[1] - (double(c[1]) + 0.5) * v, z = p[2] - (double(c[2]) + 0.5) * v;
        const double d = x * m[0] + y * m[1] + z * m[2];
        if (d >= -trunc && x * b[0] + y * b[1] + z * b[2] >= -trunc) add(pack(c), w * std::min(d, trunc), w);
    });
}

// The two ways are functions of their own, and flattened: in one large function GCC ran out of its allowance for inlining, and
// one thread took 11 % longer.
__attribute__((noinline, flatten)) static bool sum_in_turn(const Beams in, Sums &sums) {
    for (int64_t i = 0; i < in.n; ++i)
        if (!cast_beam(in, i, [&](int64_t key, double d, double w) { sums.add(key, d, w); })) return false;
    sums.sort();
    return true;
}

// With threads, the voxels are divided into SHARDS ranges of keys: the beams are first walked in chunks, which note what each
// visit adds, and each range then adds its notes in the order of the points.
constexpr int SHARDS = 16;
__attribute__((noinline, flatten)) static bool sum_in_ranges(const Beams in, const threads::Team &team, std::array<Sums, SHARDS> &shard) {
    constexpr int64_t POINTS = 4096;
    std::vector<int64_t> sample, bound(SHARDS - 1, 0);                    // ranges of about equal numbers of end points
    for (int64_t i = 0; i < in.n; i += 64) {
        int64_t c[3];
        bool ok = true;
        for (int a = 0; a < 3; ++a) {
            const double x = in.end[3 * i + a] / in.v;
            ok = ok && std::fabs(x) < OFF;
            if (ok) c[a] = int64_t(std::floor(x));
        }
        if (ok) sample.push_back(pack(c));
    }
    std::sort(sample.begin(), sample.end());
    if (!sample.empty())
        for (int s = 1; s < SHARDS; ++s) bound[s - 1] = sample[sample.size() * s / SHARDS];
    std::vector<std::array<std::vector<Sum>, SHARDS>> notes((in.n + POINTS - 1) / POINTS);
    std::atomic<bool> fits{true};
    team.chunks(in.n, POINTS, [&](int64_t chunk, int64_t from, int64_t to) {
        for (int64_t i = from; i < to && fits; ++i)
            if (!cast_beam(in, i, [&](int64_t key, double d, double w) {
                    notes[chunk][std::upper_bound(bound.begin(), bound.end(), key) - bound.begin()].push_back({key, d, w});
                }))
                fits = false;
    });
    team.chunks(SHARDS, 1, [&](int64_t s, int64_t, int64_t) {
        for (const auto &chunk : notes)
            for (const Sum &x : chunk[s]) shard[s].add(x.key, x.d, x.w);
        shard[s].sort();
    });
    return fits;
}

// Per voxel the weighted mean distance to the planes through the points P with direction m, over the beams that pass through it
// between start and end, and the sum of the weights. Keys sorted.
static py::tuple beams(const Dense &start, const Dense &end, const Dense &points, const Dense &beam, const Dense &normal,
                       const Dense &weight, double v, double trunc) {
    const int64_t n = weight.size();
    need(weight.ndim() == 1, "a weight per point is needed");
    for (const Dense *a : {&start, &end, &points, &beam, &normal})
        need(a->ndim() == 2 && a->shape(0) == n && a->shape(1) == 3, "arrays (n, 3) are needed");
    const Beams in{start.data(), end.data(), points.data(), beam.data(), normal.data(), weight.data(), n, v, trunc};
    std::array<Sums, SHARDS> shard;                                       // with one thread only the first
    bool fits;
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        fits = team.size() == 1 ? sum_in_turn(in, shard[0]) : sum_in_ranges(in, team, shard);
    }
    need(fits, "a point is not finite, or a voxel index is not below 2^20");
    size_t count = 0, k = 0;
    for (const Sums &s : shard) count += s.all.size();
    Index keys(count);
    Dense mean(count), total(count);
    for (const Sums &s : shard)
        for (const Sum &x : s.all)
            keys.mutable_data()[k] = x.key, mean.mutable_data()[k] = x.d / x.w, total.mutable_data()[k] = x.w, ++k;
    return py::make_tuple(keys, mean, total);
}

// The sorted set of cut edges, a bit for each of the 3 N^3 edges that start in a block. An edge is numbered block * 3 N^3 + voxel * 3 + axis.
struct Edges {
    static constexpr int WORDS = 3 * N * N * N / 64;
    std::vector<uint64_t> bits;
    std::vector<int64_t> before;                                          // edges in the words before each

    bool add(int64_t e) {                                                 // whether it is new
        uint64_t &w = bits[e / 64], bit = uint64_t(1) << e % 64;
        const bool fresh = !(w & bit);
        w |= bit;
        return fresh;
    }
    void count() {
        before.resize(bits.size());
        int64_t n = 0;
        for (size_t i = 0; i < bits.size(); ++i) before[i] = n, n += __builtin_popcountll(bits[i]);
    }
    int64_t place(int64_t e) const { return before[e / 64] + __builtin_popcountll(bits[e / 64] & ((uint64_t(1) << e % 64) - 1)); }
};

// Marching cubes. count (256,) and table (256, 5, 3, 2) are those of tsdf._triangles.
static py::tuple surface(const Floats &D, const Floats &G, const Index &at, const Index &blocks, double v, float min_weight, const Index &count,
                         const Index &table) {
    need(D.ndim() == 4 && G.ndim() == 4 && G.shape(0) == D.shape(0), "distances and weights (n, 8, 8, 8) are needed");
    for (int a = 1; a < 4; ++a) need(D.shape(a) == N && G.shape(a) == N, "distances and weights (n, 8, 8, 8) are needed");
    need(at.ndim() == 1 && blocks.ndim() == 1 && blocks.shape(0) == at.shape(0), "a place and a key per block are needed");
    need(count.ndim() == 1 && count.shape(0) == 256 && table.ndim() == 4 && table.shape(0) == 256 && table.shape(1) == 5 && table.shape(2) == 3
         && table.shape(3) == 2, "the tables of marching cubes are needed");
    const int64_t n = at.shape(0), *place = at.data(), *key = blocks.data(), *many = count.data();
    for (int64_t b = 0; b < n; ++b) need(place[b] >= 0 && place[b] < D.shape(0) && (b == 0 || key[b - 1] < key[b]), "a place is outside the map, or the keys are not sorted");
    struct Cut { int64_t low, axis; };                                    // corner where the edge starts, 0 to 7; its direction, 0 to 2
    Cut cut[256][15];
    for (int c = 0; c < 256; ++c) {
        need(many[c] >= 0 && many[c] <= 5, "the tables of marching cubes are needed");
        for (int e = 0; e < 3 * many[c]; ++e) {
            const int64_t p = table.data()[2 * (15 * c + e)], q = table.data()[2 * (15 * c + e) + 1], way = q - p;
            need(p >= 0 && q < 8 && (p & q) == p && (way == 4 || way == 2 || way == 1), "the tables of marching cubes are needed");
            cut[c][e] = {p, way == 4 ? 0 : way == 2 ? 1 : 2};
        }
    }
    constexpr int M = N + 1, stride[3] = {M * M, M, 1};
    std::vector<int64_t> corners;                                         // of the triangles, as edges
    struct Vertex { int64_t edge; double part; };
    std::vector<Vertex> found;
    Edges edges;
    {
        py::gil_scoped_release nogil;
        edges.bits.assign(n * Edges::WORDS, 0);
        std::vector<float> P(M * M * M);                                  // a block and the first layer of its neighbours
        int64_t next[8] = {};                                             // each search starts where the one for the block before ended
        for (int64_t b = 0; b < n; ++b) {
            int64_t rank[8];
            float least = INFINITY;
            for (int c = 0; c < 8; ++c) {
                const int64_t want = key[b] + (int64_t(c >> 2) << 42 | int64_t(c >> 1 & 1) << 21 | (c & 1));
                while (next[c] < n && key[next[c]] < want) ++next[c];
                rank[c] = next[c] < n && key[next[c]] == want ? next[c] : -1;
                const int lo[3] = {c & 4 ? N : 0, c & 2 ? N : 0, c & 1 ? N : 0}, k[3] = {c & 4 ? 1 : N, c & 2 ? 1 : N, c & 1 ? 1 : N};
                const float *d = rank[c] < 0 ? nullptr : D.data() + place[rank[c]] * N * N * N, *g = rank[c] < 0 ? nullptr : G.data() + place[rank[c]] * N * N * N;
                for (int x = 0; x < k[0]; ++x)
                    for (int y = 0; y < k[1]; ++y) {
                        float *to = &P[((lo[0] + x) * M + lo[1] + y) * M + lo[2]];
                        for (int z = 0; z < k[2]; ++z) {
                            const int i = (x * N + y) * N + z;
                            to[z] = d && g[i] > min_weight ? d[i] : NAN;
                            least = to[z] < least ? to[z] : least;
                        }
                    }
            }
            if (!(least < 0)) continue;                                   // nothing is behind the surface here
            for (int x = 0; x < N; ++x)
                for (int y = 0; y < N; ++y) {
                    const float *row = &P[(x * M + y) * M];
                    float sum[N] = {};
                    int code[N] = {};
                    for (int c = 0; c < 8; ++c) {
                        const float *p = row + (c >> 2) * M * M + (c >> 1 & 1) * M + (c & 1);
                        for (int z = 0; z < N; ++z) sum[z] += p[z], code[z] |= (p[z] < 0) << c;
                    }
                    for (int z = 0; z < N; ++z) {
                        if (sum[z] != sum[z]) continue;                   // a corner was not seen
                        const Cut *e = cut[code[z]];
                        for (int k = 0; k < 3 * many[code[z]]; ++k) {
                            const int at[3] = {x + int(e[k].low >> 2), y + int(e[k].low >> 1 & 1), z + int(e[k].low & 1)};
                            const int64_t owner = rank[(at[0] / N) << 2 | (at[1] / N) << 1 | at[2] / N];       // the block of the lower voxel
                            const int64_t id = ((owner * N + at[0] % N) * N + at[1] % N) * N + at[2] % N, edge = 3 * id + e[k].axis;
                            corners.push_back(edge);
                            if (!edges.add(edge)) continue;
                            const float *p = &P[(at[0] * M + at[1]) * M + at[2]];
                            const double a = p[0], b = p[stride[e[k].axis]];
                            found.push_back({edge, a / (a - b)});
                        }
                    }
                }
        }
        edges.count();
    }
    Dense vertices({int64_t(found.size()), int64_t(3)});
    Index triangles({int64_t(corners.size() / 3), int64_t(3)});
    double *V = vertices.mutable_data();
    int64_t *F = triangles.mutable_data();
    py::gil_scoped_release nogil;
    for (const Vertex &f : found) {
        const int64_t id = f.edge / 3, k = key[id / (N * N * N)], low[3] = {id / (N * N) % N, id / N % N, id % N};
        double *to = V + 3 * edges.place(f.edge);
        for (int a = 0; a < 3; ++a) {
            const int64_t block = (k >> (42 - 21 * a) & (2 * OFF - 1)) - OFF;
            to[a] = (double(block * N + low[a]) + 0.5 + (a == f.edge % 3 ? f.part : 0.0)) * v;
        }
    }
    for (size_t i = 0; i < corners.size(); ++i) F[i] = edges.place(corners[i]);
    py::gil_scoped_acquire gil;
    return py::make_tuple(vertices, triangles);
}

PYBIND11_MODULE(tsdf, mod) {
    mod.def("surface", &surface);
    mod.def("tangent_planes", &tangent_planes);
    mod.def("touched", &touched);
    mod.def("beams", &beams);
    mod.def("fuse", &fuse, py::arg("D").noconvert(), py::arg("G").noconvert(), py::arg("at"), py::arg("blocks"), py::arg("v"), py::arg("trunc"),
            py::arg("T_WC"), py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"), py::arg("depth"), py::arg("normal"),
            py::arg("offset"), py::arg("weight"));
}
