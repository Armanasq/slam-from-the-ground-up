// The images of vio.StereoTracker on the GPU: rectification, pyramid, Lucas-Kanade both ways and Shi-Tomasi corners, each equal bit
// for bit to cv2.remap, cv2.calcOpticalFlowPyrLK and cv2.goodFeaturesToTrack of OpenCV 4.10 on a processor with AVX2 and FMA. An Image stays
// on the card, so that each one is sent once. Sums of floats run in OpenCV's order, that of four SSE lanes and a scalar rest: single
// precision rounds here, and another order would be another answer. The corners are ranked and spaced on the processor.
#include "arrays.h"
#include "cuda.h"
#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
using Bytes = arrays::Exact<uint8_t>;      // no forcecast: a wider integer type is refused, not cut
using Floats = arrays::Exact<float>;

constexpr int WIN = 21, LEVELS = 4, ITERS = 30;              // winSize, maxLevel + 1 and the criteria of StereoTracker.lk
constexpr double EPS = 0.01;
constexpr float MIN_EIG = 1e-4f;                             // minEigThreshold
constexpr int N = WIN * WIN, WIDE = WIN / 8 * 8;             // the columns of the window that OpenCV sums in four lanes

// A level has a border of WIN pixels: its own reflection for the grey values, zero for the derivatives.
struct Level {
    int w, h, at;                                            // at: where it begins in the arrays
    __host__ __device__ int row() const { return w + 2 * WIN; }
    __host__ __device__ int size() const { return row() * (h + 2 * WIN); }
    __device__ int operator()(int x, int y) const { return at + (y + WIN) * row() + x + WIN; }
};
struct View {
    Level level[LEVELS];
    int n = 0, size = 0;
    uint8_t *px;
    short2 *slope;                                           // Scharr, x and y
};
struct Spot { short x, y; uint8_t fx, fy; };                 // a place in the raw image, the fraction in 1/32 pixel
struct Peak { float value; int at; };

__device__ int me() { return blockIdx.x * blockDim.x + threadIdx.x; }

__device__ int reflect(int i, int n) {                       // BORDER_REFLECT_101
    if (n == 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
    return i;
}

__global__ void first(const uint8_t *raw, int W, int H, const Spot *spots, View v) {
    const Level a = v.level[0];
    const int i = me();
    if (i >= a.size()) return;
    const int x = reflect(i % a.row() - WIN, a.w), y = reflect(i / a.row() - WIN, a.h);
    if (!spots) {
        v.px[a.at + i] = raw[y * W + x];
        return;
    }
    const Spot s = spots[y * a.w + x];
    int sum = 512;
    for (int k = 0; k < 4; ++k) {                            // outside of the raw image it is black
        const int u = s.x + (k & 1), t = s.y + (k >> 1);
        if (u >= 0 && u < W && t >= 0 && t < H) sum += raw[t * W + u] * (k & 1 ? s.fx : 32 - s.fx) * (k >> 1 ? s.fy : 32 - s.fy);
    }
    v.px[a.at + i] = uint8_t(sum >> 10);
}

__global__ void halve(View v, int l) {
    const Level a = v.level[l - 1], b = v.level[l];
    const int i = me();
    if (i >= b.size()) return;
    const int x = 2 * reflect(i % b.row() - WIN, b.w), y = 2 * reflect(i / b.row() - WIN, b.h), k[5] = {1, 4, 6, 4, 1};
    int sum = 128;
    for (int r = 0; r < 5; ++r)
        for (int c = 0; c < 5; ++c) sum += k[r] * k[c] * v.px[a(x + c - 2, y + r - 2)];      // the border of a is wide enough
    v.px[b.at + i] = uint8_t(sum >> 8);
}

__global__ void slopes(View v) {
    const int i = me();
    if (i >= v.size) return;
    int l = v.n - 1;
    while (i < v.level[l].at) --l;
    const Level a = v.level[l];
    const int r = a.row(), x = (i - a.at) % r - WIN, y = (i - a.at) / r - WIN;
    short2 d = {0, 0};
    if (x >= 0 && y >= 0 && x < a.w && y < a.h) {
        const uint8_t *p = v.px + i;
        const int nw = p[-r - 1], ne = p[-r + 1], sw = p[r - 1], se = p[r + 1];
        d.x = short(3 * (ne - nw + se - sw) + 10 * (p[1] - p[-1]));
        d.y = short(3 * (sw - nw + se - ne) + 10 * (p[r] - p[-r]));
    }
    v.slope[i] = d;
}

// ------------------------------------------------------------------ flow, a warp for every point

struct Patch {                                               // shared by the threads of a point
    short grey[N], dx[N], dy[N], diff[N];
    float sum[16];
};
struct Weights {                                             // bilinear, in 2^-14
    int a, b, c, d;
    __device__ Weights(float x, float y)
        : a(int(rintf((1.f - x) * (1.f - y) * (1 << 14)))), b(int(rintf(x * (1.f - y) * (1 << 14)))), c(int(rintf((1.f - x) * y * (1 << 14)))),
          d((1 << 14) - a - b - c) {}
};
__device__ int between(const uint8_t *p, int row, Weights w) { return (p[0] * w.a + p[1] * w.b + p[row] * w.c + p[row + 1] * w.d + 256) >> 9; }
__device__ bool inside(float2 p, const Level &a) { return p.x >= -WIN && p.x < a.w && p.y >= -WIN && p.y < a.h; }     // NaN is not

__device__ void track(const View &I, const View &J, float2 from, float2 &to, int &ok, Patch &s) {
    const int t = threadIdx.x;
    const float half = (WIN - 1) * 0.5f, unit = 1.f / (1 << 20);
    ok = true;
    for (int l = I.n - 1; l >= 0; --l) {
        const Level a = I.level[l];
        const int row = a.row();
        const float scale = 1.f / (1 << l);
        const float2 p = {from.x * scale - half, from.y * scale - half};
        to = l == I.n - 1 ? float2{from.x * scale, from.y * scale} : float2{to.x * 2.f, to.y * 2.f};
        if (!inside(p, a)) {
            ok = ok && l;
            continue;
        }
        {
            const int x = int(floorf(p.x)), y = int(floorf(p.y)), at = a(x, y);
            const Weights w(p.x - x, p.y - y);
            for (int i = t; i < N; i += blockDim.x) {
                const int k = at + i / WIN * row + i % WIN;
                const short2 *d = I.slope + k, d0 = d[0], d1 = d[1], d2 = d[row], d3 = d[row + 1];
                s.grey[i] = short(between(I.px + k, row, w));
                s.dx[i] = short((d0.x * w.a + d1.x * w.b + d2.x * w.c + d3.x * w.d + (1 << 13)) >> 14);
                s.dy[i] = short((d0.y * w.a + d1.y * w.b + d2.y * w.c + d3.y * w.d + (1 << 13)) >> 14);
            }
        }
        __syncthreads();
        if (t < 15) {                                        // xx, xy, yy, each in four lanes and a rest
            const int lane = t / 3;
            const short *u = t % 3 == 2 ? s.dy : s.dx, *v = t % 3 ? s.dy : s.dx;
            float sum = 0;
            for (int r = 0; r < N; r += WIN)
                for (int c = lane < 4 ? lane : WIDE; c < (lane < 4 ? WIDE : WIN); c += lane < 4 ? 4 : 1) sum += float(u[r + c] * v[r + c]);
            s.sum[t] = sum;
        }
        __syncthreads();
        float A[3];
        for (int c = 0; c < 3; ++c) A[c] = (s.sum[12 + c] + ((s.sum[c] + s.sum[6 + c]) + (s.sum[3 + c] + s.sum[9 + c]))) * unit;
        __syncthreads();                                     // the sums are written again below
        float D = A[0] * A[2] - A[1] * A[1];
        const float least = (A[2] + A[0] - sqrtf((A[0] - A[2]) * (A[0] - A[2]) + 4.f * A[1] * A[1])) / (2 * N);
        if (least < MIN_EIG || D < FLT_EPSILON) {
            ok = ok && l;
            continue;
        }
        D = 1.f / D;
        float2 q = {to.x - half, to.y - half}, last = {0, 0};
        for (int j = 0; j < ITERS; ++j) {
            if (!inside(q, a)) {
                ok = ok && l;
                break;
            }
            const int x = int(floorf(q.x)), y = int(floorf(q.y)), at = a(x, y);
            const Weights w(q.x - x, q.y - y);
            for (int i = t; i < N; i += blockDim.x) s.diff[i] = short(between(J.px + at + i / WIN * row + i % WIN, row, w) - s.grey[i]);
            __syncthreads();
            if (t < 10) {                                    // x and y, each in four lanes of pairs and a rest
                const int lane = t / 2;
                const short *u = t % 2 ? s.dy : s.dx;
                float sum = 0;
                for (int r = 0; r < N; r += WIN)
                    if (lane < 4)
                        for (int k = r + lane; k < r + WIDE; k += 8) sum += float(s.diff[k] * u[k] + s.diff[k + 4] * u[k + 4]);
                    else
                        for (int k = r + WIDE; k < r + WIN; ++k) sum += float(s.diff[k] * u[k]);
                s.sum[t] = sum;
            }
            __syncthreads();
            float b[2];
            for (int c = 0; c < 2; ++c) b[c] = (s.sum[8 + c] + ((s.sum[c] + s.sum[4 + c]) + (s.sum[2 + c] + s.sum[6 + c]))) * unit;
            __syncthreads();
            const float2 step = {(A[1] * b[1] - A[2] * b[0]) * D, (A[1] * b[0] - A[0] * b[1]) * D};
            q.x += step.x, q.y += step.y;
            to = {q.x + half, q.y + half};
            if (double(step.x) * step.x + double(step.y) * step.y <= EPS * EPS) break;
            if (j > 0 && fabsf(step.x + last.x) < 0.01 && fabsf(step.y + last.y) < 0.01) {        // it goes back and forth
                to.x -= step.x * 0.5f, to.y -= step.y * 0.5f;
                break;
            }
            last = step;
        }
        if (!l && ok) ok = inside({to.x - half, to.y - half}, a);
    }
}

struct Track { float2 there, back; int ok, ok_back; };     // int: no padding, so every byte that is read back was written

__global__ void flow(View I, View J, const float2 *pts, Track *out) {
    __shared__ Patch s;
    Track r;
    track(I, J, pts[blockIdx.x], r.there, r.ok, s);
    track(J, I, r.there, r.back, r.ok_back, s);
    if (threadIdx.x == 0) out[blockIdx.x] = r;
}

// ------------------------------------------------------------------ corners

// Sobel's derivatives / 3060, with OpenCV's fused products.
__global__ void sobel(View v, float2 *out) {
    const Level a = v.level[0];
    const int i = me(), r = a.row();
    if (i >= a.w * a.h) return;
    const uint8_t *p = v.px + a(i % a.w, i / a.w);
    const float one = float(1.0 / 3060), two = float(2.0 / 3060);
    const auto across = [&](const uint8_t *q) { return fmaf(q[1], one, fmaf(q[0], two, q[-1] * one)); };
    out[i] = {fmaf(float(p[1 - r] - p[-1 - r] + p[1 + r] - p[-1 + r]), one, float(p[1] - p[-1]) * two), across(p + r) - across(p - r)};
}

// The smaller eigenvalue of the sums over 3 x 3 pixels, a thread for every column and few to a block, as the card has
// little double arithmetic: OpenCV carries the sum of a column down the image, in double,
// and its rounding with it. Also the largest value under the mask, as the bits of a float, which order like integers from 0 up.
__global__ void smaller(const float2 *g, const uint8_t *mask, int w, int h, float *out, int *largest) {
    const int x = me();
    if (x >= w) return;
    const int l = reflect(x - 1, w), r = reflect(x + 1, w);
    double sum[3], row[3][3];                                // xx, xy, yy; the rows y - 1, y and y + 1 by their number modulo 3
    const auto read = [&](int y, double *to) {
        const float2 *q = g + size_t(reflect(y, h)) * w, a = q[l], b = q[x], c = q[r];
        to[0] = double(a.x * a.x) + double(b.x * b.x) + double(c.x * c.x);
        to[1] = double(a.x * a.y) + double(b.x * b.y) + double(c.x * c.y);
        to[2] = double(a.y * a.y) + double(b.y * b.y) + double(c.y * c.y);
    };
    read(-1, row[0]), read(0, row[1]);
    for (int c = 0; c < 3; ++c) sum[c] = row[0][c] + row[1][c];
    float best = 0;
    for (int y = 0; y < h; ++y) {
        double *in = row[(y + 2) % 3], *old = row[y % 3];
        read(y + 1, in);
        float m[3];
        for (int c = 0; c < 3; ++c) {
            const double s = sum[c] + in[c];
            m[c] = float(s);
            sum[c] = s - old[c];
        }
        const float a = m[0] * 0.5f, b = m[1], c = m[2] * 0.5f, e = (a + c) - sqrtf((a - c) * (a - c) + b * b);
        const int i = y * w + x;
        out[i] = e;
        if (mask[i] && e > best) best = e;
    }
    atomicMax(largest, __float_as_int(best));
}

__global__ void peaks(const float *e, const uint8_t *mask, int w, int h, float least, Peak *out, int *n) {
    const int i = me(), x = i % w, y = i / w;
    if (i >= w * h || x < 1 || y < 1 || x >= w - 1 || y >= h - 1 || !mask[i] || !(e[i] > least)) return;
    for (int r = -1; r <= 1; ++r)
        for (int c = -1; c <= 1; ++c)
            if (e[i + r * w + c] > e[i]) return;
    out[atomicAdd(n, 1)] = {e[i], i};
}

// ------------------------------------------------------------------ the processor's side

std::mutex one;                                              // the arrays that calls share serve one call at a time
int blocks(int k) { return (k + 255) / 256; }
void release(void *p) { cudaDeviceSynchronize(), cudaFree(p); }        // an Image does not wait for its kernels, and cudaFree need not

struct Maps {
    int w, h;
    Device<Spot> spots;
    Maps(const Floats &x, const Floats &y) {
        if (x.ndim() != 2 || y.ndim() != 2 || x.shape(0) != y.shape(0) || x.shape(1) != y.shape(1)) throw py::value_error("Maps: x and y must be two float32 tables of one shape");
        if (x.shape(0) < 1 || x.shape(1) < 1 || x.shape(0) > 32766 || x.shape(1) > 32766 || x.size() > (1 << 26)) throw py::value_error("Maps: 1 to 32766 rows and columns and at most 2^26 pixels");
        w = int(x.shape(1)), h = int(x.shape(0));
        std::vector<Spot> s(x.size());
        const auto cut = [](float v) {                       // to 1/32 pixel; what is not a number or too large is outside
            v *= 32;
            return v > -1e6f && v < 1.1e6f ? int(std::lrintf(v)) : -1000000;
        };
        for (size_t i = 0; i < s.size(); ++i) {
            const int u = cut(x.data()[i]), v = cut(y.data()[i]);
            s[i] = {short(std::min(u >> 5, SHRT_MAX)), short(std::min(v >> 5, SHRT_MAX)), uint8_t(u & 31), uint8_t(v & 31)};
        }
        spots.put(s.data(), s.size());
    }
    Maps(const Maps &) = delete;
    ~Maps() { release(spots.p); }
};

struct Image {
    View v;
    size_t room;
    static std::vector<std::pair<uint8_t *, size_t>> &spare() {            // arrays of images that are gone, for the next ones
        static auto *s = new std::vector<std::pair<uint8_t *, size_t>>;
        return *s;
    }
    static std::mutex &guard() {
        static auto *m = new std::mutex;
        return *m;
    }

    Image(const Bytes &img, const Maps *maps) {
        if (img.ndim() != 2) throw py::value_error("Image: a grey image (rows, columns) of uint8 is needed");
        const py::ssize_t H = img.shape(0), W = img.shape(1);
        if (H < 1 || W < 1 || H > 32766 || W > 32766 || H * W > (1 << 26)) throw py::value_error("Image: 1 to 32766 rows and columns and at most 2^26 pixels");
        const uint8_t *host = img.data();
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> lock(one);
        static Device<uint8_t> raw;
        for (int w = maps ? maps->w : int(W), h = maps ? maps->h : int(H); v.n < LEVELS && (!v.n || (w > WIN && h > WIN)); w = (w + 1) / 2, h = (h + 1) / 2) {
            v.level[v.n] = {w, h, v.size};
            v.size += v.level[v.n++].size();
        }
        if (size_t(H * W) > raw.size) check(cudaDeviceSynchronize(), "wait");     // the last image may still be read from what is freed now
        raw.put(host, H * W);
        take(size_t(v.size) * 5);
        v.slope = reinterpret_cast<short2 *>(p), v.px = p + size_t(v.size) * 4;
        first<<<blocks(v.level[0].size()), 256>>>(raw.p, int(W), int(H), maps ? maps->spots.p : nullptr, v);
        for (int l = 1; l < v.n; ++l) halve<<<blocks(v.level[l].size()), 256>>>(v, l);
        slopes<<<blocks(v.size), 256>>>(v);
        if (const cudaError_t e = cudaGetLastError()) {
            give();
            check(e, "start");
        }
    }
    Image(const Image &) = delete;
    ~Image() { give(); }

    py::array_t<uint8_t> numpy() const {
        const Level a = v.level[0];
        py::array_t<uint8_t> out({a.h, a.w});
        uint8_t *to = out.mutable_data();
        py::gil_scoped_release nogil;
        check(cudaMemcpy2D(to, a.w, v.px + a.at + WIN * a.row() + WIN, a.row(), a.w, a.h, cudaMemcpyDeviceToHost), "copy from the device");
        return out;
    }

private:
    uint8_t *p = nullptr;
    void take(size_t n) {
        {
            std::lock_guard<std::mutex> lock(guard());
            auto &s = spare();
            for (size_t i = 0; i < s.size(); ++i)
                if (s[i].second == n) {
                    p = s[i].first, room = n;
                    s.erase(s.begin() + i);
                    return;
                }
        }
        check(cudaMalloc(&p, n), "allocate");
        room = n;
    }
    void give() {                                            // the last 8 are kept; at exit the driver may be gone, so errors count for nothing
        std::lock_guard<std::mutex> lock(guard());
        auto &s = spare();
        s.push_back({p, room});
        if (s.size() > 8) release(s[0].first), s.erase(s.begin());
    }
};

PYBIND11_MODULE(klt_cuda, mod) {
    py::class_<Maps>(mod, "Maps").def(py::init<const Floats &, const Floats &>(), py::arg("x"), py::arg("y"));
    py::class_<Image>(mod, "Image")
        .def(py::init<const Bytes &, const Maps *>(), py::arg("img"), py::arg("maps") = nullptr)
        .def_property_readonly("shape", [](const Image &a) { return py::make_tuple(a.v.level[0].h, a.v.level[0].w); })
        .def("numpy", &Image::numpy);

    mod.def("flow", [](const Image &I, const Image &J, const Floats &pts) {
        const Level a = I.v.level[0], b = J.v.level[0];
        if (a.w != b.w || a.h != b.h) throw py::value_error("flow: the two images must have one size");
        if (pts.ndim() != 2 || pts.shape(1) != 2) throw py::value_error("flow: points (n, 2) of float32 are needed");
        if (pts.shape(0) > (1 << 20)) throw py::value_error("flow: at most 2^20 points");
        const py::ssize_t n = pts.shape(0), two = 2;
        std::vector<Track> r(n);
        const float *host = pts.data();
        if (n) {
            py::gil_scoped_release nogil;
            std::lock_guard<std::mutex> lock(one);
            static Device<float2> from;
            static Device<Track> to;
            from.put(reinterpret_cast<const float2 *>(host), n);
            flow<<<int(n), 32>>>(I.v, J.v, from.p, to.room(n));
            check(cudaGetLastError(), "start");
            to.get(r.data(), n);
        }
        py::array_t<float> there({n, two}), back({n, two});
        py::array_t<bool> ok(n), ok_back(n);
        for (py::ssize_t i = 0; i < n; ++i) {
            there.mutable_at(i, 0) = r[i].there.x, there.mutable_at(i, 1) = r[i].there.y, ok.mutable_at(i) = r[i].ok;
            back.mutable_at(i, 0) = r[i].back.x, back.mutable_at(i, 1) = r[i].back.y, ok_back.mutable_at(i) = r[i].ok_back;
        }
        return py::make_tuple(there, ok, back, ok_back);
    }, py::arg("I"), py::arg("J"), py::arg("pts"));

    mod.def("corners", [](const Image &I, int n, double quality, double apart, const Bytes &mask) {
        const int w = I.v.level[0].w, h = I.v.level[0].h, k = w * h;
        if (mask.ndim() != 2 || mask.shape(0) != h || mask.shape(1) != w) throw py::value_error("corners: the mask must be uint8 and of the size of the image");
        if (n < 1) throw py::value_error("corners: at least one corner must be asked for");
        if (!(quality > 0 && quality <= 1 && apart >= 0 && apart <= 32766)) throw py::value_error("corners: quality in (0, 1] and a distance of 0 to 32766 pixels are needed");
        const uint8_t *host = mask.data();
        std::vector<float> out;
        {
            py::gil_scoped_release nogil;
            std::vector<Peak> found;
            {
                std::lock_guard<std::mutex> lock(one);
                static Device<uint8_t> allowed;
                static Device<float2> slope;
                static Device<float> value;
                static Device<Peak> peak;
                static Device<int> count;                    // the largest value, the number of peaks
                int c[2] = {0, 0};
                count.put(c, 2), allowed.put(host, k);
                sobel<<<blocks(k), 256>>>(I.v, slope.room(k));
                smaller<<<(w + 31) / 32, 32>>>(slope.p, allowed.p, w, h, value.room(k), count.p);
                check(cudaGetLastError(), "start");
                count.get(c, 1);
                float largest;
                std::memcpy(&largest, c, sizeof largest);
                peaks<<<blocks(k), 256>>>(value.p, allowed.p, w, h, float(largest * quality), peak.room(k), count.p + 1);
                check(cudaGetLastError(), "start");
                count.get(c, 2);
                found.resize(c[1]);
                if (c[1]) peak.get(found.data(), c[1]);
            }
            // The strongest first, of equals the later pixel; each at least `apart` from those before it, if that is a pixel or more.
            std::sort(found.begin(), found.end(), [](const Peak &a, const Peak &b) { return a.value != b.value ? a.value > b.value : a.at > b.at; });
            const int cell = std::max(int(std::lrint(apart)), 1), gw = (w + cell - 1) / cell, gh = (h + cell - 1) / cell;
            std::vector<std::vector<int>> grid(size_t(gw) * gh);
            for (const Peak &p : found) {
                const int x = p.at % w, y = p.at / w, cx = x / cell, cy = y / cell;
                bool good = true;
                for (int v = std::max(cy - 1, 0); apart >= 1 && good && v <= std::min(cy + 1, gh - 1); ++v)
                    for (int u = std::max(cx - 1, 0); good && u <= std::min(cx + 1, gw - 1); ++u)
                        for (const int q : grid[size_t(v) * gw + u]) {
                            const double dx = x - q % w, dy = y - q / w;
                            if (dx * dx + dy * dy < apart * apart) good = false;
                        }
                if (!good) continue;
                grid[size_t(cy) * gw + cx].push_back(p.at);
                out.push_back(float(x)), out.push_back(float(y));
                if (out.size() == 2 * size_t(n)) break;
            }
        }
        return py::array_t<float>({py::ssize_t(out.size() / 2), py::ssize_t(2)}, out.data());
    }, py::arg("I"), py::arg("n"), py::arg("quality"), py::arg("apart"), py::arg("mask"));
}
