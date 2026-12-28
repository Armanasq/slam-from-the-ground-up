// ORB features on the GPU, equal bit for bit to cv2.ORB_create(n, 1.2, 8, fastThreshold=7).detectAndCompute of OpenCV 4.10
// on a processor with AVX2 and FMA. The card does what is the same for every pixel and every keypoint. The choice of the
// best corners stays on the processor: the order it leaves equal responses in is that of std::nth_element, which is
// serial. So are the angles, because the last bit of a sine is a matter of the C library. Nothing here comes closer than 9
// pixels to the edge of a level, so there is no border to make up.
#include "arrays.h"
#include "cuda.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <vector>
namespace py = pybind11;
using Bytes = arrays::Exact<uint8_t>;      // no forcecast: a wider integer type is refused, not cut

constexpr int LEVELS = 8, FAST = 7, EDGE = 31;               // a keypoint is at least EDGE pixels inside its level
constexpr int HALF = 15;                                     // the disc of the angle
__constant__ int WIDTH[HALF + 1] = {15, 15, 15, 15, 14, 14, 14, 13, 13, 12, 11, 10, 9, 8, 6, 3};     // its half rows

// The pairs of points a descriptor compares, x and y: OpenCV's table bit_pattern_31_ (Apache License 2.0, LICENSE-opencv.txt).
__constant__ signed char PAIRS[256][4] = {
    8, -3, 9, 5, 4, 2, 7, -12, -11, 9, -8, 2, 7, -12, 12, -13, 2, -13, 2, 12, 1, -7, 1, 6, -2, -10, -2, -4, -13, -13, -11, -8,
    -13, -3, -12, -9, 10, 4, 11, 9, -13, -8, -8, -9, -11, 7, -9, 12, 7, 7, 12, 6, -4, -5, -3, 0, -13, 2, -12, -3, -9, 0, -7, 5,
    12, -6, 12, -1, -3, 6, -2, 12, -6, -13, -4, -8, 11, -13, 12, -8, 4, 7, 5, 1, 5, -3, 10, -3, 3, -7, 6, 12, -8, -7, -6, -2,
    -2, 11, -1, -10, -13, 12, -8, 10, -7, 3, -5, -3, -4, 2, -3, 7, -10, -12, -6, 11, 5, -12, 6, -7, 5, -6, 7, -1, 1, 0, 4, -5,
    9, 11, 11, -13, 4, 7, 4, 12, 2, -1, 4, 4, -4, -12, -2, 7, -8, -5, -7, -10, 4, 11, 9, 12, 0, -8, 1, -13, -13, -2, -8, 2,
    -3, -2, -2, 3, -6, 9, -4, -9, 8, 12, 10, 7, 0, 9, 1, 3, 7, -5, 11, -10, -13, -6, -11, 0, 10, 7, 12, 1, -6, -3, -6, 12,
    10, -9, 12, -4, -13, 8, -8, -12, -13, 0, -8, -4, 3, 3, 7, 8, 5, 7, 10, -7, -1, 7, 1, -12, 3, -10, 5, 6, 2, -4, 3, -10,
    -13, 0, -13, 5, -13, -7, -12, 12, -13, 3, -11, 8, -7, 12, -4, 7, 6, -10, 12, 8, -9, -1, -7, -6, -2, -5, 0, 12, -12, 5, -7, 5,
    3, -10, 8, -13, -7, -7, -4, 5, -3, -2, -1, -7, 2, 9, 5, -11, -11, -13, -5, -13, -1, 6, 0, -1, 5, -3, 5, 2, -4, -13, -4, 12,
    -9, -6, -9, 6, -12, -10, -8, -4, 10, 2, 12, -3, 7, 12, 12, 12, -7, -13, -6, 5, -4, 9, -3, 4, 7, -1, 12, 2, -7, 6, -5, 1,
    -13, 11, -12, 5, -3, 7, -2, -6, 7, -8, 12, -7, -13, -7, -11, -12, 1, -3, 12, 12, 2, -6, 3, 0, -4, 3, -2, -13, -1, -13, 1, 9,
    7, 1, 8, -6, 1, -1, 3, 12, 9, 1, 12, 6, -1, -9, -1, 3, -13, -13, -10, 5, 7, 7, 10, 12, 12, -5, 12, 9, 6, 3, 7, 11,
    5, -13, 6, 10, 2, -12, 2, 3, 3, 8, 4, -6, 2, 6, 12, -13, 9, -12, 10, 3, -8, 4, -7, 9, -11, 12, -4, -6, 1, 12, 2, -8,
    6, -9, 7, -4, 2, 3, 3, -2, 6, 3, 11, 0, 3, -3, 8, -8, 7, 8, 9, 3, -11, -5, -6, -4, -10, 11, -5, 10, -5, -8, -3, 12,
    -10, 5, -9, 0, 8, -1, 12, -6, 4, -6, 6, -11, -10, 12, -8, 7, 4, -2, 6, 7, -2, 0, -2, 12, -5, -8, -5, 2, 7, -6, 10, 12,
    -9, -13, -8, -8, -5, -13, -5, -2, 8, -8, 9, -13, -9, -11, -9, 0, 1, -8, 1, -2, 7, -4, 9, 1, -2, 1, -1, -4, 11, -6, 12, -11,
    -12, -9, -6, 4, 3, 7, 7, 12, 5, 5, 10, 8, 0, -4, 2, 8, -9, 12, -5, -13, 0, 7, 2, 12, -1, 2, 1, 7, 5, 11, 7, -9,
    3, 5, 6, -8, -13, -4, -8, 9, -5, 9, -3, -3, -4, -7, -3, -12, 6, 5, 8, 0, -7, 6, -6, 12, -13, 6, -5, -2, 1, -10, 3, 10,
    4, 1, 8, -4, -2, -2, 2, -13, 2, -12, 12, 12, -2, -13, 0, -6, 4, 1, 9, 3, -6, -10, -3, -5, -3, -13, -1, 1, 7, 5, 12, -11,
    4, -2, 5, -7, -13, 9, -9, -5, 7, 1, 8, 6, 7, -8, 7, 6, -7, -4, -7, 1, -8, 11, -7, -8, -13, 6, -12, -8, 2, 4, 3, 9,
    10, -5, 12, 3, -6, -5, -6, 7, 8, -3, 9, -8, 2, -12, 2, 8, -11, -2, -10, 3, -12, -13, -7, -9, -11, 0, -10, -5, 5, -3, 11, 8,
    -2, -13, -1, 12, -1, -8, 0, 9, -13, -11, -12, -5, -10, -2, -10, 11, -3, 9, -2, -13, 2, -3, 3, 2, -9, -13, -4, 0, -4, 6, -3, -10,
    -4, 12, -2, -7, -6, -11, -4, 9, 6, -3, 6, 11, -13, 11, -5, 5, 11, 11, 12, 6, 7, -5, 12, -2, -1, 12, 0, 7, -4, -8, -3, -2,
    -7, 1, -6, 7, -13, -12, -8, -13, -7, -2, -6, -8, -8, 5, -6, -9, -5, -1, -4, 5, -13, 7, -8, 10, 1, 5, 5, -13, 1, 0, 10, -13,
    9, 12, 10, -1, 5, -8, 10, -9, -1, 11, 1, -13, -9, -3, -6, 2, -1, -10, 1, 12, -13, 1, -8, -10, 8, -11, 10, -6, 2, -13, 3, -6,
    7, -13, 12, -9, -10, -10, -5, -7, -10, -8, -8, -13, 4, -6, 8, 5, 3, 12, 8, -13, -4, 2, -3, -3, 5, -13, 10, -12, 4, -13, 5, -1,
    -9, 9, -4, 3, 0, 3, 3, -9, -12, 1, -6, 1, 3, 2, 4, -8, -10, -10, -10, 9, 8, -13, 12, 12, -8, -12, -6, -5, 2, 2, 3, 7,
    10, 6, 11, -8, 6, 8, 8, -12, -7, 10, -6, 5, -3, -9, -3, 9, -1, -13, -1, 5, -3, -7, -3, 4, -8, -2, -8, 3, 4, 2, 12, 12,
    2, -5, 3, 11, 6, -9, 11, -13, 3, -1, 7, 12, 11, -1, 12, 4, -3, 0, -3, 6, 4, -11, 4, 12, 2, -4, 2, 1, -10, -6, -8, 1,
    -13, 7, -11, 1, -13, 12, -11, -13, 6, 0, 11, -13, 0, -1, 1, 4, -13, 3, -9, -2, -9, 8, -6, -3, -13, -6, -8, -2, 5, -9, 8, 10,
    2, 7, 3, -9, -1, -6, -1, -1, 9, 5, 11, -2, 11, -3, 12, -8, 3, 0, 3, 5, -1, 4, 0, 10, 3, -6, 4, 5, -13, 0, -10, 5,
    5, 8, 12, 11, 8, 9, 9, -6, 7, -4, 8, -12, -10, 4, -10, 9, 7, 3, 12, 4, 9, -7, 10, -2, 7, 0, 12, -2, -1, -6, 0, -11};

struct Level { int w, h, at; };                              // columns, rows, place of its first pixel
struct Pyramid {
    Level level[LEVELS];
    int n = 0, size = 0;                                     // levels that can hold a keypoint, pixels in all of them

    __device__ int find(int i) const {
        int l = 0;
        while (l + 1 < n && i >= level[l + 1].at) ++l;
        return l;
    }
};

struct Corner { int at, m10, m01; float response; short level, score; };
struct Key { int at, stride; float cos, sin; };              // the pixel, the columns of its level, the rotation

__device__ int me() { return blockIdx.x * blockDim.x + threadIdx.x; }

// One level from the one before. to: for every column, and then every row, of the new level the pixel it falls on and the
// weight of the next one, in 256ths.
__global__ void shrink(uint8_t *px, Level a, Level b, const int *to) {
    const int i = me();
    if (i >= b.w * b.h) return;
    const int x = to[i % b.w], y = to[b.w + i / b.w], u = x & 511, v = y & 511;
    const uint8_t *p = px + a.at + (y >> 9) * a.w + (x >> 9), *q = v ? p + a.w : p;
    const int next = u != 0, s = p[0] * (256 - u) + p[next] * u, t = q[0] * (256 - u) + q[next] * u;
    px[b.at + i] = (s * (256 - v) + t * v + (1 << 15)) >> 16;
}

// FAST: the largest threshold at which 9 neighbours on the circle are all brighter or all darker, 0 where that is not
// above FAST.
__global__ void corners(const uint8_t *px, Pyramid pyr, uint8_t *score) {
    const int i = me();
    if (i >= pyr.size) return;
    const Level l = pyr.level[pyr.find(i)];
    const int x = (i - l.at) % l.w, y = (i - l.at) / l.w, w = l.w;
    score[i] = 0;
    if (x < EDGE - 1 || y < EDGE - 1 || x > l.w - EDGE || y > l.h - EDGE) return;
    const int ring[16] = {3 * w, 3 * w + 1, 2 * w + 2, w + 3, 3, 3 - w, 2 - 2 * w, 1 - 3 * w,
                          -3 * w, -3 * w - 1, -2 * w - 2, -w - 3, -3, w - 3, 2 * w - 2, 3 * w - 1};
    int d[16];
    unsigned up = 0, down = 0;
    for (int k = 0; k < 16; ++k) {
        d[k] = px[i + ring[k]] - px[i];
        up |= unsigned(d[k] > FAST) << k, down |= unsigned(-d[k] > FAST) << k;
    }
    int best = 0;
    for (int sign = 1; sign >= -1; sign -= 2) {
        const unsigned m = sign > 0 ? up : down;
        if (__popc(m) < 9) continue;
        for (int k = 0; k < 16; ++k) {
            int least = 256;
            for (int j = 0; j < 9; ++j) least = min(least, sign * d[(k + j) & 15]);
            best = max(best, least);
        }
    }
    if (best > FAST) score[i] = best - 1;
}

struct Peak {
    const uint8_t *score;
    Pyramid pyr;

    __device__ bool operator()(int i) const {
        const int s = score[i];
        if (!s) return false;
        const Level l = pyr.level[pyr.find(i)];
        const int x = (i - l.at) % l.w, y = (i - l.at) / l.w;
        if (x < EDGE || y < EDGE || x >= l.w - EDGE || y >= l.h - EDGE) return false;
        const uint8_t *p = score + i, *a = p - l.w, *b = p + l.w;
        return s > p[-1] && s > p[1] && s > a[-1] && s > a[0] && s > a[1] && s > b[-1] && s > b[0] && s > b[1];
    }
};

// Harris' response over 7 x 7 pixels and the moments of the disc.
__global__ void measure(const uint8_t *px, Pyramid pyr, const uint8_t *score, const int *peak, int n, Corner *out) {
    const int i = me();
    if (i >= n) return;
    const int at = peak[i], level = pyr.find(at), w = pyr.level[level].w;
    int a = 0, b = 0, c = 0, m10 = 0, m01 = 0;
    for (int v = -3; v <= 3; ++v)
        for (int u = -3; u <= 3; ++u) {
            const uint8_t *p = px + at + v * w + u, *q = p - w, *r = p + w;
            const int gx = 2 * (p[1] - p[-1]) + (q[1] - q[-1]) + (r[1] - r[-1]);
            const int gy = 2 * (r[0] - q[0]) + (r[-1] - q[-1]) + (r[1] - q[1]);
            a += gx * gx, b += gy * gy, c += gx * gy;
        }
    for (int v = -HALF; v <= HALF; ++v)
        for (int u = -WIDTH[abs(v)]; u <= WIDTH[abs(v)]; ++u) {
            const int p = px[at + v * w + u];
            m10 += u * p, m01 += v * p;
        }
    const float unit = 1.f / (4 * 7 * 255.f), A = a, B = b, C = c;
    out[i] = {at, m10, m01, (A * B - C * C - 0.04f * (A + B) * (A + B)) * (unit * unit * unit * unit), short(level), score[at]};
}

// A pixel of the level blurred over 7 x 7 (sigma 2). The products are fused as OpenCV's are: without that some pixels in a
// million are one grey level off.
__device__ int blurred(const uint8_t *p, int w) {
    constexpr float G[4] = {0x1.ba95cp-3f, 0x1.869472p-3f, 0x1.0c70fcp-3f, 0x1.1f5f62p-4f};         // from the middle out
    float row[7];
    for (int v = 0; v < 7; ++v) {
        const uint8_t *q = p + (v - 3) * w;
        float s = G[3] * q[-3];
        for (int u = -2; u <= 3; ++u) s = fmaf(G[abs(u)], q[u], s);
        row[v] = s;
    }
    float s = G[0] * row[3];
    for (int v = 1; v <= 3; ++v) s = fmaf(G[v], row[3 + v] + row[3 - v], s);
    return int(rintf(s));                                    // the weights add up to 1: at most 255
}

__global__ void describe(const uint8_t *px, const Key *keys, int n, uint8_t *out) {      // a thread for every byte
    const int i = me();
    if (i >= 32 * n) return;
    const Key k = keys[i / 32];
    const auto value = [&](int x, int y) {
        const int u = int(rintf(x * k.cos - y * k.sin)), v = int(rintf(x * k.sin + y * k.cos));
        return blurred(px + k.at + v * k.stride + u, k.stride);
    };
    int byte = 0;
    for (int b = 0; b < 8; ++b) {
        const signed char *p = PAIRS[8 * (i % 32) + b];
        byte |= (value(p[0], p[1]) < value(p[2], p[3])) << b;
    }
    out[i] = byte;
}

// ---------- the processor's part

// KeyPointsFilter::retainBest: the n best and all that equal the last of them, in the order the standard library leaves.
struct Ranked { float response; int i; };
void retain_best(std::vector<Ranked> &v, int n) {
    if (v.size() <= size_t(n)) return;
    if (n == 0) return v.clear();
    std::nth_element(v.begin(), v.begin() + n - 1, v.end(), [](const Ranked &a, const Ranked &b) { return a.response > b.response; });
    const float last = v[n - 1].response;
    v.erase(std::partition(v.begin() + n, v.end(), [last](const Ranked &a) { return a.response >= last; }), v.end());
}

// cv::fastAtan2, in degrees.
float angle(float y, float x) {
    constexpr float D = float(180 / M_PI), P1 = 0.9997878412794807f * D, P3 = -0.3258083974640975f * D,
                    P5 = 0.1555786518463281f * D, P7 = -0.04432655554792128f * D;
    const float ax = std::abs(x), ay = std::abs(y), c = std::min(ax, ay) / (std::max(ax, ay) + float(DBL_EPSILON)), c2 = c * c;
    float a = (((P7 * c2 + P5) * c2 + P3) * c2 + P1) * c;
    if (ax < ay) a = 90.f - a;
    if (x < 0) a = 180.f - a;
    return y < 0 ? 360.f - a : a;
}

PYBIND11_MODULE(orb_cuda, mod) {
    mod.def("orb", [](const Bytes &img, int n) {
        if (img.ndim() != 2) throw py::value_error("orb: a grey image (rows, columns) of uint8 is needed");
        const py::ssize_t H = img.shape(0), W = img.shape(1);
        if (H > 32767 || W > 32767 || H * W > (1 << 26)) throw py::value_error("orb: at most 32767 rows and columns and 2^26 pixels");
        if (n < 0 || n > (1 << 24)) throw py::value_error("orb: 0 to 2^24 features");
        const uint8_t *host = img.data();
        std::vector<double> pts;
        std::vector<int64_t> level;
        std::vector<float> response;
        std::vector<uint8_t> desc;
        {
            py::gil_scoped_release nogil;
            static std::mutex one;                           // the device arrays below serve one call at a time
            std::lock_guard<std::mutex> lock(one);
            static Device<uint8_t> px, score, bytes;
            static Device<int> tables, peaks;
            static Device<Corner> measured;
            static Device<Key> keys;
            static Corner *found = nullptr;                  // pinned: 0.2 instead of 0.9 ms for 28 000 corners
            static int room = 0;

            const double factor = 1.2f;
            float scale[LEVELS];
            Pyramid pyr;
            std::vector<int> to;                             // what shrink needs, of all levels
            int quota[LEVELS], at[LEVELS] = {}, left = n;
            const float f = float(1.0 / factor);
            float want = n * (1 - f) / (1 - float(std::pow(double(f), double(LEVELS))));
            for (int l = 0; l < LEVELS; ++l) {
                quota[l] = l + 1 < LEVELS ? int(std::lrintf(want)) : std::max(left, 0);
                left -= quota[l], want *= f;
                scale[l] = float(std::pow(factor, double(l)));
                const float inv = 1.f / scale[l];
                const int w = int(std::lrintf(W * inv)), h = int(std::lrintf(H * inv));
                if (w <= 2 * EDGE || h <= 2 * EDGE || pyr.n < l) continue;
                pyr.level[l] = {w, h, pyr.size};
                pyr.size += w * h, pyr.n = l + 1, at[l] = int(to.size());
                if (l) for (const auto &[from, size] : {std::pair(pyr.level[l - 1].w, w), std::pair(pyr.level[l - 1].h, h)})
                    for (int x = 0; x < size; ++x) {
                        const double s = 1.0 / (double(size) / from) * (x + 0.5) - 0.5;
                        const int i = int(std::floor(s));
                        to.push_back(i < 0 ? 0 : i >= from - 1 ? (from - 1) << 9 : (i << 9) + int(std::lrint((s - i) * 256)));
                    }
            }
            int m = 0;
            if (pyr.n) {
                px.room(pyr.size), score.room(pyr.size), peaks.room(pyr.size);
                check(cudaMemcpy(px.p, host, W * H, cudaMemcpyHostToDevice), "copy to the device");
                tables.put(to.data(), to.size());
                const auto blocks = [](int k) { return (k + 255) / 256; };
                for (int l = 1; l < pyr.n; ++l)
                    shrink<<<blocks(pyr.level[l].w * pyr.level[l].h), 256>>>(px.p, pyr.level[l - 1], pyr.level[l], tables.p + at[l]);
                corners<<<blocks(pyr.size), 256>>>(px.p, pyr, score.p);
                check(cudaGetLastError(), "start");
                const thrust::counting_iterator<int> all(0);
                m = int(thrust::copy_if(thrust::cuda::par, all, all + pyr.size, peaks.p, Peak{score.p, pyr}) - peaks.p);
                if (m) {
                    measure<<<blocks(m), 256>>>(px.p, pyr, score.p, peaks.p, m, measured.room(m));
                    check(cudaGetLastError(), "start");
                    if (m > room) {
                        if (found) check(cudaFreeHost(found), "free");
                        found = nullptr, room = 0;
                        check(cudaMallocHost(&found, 2 * m * sizeof(Corner)), "allocate");
                        room = 2 * m;
                    }
                    measured.get(found, m);
                }
            }
            std::vector<Key> turned;
            std::vector<Ranked> best;
            for (int l = 0, i = 0; l < pyr.n; ++l) {
                best.clear();
                for (; i < m && found[i].level == l; ++i) best.push_back({float(found[i].score), i});
                retain_best(best, 2 * quota[l]);
                for (Ranked &b : best) b.response = found[b.i].response;
                retain_best(best, quota[l]);
                for (const Ranked &b : best) {
                    const Corner &c = found[b.i];
                    const float a = angle(float(c.m01), float(c.m10)) * float(M_PI / 180.f);
                    const int w = pyr.level[l].w, in = c.at - pyr.level[l].at;
                    pts.push_back(float(in % w) * scale[l]), pts.push_back(float(in / w) * scale[l]);
                    level.push_back(l), response.push_back(c.response);
                    turned.push_back({c.at, w, float(std::cos(double(a))), float(std::sin(double(a)))});
                }
            }
            if (const int k = int(level.size())) {
                desc.resize(32 * k);
                keys.put(turned.data(), k);
                describe<<<(32 * k + 255) / 256, 256>>>(px.p, keys.p, k, bytes.room(32 * k));
                check(cudaGetLastError(), "start");
                bytes.get(desc.data(), 32 * k);
            }
        }
        const py::ssize_t k = py::ssize_t(level.size()), two = 2, bytes = 32;
        return py::make_tuple(py::array_t<double>({k, two}, pts.data()), py::array_t<uint8_t>({k, bytes}, desc.data()),
                              py::array_t<int64_t>(k, level.data()), py::array_t<float>(k, response.data()));
    }, py::arg("img"), py::arg("n"));
}
