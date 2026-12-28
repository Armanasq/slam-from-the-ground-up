// The map of slamfoundry.tsdf on the GPU: the twin of tangent_planes, _touched, _fuse and _beams and of the array work around them. A
// depth image or a scan goes over once, the voxels stay on the device until somebody reads them. Which blocks there are, and where, is
// kept in Python: a call returns the blocks that a measurement touches, the next one takes their places. Everything is in
// double precision in the order of the C++ code, a voxel is changed by one thread per measurement, and sums over beams are made by one
// thread in the order of the points, so the results are equal bit for bit.
#include "cuda.h"
#include "tsdf.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>
namespace py = pybind11;
using Dense = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using Store = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Key = unsigned int;                                    // block of the box * 512 + voxel of the block
using Mark = unsigned char;

constexpr int VOXELS = N * N * N;
constexpr int CHUNK = 1 << 12, CHUNKS = 128;                 // blocks in 16 MB, and how many of these a map may have: 2 GB
constexpr double MOST_MARKS = 1 << 28;                       // blocks in the box around a measurement, one byte each
constexpr int64_t MOST_PARTS = 1 << 28;                      // voxels on the beams of a scan: 7 GB
constexpr Key NONE = ~Key(0);

struct Pool {
    float *chunk[CHUNKS];                                    // the distances of its blocks, then their weights
    __device__ float *block(int64_t at) const { return chunk[at / CHUNK] + VOXELS * (at % CHUNK); }
};

// The blocks around a measurement, in the order of their keys.
struct Box {
    int64_t lo[3], n[3];

    __device__ int64_t at(int64_t x, int64_t y, int64_t z) const { return ((x - lo[0]) * n[1] + (y - lo[1])) * n[2] + (z - lo[2]); }
    __device__ void block(int64_t i, int64_t *c) const { c[0] = i / n[2] / n[1] + lo[0], c[1] = i / n[2] % n[1] + lo[1], c[2] = i % n[2] + lo[2]; }
};

struct View {
    int64_t H, W;
    double fx, fy, cx, cy, T[12];                            // T: the first three rows of T_WC
};

struct Pixel {                                               // the plane m . X = q in the camera frame
    double z, q, w, m[3];
};

__device__ int64_t me() { return int64_t(blockIdx.x) * blockDim.x + threadIdx.x; }

// ---------- depth images

// Where a pixel is no measurement, weight 0 and depth 0. W: a weight per pixel, or null, and all have w.
__global__ void read_depth(const double *Z, const double *W, double w, int64_t n, double *z, double *weight) {
    const int64_t i = me();
    if (i >= n) return;
    weight[i] = Z[i] > 0 && Z[i] < INFINITY ? (W ? W[i] : w) : 0.0;
    z[i] = weight[i] > 0 ? Z[i] : 0.0;
}

// The sums along the rows of tangent_planes: of the mask times 1, du, du^2, and of the inverse depth times 1, du.
__global__ void sum_rows(const double *z, View c, int r, double *along) {
    const int64_t i = me(), n = c.H * c.W, x = i % c.W;
    if (i >= n) return;
    double s[5] = {};
    for (int k = 0; k <= 2 * r; ++k) {
        const int64_t to = x + k - r;
        if (to < 0 || to >= c.W) continue;
        const double d = z[i + k - r], u = k - r;
        if (!(d > 0 && d < INFINITY)) continue;
        s[0] += 1.0, s[3] += 1.0 / d;
        if (k == r) continue;
        s[1] += u, s[2] += u * u, s[4] += u * (1.0 / d);
    }
    for (int a = 0; a < 5; ++a) along[a * n + i] = s[a];
}

// The rest of tangent_planes, and the weight and the plane of each pixel as integrate_depth makes them.
__global__ void fit_planes(const double *z, const double *weight, const double *along, View c, int r, double least, Pixel *out) {
    const int64_t i = me(), n = c.H * c.W;
    if (i >= n) return;
    const int64_t x = i % c.W, y = i / c.W;
    const double d = z[i], full = (2 * r + 1) * (2 * r + 1);
    Pixel p = {d, 0.0, 0.0, {0.0, 0.0, 0.0}};
    double s[9] = {};                                        // n, u, w, uu, uw, ww, r, ru, rw
    for (int k = -r; k <= r; ++k) {
        if (y + k < 0 || y + k >= c.H) continue;
        const double *a = along + i + k * c.W, e = k;
        s[0] += a[0], s[1] += a[n], s[3] += a[2 * n], s[6] += a[3 * n], s[7] += a[4 * n];
        if (k) s[2] += e * a[0], s[4] += e * a[n], s[5] += e * e * a[0], s[8] += e * a[3 * n];
    }
    double cosine = 0.0;
    const double px = (double(x) - c.cx) / c.fx, py = (double(y) - c.cy) / c.fy, count = s[0];
    if (d > 0 && d < INFINITY && !(count < full / 2)) {
        const double u = s[1], w = s[2], q = s[6];
        const double uu = s[3] - u * u / count, uw = s[4] - u * w / count, ww = s[5] - w * w / count;
        const double qu = s[7] - u * q / count, qw = s[8] - w * q / count, det = uu * ww - uw * uw;
        const double a = (ww * qu - uw * qw) / det, b = (uu * qw - uw * qu) / det, e = (q - a * u - b * w) / count;
        const double nx = a * c.fx, ny = b * c.fy, nz = e - a * (double(x) - c.cx) - b * (double(y) - c.cy);
        const double size = sqrt(nx * nx + ny * ny + nz * nz);
        p.m[0] = nx / size, p.m[1] = ny / size, p.m[2] = nz / size;
        cosine = e / (size * sqrt(px * px + py * py + 1));
    }
    p.w = weight[i] * (cosine > least ? cosine * cosine : 0.0);
    p.q = d * (px * p.m[0] + py * p.m[1] + p.m[2]);
    out[i] = p;
}

__global__ void face_camera(const double *z, const double *weight, int64_t n, Pixel *out) {
    const int64_t i = me();
    if (i < n) out[i] = {z[i], z[i], weight[i], {0.0, 0.0, 1.0}};
}

// _touched
__global__ void mark_rays(const Pixel *pixels, View c, double trunc, double size, Box box, Mark *mark) {
    const int64_t i = me();
    if (i >= c.H * c.W || !(pixels[i].w > 0)) return;
    const double x = (double(i % c.W) - c.cx) / c.fx, y = (double(i / c.W) - c.cy) / c.fy, z = pixels[i].z;
    const double near = z - trunc > 0 ? z - trunc : 0.0, far = z + trunc;
    double o[3], e[3];
    for (int a = 0; a < 3; ++a) {
        const double r = x * c.T[4 * a] + y * c.T[4 * a + 1] + c.T[4 * a + 2];
        o[a] = (c.T[4 * a + 3] + r * near) / size, e[a] = (c.T[4 * a + 3] + r * far) / size;
    }
    walk(o, e, [&](const int64_t *b) {
        Mark &m = mark[box.at(b[0], b[1], b[2])];
        if (!m) m = 1;
    });
}

struct Marked {
    __device__ bool operator()(Mark m) const { return m; }
};

__global__ void name_blocks(const int64_t *found, int64_t m, Box box, int64_t *keys) {
    const int64_t i = me();
    if (i >= m) return;
    int64_t c[3];
    box.block(found[i], c);
    keys[i] = pack(c);
}

// tsdf._mean, in place: a voxel's distance d and weight g with a new distance
__device__ void mean(float &d, float &g, double new_d, double new_w) {
    const double sum = double(g) + new_w;
    d = float((double(d) * double(g) + new_d * new_w) / sum);
    g = float(sum);
}

// _fuse, one thread per voxel of the touched blocks
__global__ void fuse_voxels(const int64_t *found, const int64_t *at, int64_t m, Box box, const Pixel *pixels, View c, double v, double trunc, Pool pool) {
    const int64_t i = me() / VOXELS;
    const int k = int(me() % VOXELS), of[3] = {k / (N * N), k / N % N, k % N};
    if (i >= m) return;
    int64_t b[3];
    box.block(found[i], b);
    double p[3][3];                                          // axis of the block, camera axis
    for (int a = 0; a < 3; ++a) {
        const double x = (double(b[a] * N + of[a]) + 0.5) * v - c.T[4 * a + 3];
        for (int e = 0; e < 3; ++e) p[a][e] = x * c.T[4 * a + e];
    }
    const double x = p[0][0] + p[1][0] + p[2][0], y = p[0][1] + p[1][1] + p[2][1], z = p[0][2] + p[1][2] + p[2][2];
    if (!(z > 0)) return;
    const double col = c.fx * x / z + c.cx + 0.5, row = c.fy * y / z + c.cy + 0.5;
    if (!(col >= 0 && col < c.W && row >= 0 && row < c.H)) return;
    const Pixel &q = pixels[int64_t(row) * c.W + int64_t(col)];
    if (!(q.w > 0) || !(q.z - z >= -trunc)) return;
    const double e = q.q - (x * q.m[0] + y * q.m[1] + z * q.m[2]);
    if (!(e >= -trunc)) return;
    float *d = pool.block(at[i]) + k;
    mean(d[0], d[CHUNK * VOXELS], e < trunc ? e : trunc, q.w);
}

// ---------- scans

struct Beams {
    const double *P, *beam, *m, *reach, *w;                  // in the world frame
    double t[3], trunc;
    int64_t n;

    // the two ends of beam i, near the sensor and behind the point
    __device__ void ends(int64_t i, double *s, double *e) const {
        const double from = reach[i] - trunc > 0 ? reach[i] - trunc : 0.0;
        for (int a = 0; a < 3; ++a) s[a] = t[a] + beam[3 * i + a] * from, e[a] = P[3 * i + a] + beam[3 * i + a] * trunc;
    }
};

struct Extent {
    double lo[3], hi[3];
};

struct Ends {
    Beams b;
    __device__ Extent operator()(int64_t i) const {
        double s[3], e[3];
        b.ends(i, s, e);
        Extent x;
        for (int a = 0; a < 3; ++a) {
            const bool known = s[a] - e[a] == s[a] - e[a];   // not NaN
            x.lo[a] = !known ? -INFINITY : s[a] < e[a] ? s[a] : e[a];
            x.hi[a] = !known ? INFINITY : s[a] < e[a] ? e[a] : s[a];
        }
        return x;
    }
};

struct Join {
    __host__ __device__ Extent operator()(Extent x, const Extent &y) const {
        for (int a = 0; a < 3; ++a) x.lo[a] = y.lo[a] < x.lo[a] ? y.lo[a] : x.lo[a], x.hi[a] = y.hi[a] > x.hi[a] ? y.hi[a] : x.hi[a];
        return x;
    }
};

struct Length {                                              // voxels on beam i
    Beams b;
    double v;
    __device__ int64_t operator()(int64_t i) const {
        if (i >= b.n) return 0;
        double s[3], e[3], sum = 1;
        b.ends(i, s, e);
        for (int a = 0; a < 3; ++a) sum += fabs(floor(e[a] / v) - floor(s[a] / v));
        return int64_t(sum);
    }
};

struct Part {                                                // of a beam in a voxel
    double d, w;                                             // weight times distance, weight
};

// The first half of _beams: every voxel on every beam, those that do not count as NONE
__global__ void cast(Beams b, const int64_t *first, double v, Box box, Key *key, unsigned *order, Part *part) {
    const int64_t i = me();
    if (i >= b.n) return;
    double o[3], e[3];
    b.ends(i, o, e);
    for (int a = 0; a < 3; ++a) o[a] = o[a] / v, e[a] = e[a] / v;
    const double *p = b.P + 3 * i, *u = b.beam + 3 * i, *m = b.m + 3 * i;
    int64_t j = first[i];
    walk(o, e, [&](const int64_t *c) {
        const double x = p[0] - (double(c[0]) + 0.5) * v, y = p[1] - (double(c[1]) + 0.5) * v, z = p[2] - (double(c[2]) + 0.5) * v;
        const double d = x * m[0] + y * m[1] + z * m[2];
        const bool ok = d >= -b.trunc && x * u[0] + y * u[1] + z * u[2] >= -b.trunc;
        const int64_t local = (c[0] & (N - 1)) * N * N + (c[1] & (N - 1)) * N + (c[2] & (N - 1));
        key[j] = ok ? Key(box.at(c[0] >> 3, c[1] >> 3, c[2] >> 3) * VOXELS + local) : NONE;
        part[j] = {b.w[i] * (d < b.trunc ? d : b.trunc), b.w[i]};
        order[j] = unsigned(j);
        ++j;
    });
}

struct Head {                                                // the first of a voxel in the sorted keys
    const Key *key;
    __device__ bool operator()(int64_t i) const { return key[i] != NONE && (i == 0 || key[i] != key[i - 1]); }
};

__global__ void mark_voxels(const int64_t *head, int64_t m, const Key *key, Mark *mark) {
    const int64_t i = me();
    if (i < m) mark[key[head[i]] / VOXELS] = 1;
}

__global__ void place_blocks(const int64_t *found, const int64_t *at, int64_t m, int64_t *place) {
    const int64_t i = me();
    if (i < m) place[found[i]] = at[i];
}

// The second half of _beams, one thread per voxel, and the change of the map
__global__ void add_voxels(const int64_t *head, int64_t m, const Key *key, const unsigned *order, const Part *part, int64_t parts, const int64_t *place, Pool pool) {
    const int64_t i = me();
    if (i >= m) return;
    const Key k = key[head[i]];
    double d = 0, w = 0;
    for (int64_t j = head[i]; j < parts && key[j] == k; ++j) d += part[order[j]].d, w += part[order[j]].w;
    float *to = pool.block(place[k / VOXELS]) + k % VOXELS;
    mean(to[0], to[CHUNK * VOXELS], d / w, w);
}

static void need(bool ok, const char *what) {
    if (!ok) throw py::value_error(what);
}

class Volume {
    enum Step { NOTHING, IMAGE, IMAGE_BLOCKS, SCAN, SCAN_BLOCKS };
    const double v, trunc;
    const int64_t most;                                      // blocks that the map may have
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    Pool pool = {};
    int64_t chunks = 0;
    Step step = NOTHING;                                     // what the arrays below hold
    View view;
    Beams beams;
    Extent extent;
    Box box;
    double far = 0;                                          // the largest depth of the image, and trunc
    std::vector<int64_t> names;                              // keys of the blocks found
    int64_t blocks_found = 0, voxels_found = 0, parts = 0;
    Device<double> input, weights, z, weight, along;
    Device<Pixel> pixels;
    Device<Mark> mark;
    Device<int64_t> found, keys, at, first, head, place;
    Device<Key> key;
    Device<unsigned> order;
    Device<Part> part;

    static int groups(int64_t threads) { return int((threads + 255) / 256); }
    static void started() { check(cudaGetLastError(), "start"); }
    static void fill(void *p, int byte, size_t n) { check(cudaMemset(p, byte, n), "fill"); }

    // The box of blocks around lo to hi, in metres, one more on each side against rounding. False: too large.
    bool around(const double *lo, const double *hi) {
        double marks = 1;
        for (int a = 0; a < 3; ++a) {
            const double from = std::floor(lo[a] / (N * v)), to = std::floor(hi[a] / (N * v));
            if (!(from > -OFF && to < OFF)) throw py::value_error("a point is not finite, or a block index is not below 2^20");
            box.lo[a] = int64_t(from) - 1, box.n[a] = int64_t(to) - box.lo[a] + 2;
            marks *= double(box.n[a]);
        }
        if (marks > MOST_MARKS) return false;
        const size_t n = size_t(marks);
        fill(mark.room(n), 0, n);
        return true;
    }
    int64_t marks() const { return box.n[0] * box.n[1] * box.n[2]; }

    // The keys of the marked blocks
    void list() {
        const thrust::counting_iterator<int64_t> all(0);
        const int64_t n = marks();
        blocks_found = thrust::count_if(thrust::cuda::par, mark.p, mark.p + n, Marked());
        thrust::copy_if(thrust::cuda::par, all, all + n, mark.p, found.room(blocks_found), Marked());
        names.resize(blocks_found);
        if (!blocks_found) return;
        name_blocks<<<groups(blocks_found), 256>>>(found.p, blocks_found, box, keys.room(blocks_found)), started();
        keys.get(names.data(), blocks_found);
    }

    // The two halves of image_blocks and scan_blocks that run without the interpreter lock. False: it does not fit.
    bool list_image(const double *lo, const double *hi) {
        py::gil_scoped_release nogil;
        step = IMAGE;
        if (!around(lo, hi)) return false;
        const int64_t n = view.H * view.W;
        if (n) mark_rays<<<groups(n), 256>>>(pixels.p, view, trunc, N * v, box, mark.p), started();
        list();
        step = IMAGE_BLOCKS;
        return true;
    }
    bool list_scan() {
        py::gil_scoped_release nogil;
        const auto par = thrust::cuda::par;
        const thrust::counting_iterator<int64_t> all(0);
        step = SCAN;
        if (!around(extent.lo, extent.hi) || marks() * VOXELS >= int64_t(NONE)) return false;
        thrust::transform_exclusive_scan(par, all, all + beams.n + 1, first.room(beams.n + 1), Length{beams, v}, int64_t(0), thrust::plus<int64_t>());
        check(cudaMemcpy(&parts, first.p + beams.n, sizeof parts, cudaMemcpyDeviceToHost), "copy from the device");
        if (parts > MOST_PARTS) return false;
        cast<<<groups(beams.n), 256>>>(beams, first.p, v, box, key.room(parts), order.room(parts), part.room(parts)), started();
        thrust::stable_sort_by_key(par, key.p, key.p + parts, order.p);
        voxels_found = thrust::copy_if(par, all, all + parts, head.room(parts), Head{key.p}) - head.p;
        if (voxels_found) mark_voxels<<<groups(voxels_found), 256>>>(head.p, voxels_found, key.p, mark.p), started();
        list();
        step = SCAN_BLOCKS;
        return true;
    }
    py::object named(bool fits) const { return fits ? py::object(Index(names.size(), names.data())) : py::none(); }

    void places(const Index &to) {
        need(to.ndim() == 1 && to.shape(0) == blocks_found, "a place for each block is needed");
        for (int64_t i = 0; i < blocks_found; ++i) need(to.data()[i] >= 0 && to.data()[i] < chunks * CHUNK, "a place is outside the map");
        if (blocks_found) at.put(to.data(), blocks_found);
    }

    template <class F> void each_chunk(int64_t n, F copy) const {      // copy(chunk, first block, blocks)
        for (int64_t c = 0; c * CHUNK < n; ++c) copy(pool.chunk[c], size_t(c * CHUNK * VOXELS), size_t(std::min<int64_t>(CHUNK, n - c * CHUNK) * VOXELS));
    }

  public:
    Volume(double v, double trunc, int64_t most) : v(v), trunc(trunc), most(std::min<int64_t>(most, int64_t(CHUNK) * CHUNKS)) {
        need(v > 0 && trunc > 0 && trunc < INFINITY, "a voxel size and a truncation distance are needed");
    }
    Volume(const Volume &) = delete;
    ~Volume() {
        for (void *p : {(void *)input.p, (void *)weights.p, (void *)z.p, (void *)weight.p, (void *)along.p, (void *)pixels.p, (void *)mark.p, (void *)found.p,
                        (void *)keys.p, (void *)at.p, (void *)first.p, (void *)head.p, (void *)place.p, (void *)key.p, (void *)order.p, (void *)part.p}) cudaFree(p);
        for (float *p : pool.chunk) cudaFree(p);
    }

    // Makes room for n blocks; new ones are 0. False, and the map as it was: over the limit, or the card is full.
    bool room(int64_t n) {
        Use use(busy);
        if (n > most) return false;
        for (; chunks * CHUNK < n; ++chunks) {
            float *&p = pool.chunk[chunks];
            const cudaError_t e = cudaMalloc(&p, 2 * CHUNK * VOXELS * sizeof(float));
            if (e == cudaErrorMemoryAllocation) return cudaGetLastError(), p = nullptr, false;
            check(e, "allocate");
            fill(p, 0, 2 * CHUNK * VOXELS * sizeof(float));
        }
        return true;
    }

    // The first n blocks, from the processor and back.
    void put(const Store &D, const Store &G, int64_t n) {
        Use use(busy);
        need(D.ndim() == 4 && G.ndim() == 4 && D.shape(0) >= n && G.shape(0) >= n && n >= 0 && n <= chunks * CHUNK, "distances and weights of n blocks, and room for them, are needed");
        for (int a = 1; a < 4; ++a) need(D.shape(a) == N && G.shape(a) == N, "distances and weights (n, 8, 8, 8) are needed");
        const float *d = D.data(), *g = G.data();
        py::gil_scoped_release nogil;
        each_chunk(n, [&](float *p, size_t from, size_t k) {
            check(cudaMemcpy(p, d + from, k * sizeof(float), cudaMemcpyHostToDevice), "copy to the device");
            check(cudaMemcpy(p + CHUNK * VOXELS, g + from, k * sizeof(float), cudaMemcpyHostToDevice), "copy to the device");
        });
    }
    py::tuple get(int64_t n) {
        Use use(busy);
        need(n >= 0 && n <= chunks * CHUNK, "the map has fewer blocks");
        Store D({n, int64_t(N), int64_t(N), int64_t(N)}), G({n, int64_t(N), int64_t(N), int64_t(N)});
        float *d = D.mutable_data(), *g = G.mutable_data();
        {
            py::gil_scoped_release nogil;
            each_chunk(n, [&](const float *p, size_t from, size_t k) {
                check(cudaMemcpy(d + from, p, k * sizeof(float), cudaMemcpyDeviceToHost), "copy from the device");
                check(cudaMemcpy(g + from, p + CHUNK * VOXELS, k * sizeof(float), cudaMemcpyDeviceToHost), "copy from the device");
            });
        }
        return py::make_tuple(D, G);
    }

    // A depth image and its weights, one or one per pixel. fit: planes from windows of 2 fit + 1 pixels, seen at a cosine above
    // least; 0 for planes that face the camera. Returns the largest depth used.
    double image(const Dense &depth, const Dense &given, double fx, double fy, double cx, double cy, int fit, double least) {
        Use use(busy);
        need(depth.ndim() == 2 && fit >= 0 && fit < 100, "a depth image (H, W) and a window of at most 199 pixels are needed");
        const int64_t H = depth.shape(0), W = depth.shape(1), n = H * W;
        need(given.ndim() == 0 || given.ndim() == 2 && given.shape(0) == H && given.shape(1) == W, "a weight, or one per pixel, is needed");
        const double *Z = depth.data(), *G = given.ndim() ? given.data() : nullptr, one = G ? 0 : *given.data();
        step = NOTHING;
        view = {H, W, fx, fy, cx, cy, {}};
        py::gil_scoped_release nogil;
        double peak = 0;
        if (n) {
            input.put(Z, n);
            if (G) weights.put(G, n);
            read_depth<<<groups(n), 256>>>(input.p, G ? weights.p : nullptr, one, n, z.room(n), weight.room(n)), started();
            pixels.room(n);
            if (fit) {
                sum_rows<<<groups(n), 256>>>(z.p, view, fit, along.room(5 * n)), started();
                fit_planes<<<groups(n), 256>>>(z.p, weight.p, along.p, view, fit, least, pixels.p), started();
            } else face_camera<<<groups(n), 256>>>(z.p, weight.p, n, pixels.p), started();
            peak = thrust::reduce(thrust::cuda::par, z.p, z.p + n, 0.0, thrust::maximum<double>());
        }
        step = IMAGE;
        far = peak + trunc;
        return peak;
    }

    // The keys, sorted, of the blocks that the image touches from T_WC, or None: too large a box.
    py::object image_blocks(const Dense &T_WC) {
        Use use(busy);
        need(step == IMAGE || step == IMAGE_BLOCKS, "no image is there");
        need(T_WC.ndim() == 2 && T_WC.shape(0) == 4 && T_WC.shape(1) == 4, "a pose (4, 4) is needed");
        std::copy(T_WC.data(), T_WC.data() + 12, view.T);
        double lo[3], hi[3];                                 // of the pyramid with its tip in the camera that holds all rays
        for (int a = 0; a < 3; ++a) {
            const double *R = view.T + 4 * a;
            lo[a] = hi[a] = R[3];
            for (int corner = 0; corner < 4; ++corner) {
                const double x = ((corner & 1 ? view.W - 1 : 0) - view.cx) / view.fx, y = ((corner & 2 ? view.H - 1 : 0) - view.cy) / view.fy;
                const double p = R[3] + (x * R[0] + y * R[1] + R[2]) * far;
                need(std::fabs(p) < INFINITY, "a point is not finite");
                lo[a] = std::min(lo[a], p), hi[a] = std::max(hi[a], p);
            }
        }
        return named(list_image(lo, hi));
    }

    // Adds the image to the blocks that image_blocks has returned, which are at these places.
    void add_image(const Index &to) {
        Use use(busy);
        need(step == IMAGE_BLOCKS, "the blocks of an image are needed first");
        places(to);
        step = IMAGE;
        if (blocks_found) fuse_voxels<<<groups(blocks_found * VOXELS), 256>>>(found.p, at.p, blocks_found, box, pixels.p, view, v, trunc, pool), started();
    }

    // The points of a scan in the world frame, the unit vectors along their beams, the directions of the planes (None: along the
    // beams), ranges and weights, all above 0, and the place of the sensor. Returns the lowest and the highest coordinates that the beams reach within trunc of the points,
    // infinite where one is NaN.
    py::tuple scan(const Dense &P, const Dense &beam, const std::optional<Dense> &m, const Dense &reach, const Dense &w, const Dense &t) {
        Use use(busy);
        const int64_t n = w.size();
        need(w.ndim() == 1 && reach.size() == n && t.ndim() == 1 && t.size() == 3, "a range and a weight per point and the place of the sensor (3,) are needed");
        for (const Dense *a : {&P, &beam, m ? &*m : &beam}) need(a->ndim() == 2 && a->shape(0) == n && a->shape(1) == 3, "arrays (n, 3) are needed");
        need(n > 0 && n < (1 << 30), "points are needed, and fewer than 2^30");
        step = NOTHING;
        const double *from[5] = {P.data(), beam.data(), m ? m->data() : nullptr, reach.data(), w.data()};
        const double *s = t.data();
        Dense lo(3), hi(3);
        {
            py::gil_scoped_release nogil;
            double *p = input.room(11 * n), *on[5];
            for (int a = 0; a < 5; ++a) {
                const int64_t k = a < 3 ? 3 * n : n;
                on[a] = from[a] ? p : on[1];
                if (!from[a]) continue;
                check(cudaMemcpy(p, from[a], k * sizeof(double), cudaMemcpyHostToDevice), "copy to the device");
                p += k;
            }
            beams = {on[0], on[1], on[2], on[3], on[4], {s[0], s[1], s[2]}, trunc, n};
            const thrust::counting_iterator<int64_t> all(0);
            const Extent none = {{INFINITY, INFINITY, INFINITY}, {-INFINITY, -INFINITY, -INFINITY}};
            extent = thrust::transform_reduce(thrust::cuda::par, all, all + n, Ends{beams}, none, Join());
            step = SCAN;
        }
        std::copy(extent.lo, extent.lo + 3, lo.mutable_data()), std::copy(extent.hi, extent.hi + 3, hi.mutable_data());
        return py::make_tuple(lo, hi);
    }

    // The keys, sorted, of the blocks that the scan touches, or None: too large a box, or too many voxels.
    py::object scan_blocks() {
        Use use(busy);
        need(step == SCAN || step == SCAN_BLOCKS, "no scan is there");
        return named(list_scan());
    }

    void add_scan(const Index &to) {
        Use use(busy);
        need(step == SCAN_BLOCKS, "the blocks of a scan are needed first");
        places(to);
        step = SCAN;
        if (!blocks_found) return;
        place_blocks<<<groups(blocks_found), 256>>>(found.p, at.p, blocks_found, place.room(marks())), started();
        add_voxels<<<groups(voxels_found), 256>>>(head.p, voxels_found, key.p, order.p, part.p, parts, place.p, pool), started();
    }
};

PYBIND11_MODULE(tsdf_cuda, mod) {
    py::class_<Volume>(mod, "Volume")
        .def(py::init<double, double, int64_t>(), py::arg("v"), py::arg("trunc"), py::arg("most") = int64_t(CHUNK) * CHUNKS)
        .def("room", &Volume::room)
        .def("put", &Volume::put)
        .def("get", &Volume::get)
        .def("image", &Volume::image)
        .def("image_blocks", &Volume::image_blocks)
        .def("add_image", &Volume::add_image)
        .def("scan", &Volume::scan)
        .def("scan_blocks", &Volume::scan_blocks)
        .def("add_scan", &Volume::add_scan);
}
