// The map of slamfoundry.maps.build on the GPU: the twin of Tiles in maps.cpp. The points of a scan go over once, the map stays
// on the device, and the keys and log-odds come back once at the end. Every beam makes the additions of maps._walk in the
// same order, in double precision, so it chooses the same voxels. The threads only set bits and take the lowest index of a
// point, and every voxel is changed by one thread per scan, so nothing depends on the order in which they run.
#include "arrays.h"
#include "cuda.h"
#include "tiles.h"
#include <cmath>
#include <memory>
#include <pybind11/pybind11.h>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/merge.h>
#include <thrust/scan.h>
#include <thrust/transform_scan.h>
namespace py = pybind11;
using maps::MAX_WORDS, maps::Odds, maps::OFF, maps::sorted_voxels, maps::Tile, maps::Use;
using Points = arrays::Cast<double>;
using Word = unsigned long long;                             // the type that atomicOr takes; one bit per voxel of a tile

constexpr int CHUNK = 1 << 16, CHUNKS = 128;                 // tiles in 16 MB, and how many of these a map may have: 2 GB

// The tiles that hold a scan, in the order of their ids.
struct Box {
    int lo[3], n[3];                                         // first voxel, a multiple of 4; and size in tiles

    __device__ int word(int x, int y, int z) const { return ((x >> 2) * n[1] + (y >> 2)) * n[2] + (z >> 2); }
    __device__ static Word bit(int x, int y, int z) { return Word(1) << ((x & 3) << 4 | (y & 3) << 2 | (z & 3)); }
    __device__ int64_t id(int w) const {
        const int64_t x = w / n[2] / n[1] * 4 + lo[0], y = w / n[2] % n[1] * 4 + lo[1], z = w % n[2] * 4 + lo[2];
        return (x + OFF) << 42 | (y + OFF) << 21 | (z + OFF);
    }
};

struct Pool {
    float *chunk[CHUNKS];
    __device__ float *tile(int at) const { return chunk[at / CHUNK] + 64 * int64_t(at % CHUNK); }
};

__device__ int64_t me() { return int64_t(blockIdx.x) * blockDim.x + threadIdx.x; }

// Most bits are set already, near the sensor above all: look before writing.
__device__ void set(Word *word, Word bits) {
    if ((*word & bits) != bits) atomicOr(word, bits);
}

__device__ void voxel(const double *p, double v, const Box &box, int *c) {
    for (int a = 0; a < 3; ++a) c[a] = int(floor(p[a] / v)) - box.lo[a];
}

__global__ void mark_hits(const double *P, int n, double v, Box box, Word *hit) {
    const int64_t i = me();
    if (i >= n) return;
    int c[3];
    voxel(P + 3 * i, v, box, c);
    set(hit + box.word(c[0], c[1], c[2]), box.bit(c[0], c[1], c[2]));
}

// The first point in every voxel hit. before: the number of voxels hit in the words before each word.
__global__ void choose_beams(const double *P, int n, double v, Box box, const Word *hit, const int *before, int *first) {
    const int64_t i = me();
    if (i >= n) return;
    int c[3];
    voxel(P + 3 * i, v, box, c);
    const int w = box.word(c[0], c[1], c[2]);
    atomicMin(first + before[w] + __popcll(hit[w] & (box.bit(c[0], c[1], c[2]) - 1)), int(i));
}

// maps._walk, one thread per beam. o: the origin in voxel units.
__global__ void cast(const double *P, const int *first, int beams, double v, double3 o, Box box, Word *crossed) {
    const int64_t i = me();
    if (i >= beams) return;
    const double *q = P + 3 * int64_t(first[i]);
    const double p[3] = {q[0] / v, q[1] / v, q[2] / v}, from[3] = {o.x, o.y, o.z};
    double t[3], dt[3];                                      // ray parameter of the next boundary per axis, and between them
    int c[3], left[3], step[3];                              // boundaries still to cross
    for (int a = 0; a < 3; ++a) {
        const double d = p[a] - from[a], c0 = floor(from[a]);
        c[a] = int(c0) - box.lo[a];
        left[a] = abs(int(floor(p[a])) - int(c0));
        step[a] = d > 0 ? 1 : -1;
        t[a] = left[a] ? (c0 + (d > 0) - from[a]) / d : INFINITY;
        dt[a] = 1.0 / fabs(d);                               // infinite for d = 0, and then never used
    }
    double x = t[0], y = t[1], z = t[2];
    int cx = c[0], cy = c[1], cz = c[2], nx = left[0], ny = left[1], nz = left[2], w = box.word(cx, cy, cz);
    Word bits = 0;                                           // set in word w once the beam leaves it
    for (int n = nx + ny + nz; n > 0; --n) {
        bits |= box.bit(cx, cy, cz);
        if (x <= y && x <= z) cx += step[0], x = --nx ? x + dt[0] : INFINITY;       // the first axis wins a tie
        else if (y <= z) cy += step[1], y = --ny ? y + dt[1] : INFINITY;
        else cz += step[2], z = --nz ? z + dt[2] : INFINITY;
        const int to = box.word(cx, cy, cz);
        if (to != w) set(crossed + w, bits), w = to, bits = 0;
    }
    if (bits) set(crossed + w, bits);
}

struct Touched {
    const Word *hit, *crossed;
    __device__ bool operator()(int w) const { return hit[w] | crossed[w]; }
};

struct Count {
    __device__ int operator()(Word w) const { return __popcll(w); }
};

// Where in the pool the touched tiles are. missing: 1 for those that the map does not have, and 0 once more at the end.
__global__ void find(const int *touched, int m, Box box, const int64_t *ids, const int *at, int tiles, int *place, int *missing) {
    const int64_t i = me();
    if (i > m) return;
    missing[i] = 0;
    if (i == m) return;
    const int64_t id = box.id(touched[i]);
    int lo = 0, hi = tiles;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (ids[mid] < id) lo = mid + 1;
        else hi = mid;
    }
    if (lo < tiles && ids[lo] == id) place[i] = at[lo];
    else missing[i] = 1;
}

// Gives the missing tiles the next places in the pool. rank: the sums of missing before each.
__global__ void add_missing(const int *touched, int m, Box box, const int *missing, const int *rank, int tiles, int *place,
                            int64_t *new_ids, int *new_at) {
    const int64_t i = me();
    if (i >= m || !missing[i]) return;
    place[i] = new_at[rank[i]] = tiles + rank[i];
    new_ids[rank[i]] = box.id(touched[i]);
}

// One thread per voxel of the touched tiles.
__global__ void update(const int *touched, int m, const Word *hit, const Word *crossed, const int *place, Pool pool, Odds odds) {
    const int64_t i = me() / 64;
    const int k = threadIdx.x % 64;
    if (i >= m) return;
    const int w = touched[i];
    if (hit[w] >> k & 1) odds.step(pool.tile(place[i])[k], odds.occ);
    else if (crossed[w] >> k & 1) odds.step(pool.tile(place[i])[k], odds.free);
}

class DeviceTiles {                                          // not Tiles: pybind11 knows classes by name, across modules
    const double v;
    const int most;                                          // tiles that the map may have
    const Odds odds;
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    Pool pool = {};
    int tiles = 0, chunks = 0;
    Device<int64_t> ids, ids2, new_ids;                      // ids sorted, and where each tile is in the pool
    Device<int> at, at2, new_at, before, first, touched, place, missing, rank;
    Device<double> P;
    Device<Word> hit, crossed;

    static int blocks(int64_t threads) { return int((threads + 255) / 256); }
    static void started() { check(cudaGetLastError(), "start"); }
    static int read(const int *p) {                          // waits for the kernels before it, and sees their errors
        int x;
        check(cudaMemcpy(&x, p, sizeof x, cudaMemcpyDeviceToHost), "copy from the device");
        return x;
    }
    static void fill(void *p, int byte, size_t n) { check(cudaMemset(p, byte, n), "fill"); }

  public:
    DeviceTiles(double v, float occ, float free, float lowest, float highest, int most)
        : v(v), most(std::min(most, CHUNK * CHUNKS)), odds{occ, free, lowest, highest} {}
    DeviceTiles(const DeviceTiles &) = delete;
    ~DeviceTiles() {
        for (void *p : {(void *)ids.p, (void *)ids2.p, (void *)new_ids.p, (void *)at.p, (void *)at2.p, (void *)new_at.p,
                        (void *)before.p, (void *)first.p, (void *)touched.p, (void *)place.p, (void *)missing.p, (void *)rank.p,
                        (void *)P.p, (void *)hit.p, (void *)crossed.p}) cudaFree(p);
        for (float *p : pool.chunk) cudaFree(p);
    }

    bool add(const Points &origin, const Points &points) {
        if (origin.ndim() != 1 || origin.shape(0) != 3 || points.ndim() != 2 || points.shape(1) != 3)
            throw py::value_error("an origin (3,) and points (N, 3) are needed");
        const double *o = origin.data(), *X = points.data();
        const py::ssize_t n = points.shape(0);
        py::gil_scoped_release nogil;
        Use use(busy);
        if (!(v > 0) || n > (1 << 30)) return false;
        double lo[3] = {o[0], o[1], o[2]}, hi[3] = {o[0], o[1], o[2]}, words = 1;
        bool finite = std::isfinite(o[0] + o[1] + o[2]);
        for (py::ssize_t i = 0; i < n; ++i)
            for (int a = 0; a < 3; ++a) {
                const double x = X[3 * i + a];
                finite &= std::fabs(x) < INFINITY;           // false for NaN
                lo[a] = x < lo[a] ? x : lo[a];
                hi[a] = x > hi[a] ? x : hi[a];
            }
        if (!finite) return false;
        Box box;
        for (int a = 0; a < 3; ++a) {
            const double first = std::floor(lo[a] / v), last = std::floor(hi[a] / v);
            if (!(first > -OFF && last < OFF)) return false;
            box.lo[a] = int(first) & ~3;
            box.n[a] = (int(last) - box.lo[a]) / 4 + 1;
            words *= box.n[a];
        }
        if (words > MAX_WORDS) return false;
        if (!n) return true;
        const int W = int(words), N = int(n);
        const auto par = thrust::cuda::par;

        P.put(X, 3 * n);
        fill(hit.room(W + 1), 0, (W + 1) * sizeof(Word));    // one more: its sum before is the sum of all
        fill(crossed.room(W), 0, W * sizeof(Word));
        mark_hits<<<blocks(n), 256>>>(P.p, N, v, box, hit.p), started();
        thrust::transform_exclusive_scan(par, hit.p, hit.p + W + 1, before.room(W + 1), Count(), 0, thrust::plus<int>());
        const int beams = read(before.p + W);
        fill(first.room(beams), 0x7f, beams * sizeof(int));  // more than any index
        choose_beams<<<blocks(n), 256>>>(P.p, N, v, box, hit.p, before.p, first.p), started();
        cast<<<blocks(beams), 256>>>(P.p, first.p, beams, v, double3{o[0] / v, o[1] / v, o[2] / v}, box, crossed.p), started();

        const thrust::counting_iterator<int> all(0);
        const int m = int(thrust::copy_if(par, all, all + W, touched.room(W), Touched{hit.p, crossed.p}) - touched.p);
        find<<<blocks(m + 1), 256>>>(touched.p, m, box, ids.p, at.p, tiles, place.room(m + 1), missing.room(m + 1)), started();
        thrust::exclusive_scan(par, missing.p, missing.p + m + 1, rank.room(m + 1));
        const int more = read(rank.p + m);
        if (tiles + more > most) return false;     // nothing has changed in the map yet
        for (; chunks * CHUNK < tiles + more; ++chunks) {
            float *&p = pool.chunk[chunks];
            if (!p) check(cudaMalloc(&p, CHUNK * 64 * sizeof(float)), "allocate");
            fill(p, 0xff, CHUNK * 64 * sizeof(float));       // NaN
        }
        if (more) {
            add_missing<<<blocks(m), 256>>>(touched.p, m, box, missing.p, rank.p, tiles, place.p, new_ids.room(more),
                                            new_at.room(more)), started();
            const int room = 2 * (tiles + more);
            if (ids2.size < size_t(tiles + more)) ids2.room(room), at2.room(room);
            thrust::merge_by_key(par, ids.p, ids.p + tiles, new_ids.p, new_ids.p + more, at.p, new_at.p, ids2.p, at2.p);
            std::swap(ids, ids2), std::swap(at, at2);
            tiles += more;
        }
        update<<<blocks(64 * int64_t(m)), 256>>>(touched.p, m, hit.p, crossed.p, place.p, pool, odds), started();
        return true;
    }

    py::tuple arrays() {
        Use use(busy);
        std::vector<Tile> order(tiles);
        std::unique_ptr<float[]> l(new float[size_t(tiles) * 64]);
        {
            py::gil_scoped_release nogil;
            std::vector<int64_t> id(tiles);
            std::vector<int> where(tiles);
            ids.get(id.data(), tiles), at.get(where.data(), tiles);
            for (int c = 0; c * CHUNK < tiles; ++c)
                check(cudaMemcpy(&l[size_t(c) * CHUNK * 64], pool.chunk[c], std::min(CHUNK, tiles - c * CHUNK) * 64 * sizeof(float),
                                 cudaMemcpyDeviceToHost), "copy from the device");
            for (int t = 0; t < tiles; ++t) order[t] = {id[t], &l[size_t(where[t]) * 64]};
        }
        return sorted_voxels(order);
    }
};

PYBIND11_MODULE(maps_cuda, mod) {
    py::class_<DeviceTiles>(mod, "Tiles")
        .def(py::init<double, float, float, float, float, int>(), py::arg("v"), py::arg("occ"), py::arg("free"),
             py::arg("lowest"), py::arg("highest"), py::arg("most") = CHUNK * CHUNKS)
        .def("add", &DeviceTiles::add)       // false, and the map as it was: the scan or the map does not fit
        .def("arrays", &DeviceTiles::arrays);
}
