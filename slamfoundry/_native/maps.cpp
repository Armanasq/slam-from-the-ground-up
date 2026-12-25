// Occupancy maps: the twins of slamfoundry.maps.scan_update, one scan's evidence, and of maps._Rows, the map while maps.build
// adds to it. Every beam walks through the voxels as in maps._walk, with the same additions in the same order, so both
// choose the same voxels where rounding decides.
#include "tiles.h"
#include <cmath>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Points = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Keys = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
using Values = py::array_t<float, py::array::c_style | py::array::forcecast>;

// A box of voxels, one bit each; a word holds 64 of them along the last axis, so the bits in order are the keys in order.
// It starts at multiples of 4, 4 and 64 voxels, and has a multiple of 4 rows and slabs: whole tiles (tiles.h).
struct Box {
    int64_t lo[3], rows, words;         // rows along the second axis, words along the last
    std::vector<uint64_t> hit, crossed;

    int64_t key(int64_t w) const {      // of the first voxel of word w
        const int64_t row = w / words;
        return ((row / rows + lo[0] + OFF) << 42) | ((row % rows + lo[1] + OFF) << 21) | (w % words * 64 + lo[2] + OFF);
    }

    void keys(const std::vector<uint64_t> &bits, int64_t *out) const {
        for (size_t w = 0; w < bits.size(); ++w) {
            if (!bits[w]) continue;
            const int64_t first = key(w);
            for (uint64_t b = bits[w]; b; b &= b - 1) *out++ = first | __builtin_ctzll(b);
        }
    }
};

static size_t count(const std::vector<uint64_t> &bits) {
    size_t n = 0;
    for (uint64_t b : bits) n += __builtin_popcountll(b);
    return n;
}

// floor(x) for |x| < 2^20. Without SSE 4.1, which we may not assume, std::floor is a function call and takes longer.
static inline int64_t whole(double x) {
    int64_t i = int64_t(x);
    return i - (double(i) > x);
}

// Marks the voxels from the origin (in voxel units, in voxel c0) up to the end p in voxel e, e excluded.
static void walk(Box &box, const double *o, const int64_t *c0, const double *p, const int64_t *e) {
    double t[3], dt[3];                 // ray parameter of the next boundary per axis, and between boundaries
    int64_t left[3], n = 0;             // boundaries still to cross
    for (int a = 0; a < 3; ++a) {
        const double d = p[a] - o[a];
        left[a] = std::abs(e[a] - c0[a]);
        n += left[a];
        t[a] = left[a] ? (double(c0[a] + (d > 0)) - o[a]) / d : INFINITY;
        dt[a] = 1.0 / std::fabs(d);     // infinite for d = 0, and then never used
    }
    const int64_t jump_x = p[0] > o[0] ? box.rows * box.words : -box.rows * box.words;
    const int64_t jump_y = p[1] > o[1] ? box.words : -box.words, up = p[2] > o[2] ? 1 : -1;
    const double dx = dt[0], dy = dt[1], dz = dt[2];
    double x = t[0], y = t[1], z = t[2];
    int64_t nx = left[0], ny = left[1], nz = left[2], k = c0[2] - box.lo[2];
    uint64_t *word = &box.crossed[((c0[0] - box.lo[0]) * box.rows + c0[1] - box.lo[1]) * box.words + (k >> 6)];
    for (; n > 0; --n) {
        *word |= uint64_t(1) << (k & 63);
        // The next boundary; the first axis wins a tie. Which of x and y it is cannot be predicted, so that choice is
        // made without a branch. A lidar beam seldom crosses one along z, so that one is a branch. No axis goes past the end.
        const bool in_x = x <= y;
        const double next = in_x ? x : y;
        if (next <= z) {
            const double then = next + (in_x ? dx : dy);
            nx -= in_x;
            ny -= !in_x;
            x = in_x ? (nx ? then : INFINITY) : x;
            y = in_x ? y : (ny ? then : INFINITY);
            word += in_x ? jump_x : jump_y;
        } else {
            word += ((k + up) >> 6) - (k >> 6);
            k += up;
            z = --nz ? z + dz : INFINITY;
        }
    }
}

// Fills the box with one scan: the voxels hit, and those crossed and not hit. False: the scan does not fit (a number that is
// not finite, a key out of range, too large a box).
static bool cast(Box &box, const double *origin, const double *P, py::ssize_t n, double v) {
    double o[3], lo[3], hi[3];
    int64_t c0[3], top[3];
    bool fits = true;
    for (int a = 0; a < 3; ++a) {
        lo[a] = hi[a] = o[a] = origin[a] / v;
        fits &= std::fabs(o[a]) < OFF;                                    // false for NaN
    }
    for (py::ssize_t i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a) {
            const double q = P[3 * i + a] / v;
            fits &= std::fabs(q) < OFF;
            lo[a] = q < lo[a] ? q : lo[a];
            hi[a] = q > hi[a] ? q : hi[a];
        }
    if (!fits) return false;
    for (int a = 0; a < 3; ++a) c0[a] = whole(o[a]), box.lo[a] = whole(lo[a]), top[a] = whole(hi[a]);
    box.lo[0] &= ~int64_t(3), box.lo[1] &= ~int64_t(3), box.lo[2] &= ~int64_t(63);
    box.rows = (top[1] - box.lo[1] + 4) & ~int64_t(3);
    box.words = (top[2] - box.lo[2] + 64) / 64;
    const int64_t slabs = (top[0] - box.lo[0] + 4) & ~int64_t(3);
    if (double(slabs) * double(box.rows) * double(box.words) > MAX_WORDS) return false;
    box.hit.assign(slabs * box.rows * box.words, 0);
    box.crossed.assign(box.hit.size(), 0);
    for (py::ssize_t i = 0; i < n; ++i) {
        double p[3];
        int64_t e[3];
        for (int a = 0; a < 3; ++a) {
            p[a] = P[3 * i + a] / v;
            e[a] = whole(p[a]);
        }
        int64_t k = e[2] - box.lo[2];
        uint64_t &word = box.hit[((e[0] - box.lo[0]) * box.rows + e[1] - box.lo[1]) * box.words + (k >> 6)];
        const uint64_t bit = uint64_t(1) << (k & 63);
        if (word & bit) continue;                                         // one beam per voxel, to its first point
        word |= bit;
        walk(box, o, c0, p, e);
    }
    for (size_t w = 0; w < box.hit.size(); ++w) box.crossed[w] &= ~box.hit[w];
    return true;
}

static void need_scan(const Points &origin, const Points &points) {
    if (origin.ndim() != 1 || origin.shape(0) != 3 || points.ndim() != 2 || points.shape(1) != 3)
        throw py::value_error("an origin (3,) and points (N, 3) are needed");
}

// The map while it is built, its tiles in a hash table.
class Tiles {
    struct Slot { int64_t id; int64_t at; };                              // id -1: free
    const double v;
    const Odds odds;
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    Box box;
    std::vector<Slot> table = std::vector<Slot>(1024, Slot{-1, 0});       // a power of 2, at most half full
    std::vector<int64_t> ids;                                             // of the tiles, in the order they were made
    std::vector<float> l;                                                 // NaN: never seen

    size_t slot(int64_t id) const {
        const size_t mask = table.size() - 1;
        size_t s = (uint64_t(id) * 0x9E3779B97F4A7C15u >> 32) & mask;
        while (table[s].id != id && table[s].id != -1) s = (s + 1) & mask;
        return s;
    }
    float *tile(int64_t id) {
        const size_t s = slot(id);
        if (table[s].id == id) return &l[64 * table[s].at];
        l.resize(l.size() + 64, NAN);
        ids.push_back(id);
        table[s] = {id, int64_t(ids.size()) - 1};
        if (2 * ids.size() > table.size()) {
            table.assign(2 * table.size(), Slot{-1, 0});
            for (size_t t = 0; t < ids.size(); ++t) table[slot(ids[t])] = {ids[t], int64_t(t)};
        }
        return &l[l.size() - 64];
    }
    float &voxel(int64_t key) {
        return tile(key & ~LOW)[(key >> 42 & 3) << 4 | (key >> 21 & 3) << 2 | (key & 3)];
    }
    // Adds the voxels of 16 neighbouring words, 4 x 4 rows of the box: a column of 16 tiles.
    void column(int64_t w) {
        uint64_t hit[16], crossed[16], any = 0;
        for (int j = 0; j < 16; ++j) {
            const int64_t u = w + ((j >> 2) * box.rows + (j & 3)) * box.words;
            hit[j] = box.hit[u], crossed[j] = box.crossed[u];
            any |= hit[j] | crossed[j];
        }
        for (; any; any &= ~(uint64_t(15) << (__builtin_ctzll(any) & ~3))) {
            const int z = __builtin_ctzll(any) & ~3;
            float *x = tile(box.key(w) + z);
            for (int j = 0; j < 16; ++j, x += 4) {
                for (uint64_t b = hit[j] >> z & 15; b; b &= b - 1) odds.step(x[__builtin_ctzll(b)], odds.occ);
                for (uint64_t b = crossed[j] >> z & 15; b; b &= b - 1) odds.step(x[__builtin_ctzll(b)], odds.free);
            }
        }
    }
    static void need_keys(const Keys &keys) {
        if (keys.ndim() != 1) throw py::value_error("an array of keys is needed");
        for (py::ssize_t i = 0; i < keys.size(); ++i)
            if (keys.data()[i] < 0) throw py::value_error("a voxel index is not below 2^20: the voxels are too small for this scene");
    }

  public:
    Tiles(double v, float occ, float free, float lowest, float highest)
        : v(v), odds{occ, free, lowest, highest} {}

    bool add(const Points &origin, const Points &points) {
        need_scan(origin, points);
        const double *o = origin.data(), *P = points.data();
        const py::ssize_t n = points.shape(0);
        py::gil_scoped_release nogil;
        Use use(busy);
        if (!cast(box, o, P, n, v)) return false;
        const int64_t slab = box.rows * box.words, end = box.hit.size();
        for (int64_t x = 0; x < end; x += 4 * slab)
            for (int64_t y = x; y < x + slab; y += 4 * box.words)
                for (int64_t w = y; w < y + box.words; ++w) column(w);
        return true;
    }
    void integrate(const Keys &hit, const Keys &crossed) {
        need_keys(hit), need_keys(crossed);
        Use use(busy);
        for (py::ssize_t i = 0; i < hit.size(); ++i) odds.step(voxel(hit.data()[i]), odds.occ);
        for (py::ssize_t i = 0; i < crossed.size(); ++i) odds.step(voxel(crossed.data()[i]), odds.free);
    }
    void put(const Keys &keys, const Values &values) {
        need_keys(keys);
        if (values.ndim() != 1 || values.size() != keys.size()) throw py::value_error("one value per key is needed");
        Use use(busy);
        for (py::ssize_t i = 0; i < keys.size(); ++i) voxel(keys.data()[i]) = values.data()[i];
    }
    py::tuple arrays() {
        Use use(busy);
        std::vector<Tile> order(ids.size());
        for (size_t t = 0; t < ids.size(); ++t) order[t] = {ids[t], &l[64 * t]};
        return sorted_voxels(order);
    }
};

PYBIND11_MODULE(maps, mod) {
    // None: the scan does not fit; use the NumPy code
    mod.def("scan_update", [](const Points &origin, const Points &points, double v) -> py::object {
        need_scan(origin, points);
        const double *o = origin.data(), *P = points.data();
        const py::ssize_t n = points.shape(0);
        Box box;
        size_t n_hit = 0, n_free = 0;
        bool fits;
        {
            py::gil_scoped_release nogil;
            fits = cast(box, o, P, n, v);
            if (fits) n_hit = count(box.hit), n_free = count(box.crossed);
        }
        if (!fits) return py::none();
        py::array_t<int64_t> hit(n_hit), crossed(n_free);
        int64_t *h = hit.mutable_data(), *f = crossed.mutable_data();
        {
            py::gil_scoped_release nogil;
            box.keys(box.hit, h);
            box.keys(box.crossed, f);
        }
        return py::make_tuple(hit, crossed);
    }, py::arg("origin"), py::arg("points"), py::arg("v"));

    py::class_<Tiles>(mod, "Tiles")
        .def(py::init<double, float, float, float, float>())
        .def("add", &Tiles::add)              // false, and the map as it was: the scan does not fit
        .def("integrate", &Tiles::integrate)
        .def("put", &Tiles::put)
        .def("arrays", &Tiles::arrays);
}
