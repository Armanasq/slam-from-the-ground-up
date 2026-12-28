// Occupancy maps: the twins of slamfoundry.maps.scan_update, one scan's evidence, and of maps._Rows, the map while maps.build
// adds to it. Every beam walks through the voxels as in maps._walk, with the same additions in the same order, so both
// choose the same voxels where rounding decides.
#include "threads.h"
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
__attribute__((always_inline)) static inline void walk(Box &box, const double *o, const int64_t *c0, const double *p, const int64_t *e) {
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

// Walks the beams to the points `first` in parts, one for each eighth of the horizon, each in a box of its own; their union is
// added to the box. A voxel is marked or not, so the order of the beams does not matter.
__attribute__((noinline)) static void walk_parts(Box &box, const threads::Team &team, const double *o, const int64_t *c0, const double *P, double v,
                       const std::vector<py::ssize_t> &first) {
    struct Part {
        std::vector<py::ssize_t> beams;
        int64_t lo[2], hi[2];
        Box box;
    } part[8];
    for (Part &q : part)
        for (int a = 0; a < 2; ++a) q.lo[a] = q.hi[a] = c0[a];
    for (py::ssize_t i : first) {
        const double dx = P[3 * i] / v - o[0], dy = P[3 * i + 1] / v - o[1];
        Part &q = part[(dx < 0) * 4 + (dy < 0) * 2 + (std::fabs(dx) < std::fabs(dy))];
        q.beams.push_back(i);
        for (int a = 0; a < 2; ++a) {                                     // no walk leaves the span from c0 to its end
            const int64_t e = whole(P[3 * i + a] / v);
            q.lo[a] = std::min(q.lo[a], e), q.hi[a] = std::max(q.hi[a], e);
        }
    }
    team.chunks(8, 1, [&](int64_t c, int64_t, int64_t) {
        Part &q = part[c];
        if (q.beams.empty()) return;
        q.box.lo[0] = q.lo[0], q.box.lo[1] = q.lo[1], q.box.lo[2] = box.lo[2];
        q.box.rows = q.hi[1] - q.lo[1] + 1, q.box.words = box.words;
        q.box.crossed.assign((q.hi[0] - q.lo[0] + 1) * q.box.rows * q.box.words, 0);
        for (py::ssize_t i : q.beams) {
            double p[3];
            int64_t e[3];
            for (int a = 0; a < 3; ++a) {
                p[a] = P[3 * i + a] / v;
                e[a] = whole(p[a]);
            }
            walk(q.box, o, c0, p, e);
        }
    });
    for (const Part &q : part) {
        if (q.beams.empty()) continue;
        const uint64_t *from = q.box.crossed.data();
        for (int64_t x = q.lo[0]; x <= q.hi[0]; ++x)
            for (int64_t y = q.lo[1]; y <= q.hi[1]; ++y) {
                uint64_t *to = &box.crossed[((x - box.lo[0]) * box.rows + y - box.lo[1]) * box.words];
                for (int64_t w = 0; w < box.words; ++w) to[w] |= *from++;
            }
    }
}

// Marks the voxels hit, and calls beam(i, point, voxel) for the first point of each: one beam per voxel.
template <class F> static inline void first_points(Box &box, const double *P, py::ssize_t n, double v, F beam) {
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
        if (word & bit) continue;
        word |= bit;
        beam(i, p, e);
    }
}

// Fills the box with one scan: the voxels hit, and those crossed and not hit. False: the scan does not fit (a number that is
// not finite, a key out of range, too large a box).
__attribute__((flatten)) static bool cast(Box &box, const threads::Team &team, const double *origin, const double *P, py::ssize_t n, double v) {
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
    if (team.size() == 1) {
        first_points(box, P, n, v, [&](py::ssize_t, const double *p, const int64_t *e) { walk(box, o, c0, p, e); });
    } else {
        std::vector<py::ssize_t> first;
        first_points(box, P, n, v, [&](py::ssize_t i, const double *, const int64_t *) { first.push_back(i); });
        walk_parts(box, team, o, c0, P, v, first);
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
    int64_t place(int64_t id) {                                           // of the tile: l holds its voxels from 64 times that on
        const size_t s = slot(id);
        if (table[s].id == id) return table[s].at;
        l.resize(l.size() + 64, NAN);
        ids.push_back(id);
        table[s] = {id, int64_t(ids.size()) - 1};
        if (2 * ids.size() > table.size()) {
            table.assign(2 * table.size(), Slot{-1, 0});
            for (size_t t = 0; t < ids.size(); ++t) table[slot(ids[t])] = {ids[t], int64_t(t)};
        }
        return int64_t(ids.size()) - 1;
    }
    float *tile(int64_t id) {
        const int64_t at = place(id);                                     // first: it may move l
        return &l[64 * at];
    }
    float &voxel(int64_t key) {
        return tile(key & ~LOW)[(key >> 42 & 3) << 4 | (key >> 21 & 3) << 2 | (key & 3)];
    }
    // 16 neighbouring words, 4 x 4 rows of the box, are a column of 16 tiles. Returns the bits of any of them.
    uint64_t gather(int64_t w, uint64_t *hit, uint64_t *crossed) const {
        uint64_t any = 0;
        for (int j = 0; j < 16; ++j) {
            const int64_t u = w + ((j >> 2) * box.rows + (j & 3)) * box.words;
            hit[j] = box.hit[u], crossed[j] = box.crossed[u];
            any |= hit[j] | crossed[j];
        }
        return any;
    }
    static uint64_t after(uint64_t any) { return any & ~(uint64_t(15) << (__builtin_ctzll(any) & ~3)); }     // without its first tile
    // Adds the voxels of the tile at x, the one at z .. z + 3 of its column.
    void apply(float *x, const uint64_t *hit, const uint64_t *crossed, int z) const {
        for (int j = 0; j < 16; ++j, x += 4) {
            for (uint64_t b = hit[j] >> z & 15; b; b &= b - 1) odds.step(x[__builtin_ctzll(b)], odds.occ);
            for (uint64_t b = crossed[j] >> z & 15; b; b &= b - 1) odds.step(x[__builtin_ctzll(b)], odds.free);
        }
    }
    // Calls f(w) for the first word of every column in the 4 slabs from x.
    template <class F> void columns(int64_t x, F f) const {
        const int64_t slab = box.rows * box.words;
        for (int64_t y = x; y < x + slab; y += 4 * box.words)
            for (int64_t w = y; w < y + box.words; ++w) f(w);
    }
    // Adds the box to the tiles. The two ways are functions of their own, flattened: in one large function GCC ran out of its
    // allowance for inlining, and one thread was slower.
    __attribute__((noinline, flatten)) void merge_in_turn() {
        const int64_t four = 4 * box.rows * box.words, end = box.hit.size();
        for (int64_t x = 0; x < end; x += four)
            columns(x, [&](int64_t w) {
                uint64_t hit[16], crossed[16];
                for (uint64_t any = gather(w, hit, crossed); any; any = after(any)) {
                    const int z = __builtin_ctzll(any) & ~3;
                    apply(tile(box.key(w) + z), hit, crossed, z);
                }
            });
    }
    // With threads, the columns that hold something are found in chunks, their tiles are then looked up and made one after the
    // other, in the order that one thread takes, and the voxels are added in chunks again.
    __attribute__((noinline)) void merge_in_chunks(const threads::Team &team) {
        const int64_t four = 4 * box.rows * box.words, slabs = box.hit.size() / four;
        std::vector<std::vector<std::pair<int64_t, uint64_t>>> found((slabs + 3) / 4);    // (word, its bits) per chunk
        team.chunks(slabs, 4, [&](int64_t c, int64_t from, int64_t to) {
            for (int64_t t = from; t < to; ++t)
                columns(t * four, [&](int64_t w) {
                    uint64_t hit[16], crossed[16];
                    if (const uint64_t any = gather(w, hit, crossed)) found[c].push_back({w, any});
                });
        });
        std::vector<int64_t> at, first;                                   // the tiles of all columns, and where each chunk starts
        for (const auto &chunk : found) {
            first.push_back(at.size());
            for (const auto &[w, bits] : chunk)
                for (uint64_t any = bits; any; any = after(any)) at.push_back(place(box.key(w) + (__builtin_ctzll(any) & ~3)));
        }
        team.chunks(found.size(), 1, [&](int64_t c, int64_t, int64_t) {
            int64_t i = first[c];
            uint64_t hit[16], crossed[16];
            for (const auto &[w, bits] : found[c]) {
                gather(w, hit, crossed);
                for (uint64_t any = bits; any; any = after(any)) apply(&l[64 * at[i++]], hit, crossed, __builtin_ctzll(any) & ~3);
            }
        });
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
        const threads::Team team;
        py::gil_scoped_release nogil;
        Use use(busy);
        if (!cast(box, team, o, P, n, v)) return false;
        if (team.size() == 1) merge_in_turn();
        else merge_in_chunks(team);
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
        const threads::Team team;
        {
            py::gil_scoped_release nogil;
            fits = cast(box, team, o, P, n, v);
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
