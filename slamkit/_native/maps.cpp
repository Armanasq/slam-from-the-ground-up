// One scan's evidence for an occupancy map: the twin of slamkit.maps.scan_update. Every beam walks through the voxels as
// in maps._walk, with the same additions in the same order, so both choose the same voxels where rounding decides.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
using Points = py::array_t<double, py::array::c_style | py::array::forcecast>;

constexpr int64_t OFF = 1 << 20;        // maps.pack: 21 bits per axis
constexpr double MAX_WORDS = 1 << 25;   // of 64 voxels each, in the box that holds a scan: 256 MB

// A box of voxels, one bit each. A row along the last axis starts on a new word, so the bits in order are the keys in order.
struct Box {
    int64_t lo[3], rows, words;         // rows along the second axis, words along the last
    std::vector<uint64_t> hit, crossed;

    void keys(const std::vector<uint64_t> &bits, int64_t *out) const {
        for (size_t w = 0; w < bits.size(); ++w)
            for (uint64_t b = bits[w]; b; b &= b - 1) {
                int64_t row = w / words, k = (w % words) * 64 + __builtin_ctzll(b);
                *out++ = ((row / rows + lo[0] + OFF) << 42) | ((row % rows + lo[1] + OFF) << 21) | (k + lo[2] + OFF);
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

PYBIND11_MODULE(maps, mod) {
    // None: the scan does not fit (a number that is not finite, a key out of range, too large a box); use the NumPy code
    mod.def("scan_update", [](const Points &origin, const Points &points, double v) -> py::object {
        if (origin.ndim() != 1 || origin.shape(0) != 3 || points.ndim() != 2 || points.shape(1) != 3)
            throw py::value_error("scan_update: an origin (3,) and points (N, 3) are needed");
        const double *o0 = origin.data(), *P = points.data();
        const py::ssize_t n = points.shape(0);
        Box box;
        size_t n_hit = 0, n_free = 0;
        bool fits = true;
        {
            py::gil_scoped_release nogil;
            double o[3], lo[3], hi[3];
            int64_t c0[3], slabs = 0;
            for (int a = 0; a < 3; ++a) {
                lo[a] = hi[a] = o[a] = o0[a] / v;
                fits &= std::fabs(o[a]) < OFF;                            // false for NaN
            }
            for (py::ssize_t i = 0; i < n; ++i)
                for (int a = 0; a < 3; ++a) {
                    const double q = P[3 * i + a] / v;
                    fits &= std::fabs(q) < OFF;
                    lo[a] = q < lo[a] ? q : lo[a];
                    hi[a] = q > hi[a] ? q : hi[a];
                }
            if (fits) {
                int64_t top[3];
                for (int a = 0; a < 3; ++a) c0[a] = whole(o[a]), box.lo[a] = whole(lo[a]), top[a] = whole(hi[a]);
                box.rows = top[1] - box.lo[1] + 1;
                box.words = (top[2] - box.lo[2] + 64) / 64;
                slabs = top[0] - box.lo[0] + 1;
                fits = double(slabs) * double(box.rows) * double(box.words) <= MAX_WORDS;
            }
            if (fits) {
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
                    if (word & bit) continue;                             // one beam per voxel, to its first point
                    word |= bit;
                    walk(box, o, c0, p, e);
                }
                for (size_t w = 0; w < box.hit.size(); ++w) box.crossed[w] &= ~box.hit[w];
                n_hit = count(box.hit);
                n_free = count(box.crossed);
            }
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
}
