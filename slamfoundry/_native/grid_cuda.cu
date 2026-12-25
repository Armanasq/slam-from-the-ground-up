// A whole 2D scan match on the GPU: table, bound table, rotation of the scan, two-level search and the scores around the best
// pose. The twin of slamfoundry.grid.match up to the fit of its score surface.
//
// All scores are integers. A table holds what a cell adds to the floor, in units of 2^-shift, the last bit of the float32
// values, so a sum is exact and does not depend on the order of the threads. NumPy's double sums are exact too, so the
// two are equal.
#include "cuda.h"
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
using Floats = py::array_t<float, py::array::c_style>;       // no forcecast: a table of doubles is refused, not cut
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Sum = unsigned long long;                              // the 64-bit type atomicAdd takes

constexpr int THREADS = 256, PARTS = 16;                     // threads in a group; threads that share the points of one pose
constexpr int64_t MANY = 1 << 27;                            // elements of the largest array, at most 1 GB

struct Size { int n0, n1; };

// Writes the gains around every reference point, the largest one winning. With f > 1 it writes the bound table instead: the
// maximum over the f x f box that starts at a cell is the gain at the cell of the box nearest to a point. One thread per
// point and cell of its stamp. Cells within `pad` of the edge keep 0, the floor, as in grid.Table.
__global__ void stamp(const int2 *ref, int64_t threads, const uint32_t *gain, int r, int f, int pad, Size n, uint32_t *out) {
    const int64_t id = int64_t(blockIdx.x) * THREADS + threadIdx.x;
    if (id >= threads) return;
    const int side = 2 * r + f, o = int(id % (side * side));
    const int2 p = ref[id / (side * side)];
    const int di = o / side - (r + f - 1), dj = o % side - (r + f - 1), i = p.x + di, j = p.y + dj;
    if (i < 0 || j < 0 || i >= n.n0 - pad || j >= n.n1 - pad || i + f <= pad || j + f <= pad) return;
    const int ri = di > 0 ? di : min(di + f - 1, 0), rj = dj > 0 ? dj : min(dj + f - 1, 0);
    const uint32_t g = gain[(ri + r) * (2 * r + 1) + rj + r];
    uint32_t *cell = out + int64_t(i) * n.n1 + j;
    if (g > *cell) atomicMax(cell, g);
}

struct Turn { double c, s, x, y; };                          // rotation, and translation in the map

// The table cell of every scan point at every angle. NumPy's matrix product may round its last bit differently, so a point
// closer to the edge of a cell than `margin` sets `unsure`, and the caller leaves the match to the CPU. Without a rotation
// nothing is rounded differently. Cells are limited to where some shift may still reach the table (reach).
__global__ void rotate(const double2 *P, int points, const Turn *turn, int64_t threads, double2 origin, double res,
                       double margin, int reach, Size n, int2 *cells, Sum *unsure) {
    const int64_t id = int64_t(blockIdx.x) * THREADS + threadIdx.x;
    if (id >= threads) return;
    const double2 p = P[id % points];
    const Turn q = turn[id / points];
    const double u = (p.x * q.c - p.y * q.s + q.x - origin.x) / res, v = (p.x * q.s + p.y * q.c + q.y - origin.y) / res;
    if (q.s != 0 && (fabs(u - rint(u)) < margin || fabs(v - rint(v)) < margin)) *unsure = 1;
    cells[id] = make_int2(int(fmin(fmax(floor(u), -reach - 1.0), double(n.n0 + reach))),
                          int(fmin(fmax(floor(v), -reach - 1.0), double(n.n1 + reach))));
}

struct Square { int t, a, b; };                              // side x side shifts at angle t, from (a, b) on

// The gain of every pose of many squares, summed over the scan points; an index beyond the table reads its nearest cell.
__global__ void score(const uint32_t *table, Size n, const int2 *cells, int points, const Square *squares, int side, int step,
                      int64_t threads, Sum *out) {
    const int64_t id = int64_t(blockIdx.x) * THREADS + threadIdx.x;
    if (id >= threads) return;
    const int64_t pose = id / PARTS;
    const int o = int(pose % (side * side));
    const Square q = squares[pose / (side * side)];
    const int a = q.a + o / side * step, b = q.b + o % side * step;
    const int2 *cell = cells + int64_t(q.t) * points;
    Sum sum = 0;
    for (int k = int(id % PARTS); k < points; k += PARTS) {
        const int i = min(max(cell[k].x + a, 0), n.n0 - 1), j = min(max(cell[k].y + b, 0), n.n1 - 1);
        sum += table[int64_t(i) * n.n1 + j];
    }
    if (sum) atomicAdd(out + pose, sum);
}

struct Problem {
    std::vector<int2> ref;                                   // cells of the reference points
    std::vector<uint32_t> gain;                              // (2 r + 1)^2, the point in the middle
    const double *P, *angle;                                 // the scan, and the angles of the search
    int points, angles, r, w, f, blocks, pad;                // shifts -w .. w in blocks x blocks blocks of f x f
    Size n;
    double2 origin, x0;
    double res, dth, margin;
};

struct Answer {
    bool sure = false;
    Square at{0, 0, 0};
    Sum gain = 0, around[27];
    int64_t scored = 0, broken = 0;                          // blocks with a pose above their bound: 0 unless there is a bug
};

inline unsigned groups(int64_t threads) { return unsigned((threads + THREADS - 1) / THREADS); }

struct Card {                                                // the device arrays, kept between calls
    Device<int2> ref, cells;
    Device<uint32_t> gain, L, M;
    Device<double> P;
    Device<Turn> turns;
    Device<Square> squares;
    Device<Sum> sums;

    void draw(const Problem &z, int f, Device<uint32_t> &table) {
        const int64_t all = int64_t(z.n.n0) * z.n.n1, threads = int64_t(z.ref.size()) * (2 * z.r + f) * (2 * z.r + f);
        check(cudaMemset(table.room(all), 0, all * sizeof(uint32_t)), "clear a table");
        if (threads) stamp<<<groups(threads), THREADS>>>(ref.p, threads, gain.p, z.r, f, z.pad, z.n, table.p);
        check(cudaGetLastError(), "start a table");
    }
    // The gains of all poses of the squares. With turns, the scan is rotated first; false: a cell is not sure.
    bool add(const Problem &z, const std::vector<Turn> *turn, const Device<uint32_t> &table, const std::vector<Square> &sq,
             int side, int step, std::vector<Sum> &out) {
        const int64_t poses = int64_t(sq.size()) * side * side;
        squares.put(sq.data(), sq.size());
        check(cudaMemset(sums.room(poses + 1), 0, (poses + 1) * sizeof(Sum)), "clear the scores");
        if (turn) {
            const int64_t all = int64_t(turn->size()) * z.points;
            turns.put(turn->data(), turn->size());
            rotate<<<groups(all), THREADS>>>(reinterpret_cast<const double2 *>(P.p), z.points, turns.p, all, z.origin, z.res,
                                             z.margin, z.w, z.n, cells.room(all), sums.p + poses);
            check(cudaGetLastError(), "start the rotation");
        }
        score<<<groups(poses * PARTS), THREADS>>>(table.p, z.n, cells.p, z.points, squares.p, side, step, poses * PARTS,
                                                  sums.p);
        check(cudaGetLastError(), "start the scores");
        out.resize(poses + 1);
        sums.get(out.data(), poses + 1);
        return !out[poses];
    }

    Answer match(const Problem &z) {
        Answer best;
        const int blocks = z.blocks, side = std::min(z.f, 2 * z.w + 1);
        ref.put(z.ref.data(), z.ref.size()), gain.put(z.gain.data(), z.gain.size()), P.put(z.P, 2 * size_t(z.points));
        draw(z, 1, L);
        draw(z, z.f, M);

        std::vector<Turn> turn(z.angles);
        std::vector<Square> sq(z.angles);
        std::vector<Sum> bound, S;
        for (int t = 0; t < z.angles; ++t) {
            turn[t] = {std::cos(z.angle[t]), std::sin(z.angle[t]), z.x0.x, z.x0.y};
            sq[t] = {t, -z.w, -z.w};
        }
        if (!add(z, &turn, M, sq, blocks, z.f, bound)) return best;
        bound.pop_back();

        // Blocks are opened from the largest bound down; of equal bounds the last one comes first, and of equal scores the
        // first one met is kept, as in NumPy. First the best block alone, then all that can still hold the best pose.
        const auto shift = [&](int64_t b, int &a0, int &b0, int &na, int &nb) {
            const int c = int(b % (int64_t(blocks) * blocks));
            a0 = c / blocks * z.f - z.w, b0 = c % blocks * z.f - z.w;
            na = std::min(side, z.w + 1 - a0), nb = std::min(side, z.w + 1 - b0);
        };
        const auto open = [&](const int64_t *list, size_t count) {
            sq.resize(count);
            int a0, b0, na, nb;
            for (size_t k = 0; k < count; ++k) {
                shift(list[k], a0, b0, na, nb);
                sq[k] = {int(list[k] / (int64_t(blocks) * blocks)), a0, b0};
            }
            add(z, nullptr, L, sq, side, 1, S);
            for (size_t k = 0; k < count && bound[list[k]] >= best.gain; ++k) {
                shift(list[k], a0, b0, na, nb);
                Sum most = 0;
                for (int p = 0; p < na; ++p)
                    for (int q = 0; q < nb; ++q) {
                        const Sum s = S[(k * side + p) * side + q];
                        most = std::max(most, s);
                        if (s > best.gain || !best.sure) best.gain = s, best.at = {sq[k].t, a0 + p, b0 + q}, best.sure = true;
                    }
                best.broken += most > bound[list[k]];
            }
        };
        int64_t top = 0;
        for (int64_t b = 0; b < int64_t(bound.size()); ++b)
            if (bound[b] >= bound[top]) top = b;
        open(&top, 1);
        std::vector<int64_t> left;
        for (int64_t b = int64_t(bound.size()) - 1; b >= 0; --b)
            if (b != top && bound[b] >= best.gain) left.push_back(b);
        std::stable_sort(left.begin(), left.end(), [&](int64_t x, int64_t y) { return bound[x] > bound[y]; });
        const size_t turnful = std::max<size_t>(1, (1 << 20) / (size_t(side) * side));
        for (size_t k = 0; k < left.size() && bound[left[k]] >= best.gain; k += turnful)
            open(&left[k], std::min(turnful, left.size() - k));

        best.scored = int64_t(bound.size());                 // NumPy opens the blocks whose bound reaches the best score
        for (int64_t b = 0; b < int64_t(bound.size()); ++b)
            if (bound[b] >= best.gain) {
                int a0, b0, na, nb;
                shift(b, a0, b0, na, nb);
                best.scored += na * nb;
            }

        turn.resize(3), sq.resize(3);                        // the 3 x 3 x 3 poses around the best one
        for (int m = 0; m < 3; ++m) {
            const double th = z.angle[best.at.t] + (m - 1) * z.dth;
            turn[m] = {std::cos(th), std::sin(th), z.x0.x + best.at.a * z.res, z.x0.y + best.at.b * z.res};
            sq[m] = {m, -1, -1};
        }
        best.sure = add(z, &turn, L, sq, 3, 1, S);
        std::copy_n(S.data(), 27, best.around);
        return best;
    }
};

PYBIND11_MODULE(grid_cuda, mod) {
    // None: values that are not finite or do not fit the integers, a size beyond the limits, or a point that lies on the
    // edge of a cell to the last bits; use the CPU code
    mod.def("match", [](const Doubles &ref, const Doubles &P, const Doubles &angles, const Doubles &x0, const Doubles &origin,
                        const std::pair<int64_t, int64_t> &shape, double res, double dth, const Floats &values, float floor,
                        int64_t w, int64_t f, int64_t pad) -> py::object {
        if (ref.ndim() != 2 || P.ndim() != 2 || ref.shape(1) != 2 || P.shape(1) != 2 || angles.ndim() != 1 || x0.ndim() != 1 ||
            x0.shape(0) < 2 || origin.ndim() != 1 || origin.shape(0) != 2)
            throw py::value_error("match: points (n, 2), angles (m,), a guess (x, y, ...) and an origin (x, y) are needed");
        if (values.ndim() != 2 || values.shape(0) != values.shape(1) || values.shape(0) % 2 == 0)
            throw py::value_error("match: the table values around a point must be a square of odd size");
        if (w < 0 || f < 1 || pad < 1 || w > (1 << 20) || f > (1 << 20) || pad > (1 << 20) || !(res > 0))
            throw py::value_error("match: 0 <= w, 1 <= f, 1 <= pad, all at most 2^20, and 0 < res are needed");
        const auto [n0, n1] = shape;
        const int64_t r = values.shape(0) / 2, points = P.shape(0), turns = angles.shape(0), blocks = (2 * w + f) / f;
        const int64_t refs = ref.shape(0), side = std::min(f, 2 * w + 1);
        if (!points || !turns || n0 <= 2 * pad || n1 <= 2 * pad) return py::none();
        if (n0 > MANY || n1 > MANY || n0 * n1 > MANY || points > MANY || turns > MANY || points * turns > MANY || r > 1000 ||
            blocks * blocks > MANY || turns * blocks * blocks > MANY || side * side > MANY || f > MANY / (1 << 10) ||
            refs > MANY || double(refs) * (2 * r + f) * (2 * r + f) > 1e10 || (2 * r + f) * (2 * r + f) > (1 << 30))
            return py::none();

        Problem z;
        z.P = P.data(), z.angle = angles.data(), z.points = int(points), z.angles = int(turns), z.r = int(r), z.w = int(w);
        z.f = int(f), z.blocks = int(blocks), z.pad = int(pad), z.n = {int(n0), int(n1)};
        z.origin = {origin.at(0), origin.at(1)}, z.x0 = {x0.at(0), x0.at(1)}, z.res = res, z.dth = dth;

        // The unit of the integers: the last bit that any of the values uses
        int unit = 0;
        const float *v = values.data();
        const size_t cells = size_t(values.size());
        for (size_t k = 0; k <= cells; ++k) {
            const float x = k < cells ? v[k] : floor;
            if (!(x <= 0 && x >= floor && x >= -FLT_MAX)) return py::none();
            int e, m = int(std::ldexp(std::frexp(x, &e), 24));
            for (e -= 24; m && m % 2 == 0; m /= 2) ++e;
            if (m) unit = std::max(unit, -e);
        }
        const double low = -std::ldexp(double(floor), unit);  // the floor in this unit
        if (!(low < 4294967296.0) || !(low * points < 9007199254740992.0)) return py::none();
        z.gain.resize(cells);
        for (size_t k = 0; k < cells; ++k) z.gain[k] = uint32_t(low + std::ldexp(double(v[k]), unit));

        Answer a;
        {
            py::gil_scoped_release nogil;
            const double far = std::fabs(z.x0.x) + std::fabs(z.x0.y) + std::fabs(z.origin.x) + std::fabs(z.origin.y)
                               + 2 * (w + 1) * res;
            double reach = 0, sum = far + dth;               // sum: not finite when any number is not
            for (int64_t k = 0; k < points; ++k) {
                const double d = std::fabs(z.P[2 * k]) + std::fabs(z.P[2 * k + 1]);
                sum += d, reach = std::max(reach, d);
            }
            for (int64_t t = 0; t < turns; ++t) sum += z.angle[t];
            z.margin = 32 * DBL_EPSILON * (far + reach) / res;    // sin, cos and six roundings, of a last bit or less each
            const double *q = ref.data();
            z.ref.reserve(refs);
            for (int64_t k = 0; k < refs; ++k) {
                const double i = std::floor((q[2 * k] - z.origin.x) / res), j = std::floor((q[2 * k + 1] - z.origin.y) / res);
                sum += q[2 * k] + q[2 * k + 1];
                if (i >= pad && j >= pad && i < double(n0 - pad) && j < double(n1 - pad)) z.ref.push_back({int(i), int(j)});
            }
            if (std::isfinite(sum)) {
                static std::mutex one;                       // the device arrays serve one call at a time
                static Card card;
                std::lock_guard<std::mutex> lock(one);
                a = card.match(z);
            }
        }
        if (!a.sure) return py::none();
        const auto value = [&](Sum gain) { return std::ldexp(double(gain) - low * double(points), -unit); };
        py::array_t<double> around({3, 3, 3});
        std::transform(a.around, a.around + 27, around.mutable_data(), value);
        return py::make_tuple(py::make_tuple(a.at.t, a.at.a, a.at.b), value(a.gain), a.scored, a.broken, around);
    }, py::arg("ref"), py::arg("scan"), py::arg("angles"), py::arg("x0"), py::arg("origin"), py::arg("shape"), py::arg("res"),
       py::arg("dth"), py::arg("values"), py::arg("floor"), py::arg("w"), py::arg("f"), py::arg("pad"));
}
