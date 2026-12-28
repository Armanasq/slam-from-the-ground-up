// The two-level search of correlative scan matching: the twin of slamfoundry.grid._two_level.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
using Table = py::array_t<float, py::array::c_style>;             // no forcecast: a table of doubles is refused, not cut
using Cells = py::array_t<int64_t, py::array::c_style>;

// The bound table (grid.bound_table): maximum over the f x f box that starts at each cell; beyond the edge its last cell
// repeats. Each row is stored by column modulo f, first columns 0, f, 2f, ..., so that the entries a point needs, f
// columns apart, lie side by side: `parts` parts of `seg` columns.
struct Bound {
    int64_t parts, seg;
    std::vector<int64_t> col;                                     // where each column went in its row
    std::unique_ptr<float[]> M;                                   // not a vector, which would first fill it with zeros

    Bound(const float *L, int64_t n0, int64_t n1, int64_t f) : parts(std::min(f, n1)), seg((n1 + f - 1) / f), col(n1) {
        for (int64_t j = 0; j < n1; ++j) col[j] = j % f * seg + j / f;
        M.reset(new float[n0 * parts * seg + 4]);                 // rows are read four columns at a time
        std::fill_n(&M[n0 * parts * seg], 4, 0.0f);
        const int64_t h = std::min(f, n0);
        std::vector<float> up(h * n1), down(n1), row(n1 + f);
        const auto line = [&](int64_t i) { return L + std::min(i, n0 - 1) * n1; };
        const auto larger = [n1](float *o, const float *p, const float *q) {
            for (int64_t j = 0; j < n1; ++j) o[j] = p[j] > q[j] ? p[j] : q[j];
        };
        for (int64_t top = 0; top < n0; top += h) {               // the box of row top + r: the rows from there to the end of
            std::copy_n(line(top + h - 1), n1, &up[(h - 1) * n1]);        // this block (up), and the first r of the next (down)
            for (int64_t r = h - 2; r >= 0; --r) larger(&up[r * n1], &up[(r + 1) * n1], line(top + r));
            for (int64_t r = 0; r < h && top + r < n0; ++r) {
                float *p = row.data();
                std::copy_n(&up[r * n1], n1, p);
                if (r) {
                    larger(down.data(), r > 1 ? down.data() : line(top + h), line(top + h + r - 1));
                    larger(p, p, down.data());
                }
                std::fill(p + n1, p + n1 + f, p[n1 - 1]);         // along the row: boxes of 1, 2, 4, ... columns, then f
                for (int64_t s = 1, k, n = n1 + f; s < f; s += k) {
                    k = std::min(s, f - s), n -= k;
                    for (int64_t j = 0; j < n; ++j) p[j] = p[j] > p[j + k] ? p[j] : p[j + k];
                }
                for (int64_t q = 0; q < parts; ++q) {
                    float *o = &M[((top + r) * parts + q) * seg];
                    float *end = o + seg;
                    for (int64_t j = q; j < n1; j += f) *o++ = p[j];
                    std::fill(o, end, 0.0f);
                }
            }
        }
    }
};

// The search itself. Table values are not positive, so a sum over some of the points is a bound on the sum over all of
// them: an angle or a block is left as soon as it cannot hold the best pose any more. The points are taken in PARTS turns,
// each spread over the whole scan. The blocks are opened from the largest bound down, as in NumPy. A score is a double sum
// of float32 values, exact for the tables of grid.Table, so the order of the points does not matter.
constexpr int64_t PARTS = 16;

struct Search {
    const float *L;
    const int64_t *cells;
    int64_t n0, n1, angles, points, w, f, blocks;                 // shifts -w .. w; block b starts at -w + b f
    double best = -INFINITY;
    int64_t at[3] = {0, 0, 0}, scored = 0, broken = 0;

    // The cell of a point, limited to where some shift may still bring it into the table: beyond, all read the edge.
    int64_t row(int64_t t, int64_t k) const { return std::clamp(cells[2 * (t * points + k)], -w - 1, n0 + w); }
    int64_t col(int64_t t, int64_t k) const { return std::clamp(cells[2 * (t * points + k) + 1], -w - 1, n1 + w); }

    // Adds points part, part + PARTS, ... at angle t to the sums of all blocks (blocks, wide).
    void add(const Bound &B, int64_t t, int64_t part, int64_t wide, double *sum) const {
        const int64_t line = B.parts * B.seg, reach = (blocks - 1) * f;
        for (int64_t k = part; k < points; k += PARTS) {
            const int64_t i = row(t, k) - w, j = col(t, k) - w;
            double *s = sum;
            if (i >= 0 && j >= 0 && i + reach < n0 && j + reach < n1) {
                const float *m = &B.M[i * line + B.col[j]];
                for (int64_t a = 0; a < blocks; ++a, m += f * line)
                    for (int64_t b = 0; b < wide; b += 4, s += 4)
                        for (int c = 0; c < 4; ++c) s[c] += m[b + c];     // exactly four: vector instructions
            } else                                                // outside the table: its nearest cell
                for (int64_t a = 0; a < blocks; ++a, s += wide)
                    for (int64_t b = 0; b < blocks; ++b)
                        s[b] += B.M[std::clamp(i + a * f, int64_t(0), n0 - 1) * line
                                    + B.col[std::clamp(j + b * f, int64_t(0), n1 - 1)]];
        }
    }

    // Scores every pose of a block (angle, block row, block column); keeps the first of the best ones.
    void open(int64_t t, int64_t a, int64_t b, double bound, std::vector<double> &S) {
        const int64_t a0 = a * f - w, b0 = b * f - w, na = std::min(f, w + 1 - a0), nb = std::min(f, w + 1 - b0);
        const int64_t wide = (nb + 3) / 4 * 4;
        S.assign(na * wide, 0.0);
        double top = INFINITY;
        int64_t p1 = 0, q1 = 0;
        for (int64_t part = 0; part < PARTS && !(top < best); ++part) {   // no pose of it can win any more: leave it
            for (int64_t k = part; k < points; k += PARTS) {
                const int64_t i = row(t, k) + a0, j = col(t, k) + b0;
                double *s = S.data();
                if (i >= 0 && j >= 0 && i + na <= n0 && j + wide <= n1)
                    for (int64_t p = 0; p < na; ++p) {
                        const float *l = L + (i + p) * n1 + j;
                        for (int64_t q = 0; q < wide; q += 4, s += 4)
                            for (int c = 0; c < 4; ++c) s[c] += l[q + c];
                    }
                else
                    for (int64_t p = 0; p < na; ++p, s += wide)
                        for (int64_t q = 0; q < nb; ++q)
                            s[q] += L[std::clamp(i + p, int64_t(0), n0 - 1) * n1 + std::clamp(j + q, int64_t(0), n1 - 1)];
            }
            top = -INFINITY;
            for (int64_t p = 0; p < na; ++p)
                for (int64_t q = 0; q < nb; ++q)
                    if (S[p * wide + q] > top) top = S[p * wide + q], p1 = p, q1 = q;
        }
        scored += na * nb;
        broken += top > bound + 1e-6;
        if (top > best) best = top, at[0] = t, at[1] = a0 + p1, at[2] = b0 + q1;
    }

    void run() {
        const Bound B(L, n0, n1, f);
        const int64_t A = blocks, wide = (A + 3) / 4 * 4, size = A * wide;
        std::vector<double> sum(angles * size, 0.0), S;           // columns A .. wide - 1 hold nothing of use
        struct Block { double score; int64_t t, a, b; };
        Block top{-INFINITY, 0, 0, 0};
        const auto each = [&](int64_t t, auto f) {
            for (int64_t a = 0; a < A; ++a)
                for (int64_t b = 0; b < A; ++b) f(Block{sum[t * size + a * wide + b], t, a, b});
        };
        for (int64_t t = 0; t < angles; ++t) {                    // one point in 16, to find a good pose early
            add(B, t, 0, wide, &sum[t * size]);
            each(t, [&](const Block &x) { if (x.score > top.score) top = x; });
        }
        open(top.t, top.a, top.b, INFINITY, S);
        const double low = best;                                  // the best pose scores at least this
        best = -INFINITY, scored = angles * A * A, broken = 0;
        std::vector<Block> left;
        for (int64_t t = 0; t < angles; ++t) {
            bool alive = true;
            for (int64_t p = 1; p < PARTS && alive; ++p) {
                add(B, t, p, wide, &sum[t * size]);
                alive = false;
                each(t, [&](const Block &x) { alive |= x.score >= low; });
            }
            if (alive) each(t, [&](const Block &x) { if (x.score >= low) left.push_back(x); });
        }
        std::reverse(left.begin(), left.end());                   // equal bounds: the last one first, as in NumPy
        std::stable_sort(left.begin(), left.end(), [](const Block &x, const Block &y) { return x.score > y.score; });
        for (const Block &x : left) {
            if (x.score < best) break;
            open(x.t, x.a, x.b, x.score, S);
        }
    }
};

PYBIND11_MODULE(grid, mod) {
    // None: a table that is not finite, or with a positive value, or nothing to search; use the NumPy code
    mod.def("search", [](const Table &L, const Cells &cells, int64_t w, int64_t f) -> py::object {
        if (L.ndim() != 2 || cells.ndim() != 3 || cells.shape(2) != 2)
            throw py::value_error("search: a table (n0, n1) and cells (angles, points, 2) are needed");
        if (w < 0 || f < 1 || w > (1 << 20) || f > (1 << 20))
            throw py::value_error("search: 0 <= w and 1 <= f, both at most 2^20, are needed");
        if (!L.size() || !cells.size()) return py::none();
        const int64_t blocks = (2 * w + f) / f;
        if (double(cells.shape(0)) * double(blocks) * double(blocks + 3) > double(int64_t(1) << 40))     // past 2^64 the count of scores wraps
            throw py::value_error("search: too large, more than 2^40 scores");
        Search z{L.data(), cells.data(), L.shape(0), L.shape(1), cells.shape(0), cells.shape(1), w, f, blocks};
        bool fits = true;
        {
            py::gil_scoped_release nogil;
            for (int64_t i = 0; i < z.n0; ++i) {
                int bad = 0;                                      // an integer sum of flags is vectorised, an early exit is not
                for (int64_t j = 0; j < z.n1; ++j) {
                    const float v = z.L[i * z.n1 + j];
                    bad += !(v <= 0.0f) | !(v > -INFINITY);
                }
                fits &= !bad;
            }
            if (fits) z.run();
        }
        if (!fits) return py::none();
        return py::make_tuple(py::make_tuple(z.at[0], z.at[1], z.at[2]), z.best, z.scored, z.broken);
    }, py::arg("table"), py::arg("cells"), py::arg("w"), py::arg("f"));
}
