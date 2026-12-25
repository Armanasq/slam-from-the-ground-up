// The local map of slamfoundry.lio: its update (LocalMap.add with the search structure), the nearest neighbours of a scan in
// it, and one iteration's normal equations. The twins are voxel_keys, keep_first_per_voxel, SciPy's k-d tree and
// _p2pl_normal_equations.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

static py::ssize_t rows_of(const Array &a, const std::string &what) {
    if (a.ndim() != 2 || a.shape(1) != 3) throw py::value_error(what + ": an (N, 3) array is needed");
    return a.shape(0);
}

static void need_finite(const Array &a, const std::string &what) {               // as SciPy's k-d tree does
    for (py::ssize_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a.data()[i])) throw py::value_error(what + ": every coordinate must be finite");
}

static inline int64_t ifloor(double v) {
    const int64_t i = static_cast<int64_t>(v);
    return i - (v < static_cast<double>(i));
}

// ---------- the map ----------

struct Point { double x, y, z; int32_t id, level; };          // level: the voxel's index in z, for the filter
struct Near { double d2; Point p; };

// lio._smallest_eigvec, operation by operation. False if the neighbourhood is not a plane (eq-planar).
static bool plane_normal(double s00, double s01, double s02, double s11, double s12, double s22, double planar_gate,
                         double line_gate, double *n) {
    const double q = (s00 + s11 + s22) / 3;
    const double p1 = s01 * s01 + s02 * s02 + s12 * s12;
    const double p = std::sqrt(((s00 - q) * (s00 - q) + (s11 - q) * (s11 - q) + (s22 - q) * (s22 - q) + 2 * p1) / 6);
    if (p < 1e-15) return false;
    const double b00 = (s00 - q) / p, b11 = (s11 - q) / p, b22 = (s22 - q) / p, b01 = s01 / p, b02 = s02 / p, b12 = s12 / p;
    const double det = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02) + b02 * (b01 * b12 - b11 * b02);
    const double phi = std::acos(std::min(1.0, std::max(-1.0, det / 2))) / 3;
    const double lam = q + 2 * p * std::cos(phi + 2 * M_PI / 3), lmax = q + 2 * p * std::cos(phi);
    if (!(planar_gate * (3 * q - lam - lmax) >= lam && 3 * q - lam - lmax >= line_gate * lmax)) return false;
    const double a00 = s00 - lam, a11 = s11 - lam, a22 = s22 - lam;
    const double c[3][3] = {{s01 * s12 - s02 * a11, s02 * s01 - a00 * s12, a00 * a11 - s01 * s01},
                            {s01 * a22 - s02 * s12, s02 * s02 - a00 * a22, a00 * s12 - s01 * s02},
                            {a11 * a22 - s12 * s12, s12 * s02 - s01 * a22, s01 * s12 - a11 * s02}};
    double best = -1.0;
    int k = 0;
    for (int i = 0; i < 3; ++i) {
        const double nn = c[i][0] * c[i][0] + c[i][1] * c[i][1] + c[i][2] * c[i][2];
        if (nn > best) best = nn, k = i;
    }
    const double s = 1.0 / std::sqrt(best);
    for (int a = 0; a < 3; ++a) n[a] = c[k][a] * s;
    return true;
}

// The plane through k neighbours: its unit normal n and their centroid m; not `ok` if they fail eq-planar. The sums run
// in the order of the neighbours, as in NumPy: another order would give other last bits.
struct Plane {
    double n[3], m[3];
    bool ok;

    void fit(const Near *Q, int k, double planar_gate, double line_gate) {
        double m0 = 0, m1 = 0, m2 = 0;
        for (int a = 0; a < k; ++a) m0 += Q[a].p.x, m1 += Q[a].p.y, m2 += Q[a].p.z;
        m0 /= k, m1 /= k, m2 /= k;
        double s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
        for (int a = 0; a < k; ++a) {
            const double d0 = Q[a].p.x - m0, d1 = Q[a].p.y - m1, d2 = Q[a].p.z - m2;
            s00 += d0 * d0, s01 += d0 * d1, s02 += d0 * d2, s11 += d1 * d1, s12 += d1 * d2, s22 += d2 * d2;
        }
        m[0] = m0, m[1] = m1, m[2] = m2;
        ok = plane_normal(s00, s01, s02, s11, s12, s22, planar_gate, line_gate, n);
    }
};


// The k nearest points found so far, by distance (equal distances: the lower index first), closer than the bound
struct Best {
    Near *near;
    int k, found = 0;
    double r2;                                             // squared distance that a point must beat

    Best(Near *near, int k, double bound) : near(near), k(k), r2(bound * bound) {}

    void offer(const Point &p, const double *q) {
        const double dx = p.x - q[0], dy = p.y - q[1], dz = p.z - q[2];
        const double d2 = dx * dx + dy * dy + dz * dz;
        if (!(d2 < r2 || (found == k && d2 == r2 && p.id < near[k - 1].p.id))) return;
        int a = found < k ? found++ : k - 1;
        for (; a > 0 && (near[a - 1].d2 > d2 || (near[a - 1].d2 == d2 && near[a - 1].p.id > p.id)); --a) near[a] = near[a - 1];
        near[a] = {d2, p};
        if (found == k) r2 = near[k - 1].d2;
    }
};

// The map points in vertical columns of edge `cell`, sorted by height in each. Column (ix, iy) goes to bin
// (ix mod width, iy mod width). Columns that share a bin only cost time, because every point's distance is computed.
class Grid {
public:
    // Of the rows of A followed by those of B: the first n points of every voxel of edge `cell`. Those of them within
    // max_range of the origin o are kept and copied to P, which has room for all rows. Returns their number, or -1 for
    // what is left to NumPy: a coordinate that is not finite or beyond the 2^20 voxels that lio.voxel_keys can tell
    // apart, and more than 100 points per voxel, because counting them scans the column.
    py::ssize_t fill(const double *A, py::ssize_t na, const double *B, py::ssize_t nb, double cell, double n,
                     const double *o, double max_range, double *P) {
        const py::ssize_t N = na + nb;
        const auto row = [&](py::ssize_t i) { return i < na ? A + 3 * i : B + 3 * (i - na); };
        if (n > 100 && n < N) return -1;
        cell_ = cell;
        while (width_ < 2048 && 2 * width_ * width_ < N) width_ *= 2;
        std::vector<uint64_t> key(N);
        std::vector<int32_t> &first = start_;
        first.assign(width_ * width_ + 1, 0);
        for (py::ssize_t i = 0; i < N; ++i) {
            const double *p = row(i);
            int64_t v[3];
            for (int a = 0; a < 3; ++a) {
                const double u = p[a] / cell;
                if (!(std::fabs(u) < 1048576.0)) return -1;
                v[a] = ifloor(u) + 1048576;
            }
            key[i] = static_cast<uint64_t>(v[0] << 42 | v[1] << 21 | v[2]);
            ++first[bin_of(v[0], v[1]) + 1];
        }
        for (size_t b = 1; b < first.size(); ++b) first[b] += first[b - 1];

        std::vector<int32_t> end(first.begin(), first.end() - 1), number(N);           // number: the row of P, or -1
        const double far2 = max_range * max_range;
        pts_.reset(new Point[N]);
        for (py::ssize_t i = 0; i < N; ++i) {              // the filter: each row into its column
            const int64_t b = bin_of(static_cast<int64_t>(key[i] >> 42), static_cast<int64_t>(key[i] >> 21));
            const int32_t level = static_cast<int32_t>(key[i] & 0x1FFFFF);
            int64_t count = 0;
            if (n < N)
                for (int32_t j = first[b]; j < end[b]; ++j) count += pts_[j].level == level && key[pts_[j].id] == key[i];
            if (!(count < n)) continue;
            const double *p = row(i);
            pts_[end[b]++] = {p[0], p[1], p[2], static_cast<int32_t>(i), level};
            const double dx = p[0] - o[0], dy = p[1] - o[1], dz = p[2] - o[2];
            const bool near = dx * dx + dz * dz + dy * dy < far2;                // the order in which einsum adds them
            number[i] = near ? n_++ : -1;
            if (near) P = std::copy_n(p, 3, P);
        }

        int32_t used = 0;
        for (size_t b = 0; b + 1 < first.size(); ++b) {    // close the gaps, renumber, sort by height
            const int32_t from = used;
            for (int32_t j = first[b]; j < end[b]; ++j)
                if (number[pts_[j].id] >= 0) {
                    pts_[used] = pts_[j];
                    pts_[used].id = number[pts_[j].id];
                    ++used;
                }
            if (used - from > 1)
                std::sort(pts_.get() + from, pts_.get() + used, [](const Point &a, const Point &b) { return a.z < b.z; });
            first[b] = from;
        }
        first.back() = used;
        return n_;
    }

    // Calls each(i, neighbours, their number) for every query in turn, with the k nearest points closer than ub.
    template <class F> void search(const double *Q, py::ssize_t n, int k, double ub, F each) {
        std::lock_guard<std::mutex> lock(busy_);           // the kept candidates change
        std::vector<Near> near(k);
        const bool keep = n <= (1 << 20) / (k + EXTRA);    // more would take too much memory
        if (keep && (static_cast<py::ssize_t>(anchors_.size()) != n || keep_ != k + EXTRA || ub_ != ub)) {
            keep_ = k + EXTRA, ub_ = ub;
            anchors_.assign(n, Anchor{{0, 0, 0}, -1.0, 0});
            kept_.resize(n * keep_);
            wide_.resize(keep_);
        }
        for (py::ssize_t i = 0; i < n; ++i)
            each(i, near.data(), keep ? nearest_kept(i, Q + 3 * i, k, ub, near.data()) : nearest(Q + 3 * i, k, ub, near.data()));
    }

    // The same with planes: each(i, the plane through the k neighbours) for every query that has k. A plane is fitted
    // again only if its neighbours, or their order, are not those of the previous call.
    template <class F> void planes(const double *Q, py::ssize_t n, int k, double ub, double planar_gate, double line_gate, F each) {
        search(Q, n, k, ub, [&](py::ssize_t i, const Near *near, int found) {
            if (i == 0 && (static_cast<py::ssize_t>(planes_.size()) != n || static_cast<py::ssize_t>(fitted_.size()) != n * k ||
                           planar_ != planar_gate || line_ != line_gate)) {
                planes_.resize(n);
                fitted_.assign(n * k, -1);
                planar_ = planar_gate, line_ = line_gate;
            }
            if (found < k) return;
            int32_t *ids = &fitted_[i * k];
            bool same = true;
            for (int a = 0; a < k; ++a) same &= ids[a] == near[a].p.id, ids[a] = near[a].p.id;
            if (!same) planes_[i].fit(near, k, planar_gate, line_gate);
            each(i, planes_[i]);
        });
    }

    py::ssize_t size() const { return n_; }

private:
    struct Anchor { double q[3], reach; int n; };
    static constexpr int EXTRA = 4;                        // candidates kept beyond the k

    int64_t bin_of(int64_t ix, int64_t iy) const { return (ix & (width_ - 1)) * width_ + (iy & (width_ - 1)); }

    void column(int64_t ix, int64_t iy, const double *q, Best &best) const {
        const int64_t b = bin_of(ix, iy);
        for (int32_t j = start_[b]; j < start_[b + 1]; ++j) {
            const double dz = pts_[j].z - q[2];
            if (dz * dz <= best.r2) best.offer(pts_[j], q);
            else if (dz > 0) break;
        }
    }

    // Square rings of columns around the query's own, outwards, until no closer point can exist.
    int nearest(const double *q, int k, double ub, Near *near) const {
        const double u = q[0] / cell_, v = q[1] / cell_;
        if (std::fabs(u) < 1e12 && std::fabs(v) < 1e12) {
            Best best(near, k, ub);
            const int64_t cx = ifloor(u), cy = ifloor(v);
            // Distances to the four sides of the query's column, less what rounding can move a point across a side
            const double slack = 8 * DBL_EPSILON * (std::fabs(q[0]) + std::fabs(q[1]) + cell_ * width_);
            const double x0 = q[0] - cx * cell_ - slack, x1 = (cx + 1) * cell_ - q[0] - slack;
            const double y0 = q[1] - cy * cell_ - slack, y1 = (cy + 1) * cell_ - q[1] - slack;
            const auto gap = [this](int64_t d, double low, double high) {        // to the column d places away
                return d == 0 ? 0.0 : std::max(0.0, d > 0 ? high + (d - 1) * cell_ : low + (-d - 1) * cell_);
            };
            const double side = std::min(std::min(x0, x1), std::min(y0, y1));
            column(cx, cy, q, best);
            for (int64_t r = 1; r <= (width_ - 1) / 2; ++r) {
                const double ring = std::max(0.0, side + (r - 1) * cell_);
                if (ring * ring >= best.r2) return best.found;
                for (int64_t dx = -r; dx <= r; ++dx) {
                    const double gx = gap(dx, x0, x1);
                    for (int64_t dy = -r; dy <= r; dy += std::abs(dx) == r ? 1 : 2 * r) {
                        const double gy = gap(dy, y0, y1);
                        if (gx * gx + gy * gy < best.r2) column(cx + dx, cy + dy, q, best);
                    }
                }
            }
        }
        Best best(near, k, ub);                            // a further ring would visit bins twice: look at every point
        for (int32_t j = 0; j < n_; ++j) best.offer(pts_[j], q);
        return best.found;
    }

    // The same answer, from the candidates kept for query i of the previous call where they still decide it: between two
    // iterations of a registration a point moves by millimetres. The candidates are the nearest points of an earlier
    // position of the query, its anchor. Every other point is at least `reach` from the anchor, so at least
    // reach - |q - anchor| from q, and does not matter if the k-th candidate is closer than that.
    int nearest_kept(py::ssize_t i, const double *q, int k, double ub, Near *near) {
        Point *c = kept_.data() + i * keep_;
        Anchor &a = anchors_[i];
        const double mx = q[0] - a.q[0], my = q[1] - a.q[1], mz = q[2] - a.q[2];
        const double moved = std::sqrt(mx * mx + my * my + mz * mz);
        for (bool fresh = false;; fresh = true) {
            Best best(near, k, ub);
            for (int j = 0; j < a.n; ++j) best.offer(c[j], q);
            if (fresh || std::sqrt(best.r2) + moved < a.reach * (1 - 1e-12)) return best.found;
            const double wide = 1.1 * ub;
            a.n = nearest(q, keep_, wide, wide_.data());
            a.reach = a.n == keep_ ? std::sqrt(wide_[keep_ - 1].d2) : wide;
            std::copy(q, q + 3, a.q);
            for (int j = 0; j < a.n; ++j) c[j] = wide_[j].p;
        }
    }

    double cell_ = 0;
    int64_t width_ = 64;                                   // a power of two
    int32_t n_ = 0;
    std::unique_ptr<Point[]> pts_;                         // not a vector, which would set 3 MB to zero first
    std::vector<int32_t> start_;                           // the points of bin b are start_[b] to start_[b + 1]
    std::mutex busy_;
    std::vector<Anchor> anchors_;
    std::vector<Point> kept_;
    std::vector<Near> wide_;
    std::vector<Plane> planes_;
    std::vector<int32_t> fitted_;                          // the k neighbours of each plane
    int keep_ = 0;
    double ub_ = 0, planar_ = 0, line_ = 0;
};

// ---------- point-to-plane normal equations ----------

struct Normal {
    double c;
    const double *o;
    double H[36] = {}, g[6] = {};
    int64_t used = 0;

    void add(const double *P, const Plane &plane) {
        if (!plane.ok) return;
        ++used;
        const double *n = plane.n, *m = plane.m;
        const double r = n[0] * (P[0] - m[0]) + n[1] * (P[1] - m[1]) + n[2] * (P[2] - m[2]);
        const double p0 = P[0] - o[0], p1 = P[1] - o[1], p2 = P[2] - o[2];
        const double t = c * c / (c * c + r * r), w = t * t;
        const double J[6] = {n[0], n[1], n[2], p1 * n[2] - p2 * n[1], p2 * n[0] - p0 * n[2], p0 * n[1] - p1 * n[0]};
        for (int u = 0; u < 6; ++u) {
            g[u] += w * r * J[u];
            for (int v = 0; v < 6; ++v) H[6 * u + v] += w * J[u] * J[v];
        }
    }
};

PYBIND11_MODULE(lidar, mod) {
    // LocalMap.add for the rows of A followed by those of B: the new map and its grid, or None where `fill` gives up
    mod.def("update", [](const Array &A, const Array &B, double cell, double n, const Array &o, double max_range) -> py::object {
        const py::ssize_t na = rows_of(A, "update"), nb = rows_of(B, "update");
        if (o.ndim() != 1 || o.shape(0) != 3) throw py::value_error("update: the origin must have 3 numbers");
        if (!(cell > 0) || !std::isfinite(cell)) throw py::value_error("update: the voxel must be positive");
        if (na + nb >= std::numeric_limits<int32_t>::max()) throw py::value_error("update: too many points");
        const double *a = A.data(), *b = B.data(), *c = o.data();
        auto grid = std::make_unique<Grid>();
        py::array_t<double> P({na + nb, static_cast<py::ssize_t>(3)});
        double *w = P.mutable_data();
        py::ssize_t kept;
        {
            py::gil_scoped_release nogil;
            kept = grid->fill(a, na, b, nb, cell, n, c, max_range, w);
        }
        if (kept < 0) return py::none();
        P.resize({kept, static_cast<py::ssize_t>(3)});
        return py::make_tuple(P, std::move(grid));
    }, py::arg("A"), py::arg("B"), py::arg("cell"), py::arg("n"), py::arg("o"), py::arg("max_range"));

    py::class_<Grid>(mod, "Grid")
        // cKDTree.query: distances and indices, (inf, number of points) where there are fewer than k
        .def("query", [](Grid &grid, const Array &Q, int k, double ub) {
            const py::ssize_t n = rows_of(Q, "query");
            if (k < 1) throw py::value_error("query: k must be at least 1");
            need_finite(Q, "query");
            py::array_t<double> D({n, static_cast<py::ssize_t>(k)});
            py::array_t<int64_t> J({n, static_cast<py::ssize_t>(k)});
            double *d = D.mutable_data();
            int64_t *j = J.mutable_data();
            const double *q = Q.data();
            {
                py::gil_scoped_release nogil;
                grid.search(q, n, k, ub, [&](py::ssize_t i, const Near *near, int found) {
                    for (int a = 0; a < k; ++a) {
                        d[i * k + a] = a < found ? std::sqrt(near[a].d2) : std::numeric_limits<double>::infinity();
                        j[i * k + a] = a < found ? near[a].p.id : grid.size();
                    }
                });
            }
            return py::make_tuple(D, J);
        }, py::arg("Q"), py::arg("k"), py::arg("distance_upper_bound"))
        // The query and lio._p2pl_normal_equations over the points that have k neighbours. Returns the number of those
        // points, then H, g and the number of planes.
        .def("normal_equations", [](Grid &grid, const Array &Q, int k, double ub, double c, const Array &o,
                                    double planar_gate, double line_gate) {
            const py::ssize_t n = rows_of(Q, "normal_equations");
            if (k < 1) throw py::value_error("normal_equations: k must be at least 1");
            if (o.ndim() != 1 || o.shape(0) != 3) throw py::value_error("normal_equations: the centre must have 3 numbers");
            need_finite(Q, "normal_equations");
            const double *q = Q.data();
            Normal eq{c, o.data()};
            int64_t full = 0;
            {
                py::gil_scoped_release nogil;
                grid.planes(q, n, k, ub, planar_gate, line_gate, [&](py::ssize_t i, const Plane &plane) {
                    ++full;
                    eq.add(q + 3 * i, plane);
                });
            }
            return py::make_tuple(full, py::array_t<double>({6, 6}, eq.H), py::array_t<double>(6, eq.g), eq.used);
        }, py::arg("Q"), py::arg("k"), py::arg("distance_upper_bound"), py::arg("c"), py::arg("o"), py::arg("planar_gate"),
             py::arg("line_gate"));
}
