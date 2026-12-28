// Exact nearest neighbours in three dimensions: the twin of SciPy's k-d tree as slamfoundry.registration asks it. A registration asks
// for the same points again and again, moved by a little, so from the second call on some candidates are kept for each query, with
// a distance bound that proves the answer unchanged (the idea is that of lidar.cpp). Also the covariance of the neighbours of
// every point, the twin of registration.local_covariances, their eigenvectors, and the pairs of a point-to-plane step.
#include "tree.h"
#include "threads.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <mutex>
#include <string>
#include <vector>
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Size = py::ssize_t;
using Reals = py::array_t<double, py::array::c_style | py::array::forcecast>;

static Size points(const Reals &a, const char *what) {
    if (a.ndim() != 2 || a.shape(1) != 3) throw py::value_error(std::string(what) + ": an (N, 3) array is needed");
    if (a.shape(0) >= std::numeric_limits<int32_t>::max()) throw py::value_error(std::string(what) + ": too many points");
    for (Size i = 0; i < a.size(); ++i)
        if (!std::isfinite(a.data()[i])) throw py::value_error(std::string(what) + ": every coordinate must be finite");
    return a.shape(0);
}

class Tree {
    static constexpr int LEAF = 16, EXTRA = 2;                 // points in a leaf, candidates kept beyond the k: measured, not derived
    static constexpr Size MOST = 1 << 20;                      // candidates kept in all: 32 MB
    struct Anchor { double q[3], reach; int n; };
    std::vector<Node> nodes;
    std::vector<Point> pts;
    std::mutex busy;                                           // the kept candidates change in a query
    std::vector<Anchor> anchors;
    std::vector<Point> kept;
    Size asked = -1;                                           // the last call: its number of queries and k. The bound may change,
    int k_ = 0;                                                // since a candidate is used only within its reach

    void box(int32_t a, int32_t b, double *lo, double *hi) const {
        for (int d = 0; d < 3; ++d) lo[d] = hi[d] = pts[a].x[d];
        for (int32_t i = a + 1; i < b; ++i)
            for (int d = 0; d < 3; ++d) lo[d] = std::min(lo[d], pts[i].x[d]), hi[d] = std::max(hi[d], pts[i].x[d]);
    }

    int32_t make(int32_t a, int32_t b) {                       // halves the points along the longest side of their box
        const int32_t me = int32_t(nodes.size());
        nodes.push_back({0, 0, -1, 0, a, b});
        if (b - a <= LEAF) return me;
        double lo[3], hi[3];
        box(a, b, lo, hi);
        int d = 0;
        for (int e = 1; e < 3; ++e) if (hi[e] - lo[e] > hi[d] - lo[d]) d = e;
        if (!(hi[d] > lo[d])) return me;                       // all in one place
        const int32_t m = a + (b - a) / 2;
        std::nth_element(pts.begin() + a, pts.begin() + m, pts.begin() + b, [d](const Point &p, const Point &q) { return p.x[d] < q.x[d]; });
        double low = pts[a].x[d];
        for (int32_t i = a; i < m; ++i) low = std::max(low, pts[i].x[d]);
        nodes[me].dim = d, nodes[me].low = low, nodes[me].high = pts[m].x[d];
        make(a, m);
        const int32_t right = make(m, b);
        nodes[me].right = right;
        return me;
    }

    // The candidates of query i are the nearest points of an earlier place of it, its anchor. Every other point is at least `reach` from
    // the anchor, so at least reach - |q - anchor| from q, and does not matter if the k-th candidate is closer than that.
    int nearest_kept(Size i, const double *q, int k, double ub, Near *near, Near *wide) {
        const int K = k + EXTRA;
        Point *c = &kept[i * K];
        Anchor &a = anchors[i];
        const double moved = std::sqrt(dist2(q, a.q));
        for (bool fresh = false;; fresh = true) {
            Best best{near, k, 0, ub * ub};
            for (int j = 0; j < a.n; ++j) best.offer(c[j], q);
            if (fresh || std::sqrt(best.r2) + moved < a.reach * (1 - 1e-12)) return best.found;
            const double wider = 1.1 * ub;
            a.n = nearest(t, q, K, wider, wide);
            a.reach = a.n == K ? std::sqrt(wide[K - 1].d2) : wider;
            std::copy_n(q, 3, a.q);
            for (int j = 0; j < a.n; ++j) c[j] = wide[j].p;
        }
    }

    // The search of every query, with the candidates kept from the last call of the same size: take(i, how many found, them) for each
    // query, by several threads at once
    template <class F> void each(const threads::Team &team, const double *q, Size m, int k, double ub, F &&take) {
        std::lock_guard<std::mutex> lock(busy);
        k = std::max(1, std::min(k, t.n));                     // there are no more than all points
        const bool again = asked == m && k_ == k && k <= MOST && m <= MOST / (Size(k) + EXTRA);
        if (!again) anchors.clear();
        else if (anchors.empty()) anchors.assign(m, Anchor{{0, 0, 0}, -1, 0}), kept.resize(m * (k + EXTRA));
        asked = m, k_ = k;
        team.chunks(m, 128, [&](int64_t, Size from, Size to) {
            std::vector<Near> near(k), wide(again ? k + EXTRA : 0);
            for (Size i = from; i < to; ++i)
                take(i, again ? nearest_kept(i, q + 3 * i, k, ub, near.data(), wide.data()) : nearest(t, q + 3 * i, k, ub, near.data()), near.data());
        });
    }

public:
    View t{};

    explicit Tree(const Reals &P) : pts(points(P, "Tree")) {
        const double *p = P.data();
        const int32_t n = int32_t(pts.size());
        py::gil_scoped_release nogil;
        for (int32_t i = 0; i < n; ++i) pts[i] = {{p[3 * i], p[3 * i + 1], p[3 * i + 2]}, i};
        if (n) box(0, n, t.lo, t.hi), make(0, n);
        t.nodes = nodes.data(), t.pts = pts.data(), t.size = int32_t(nodes.size()), t.n = n;
    }
    Tree(const Tree &) = delete;

    // cKDTree.query: distances and indices, (inf, number of points) where there are fewer than k. One column less for k = 1.
    py::tuple query(const Reals &Q, int k, double ub) {
        const Size m = points(Q, "query");
        if (k < 1) throw py::value_error("query: k must be at least 1");
        if (std::isnan(ub)) throw py::value_error("query: the bound is not a number");
        ub = std::max(ub, 0.0);
        std::vector<Size> shape{m};
        if (k > 1) shape.push_back(k);
        Reals D(shape);
        py::array_t<int64_t> J(shape);
        double *d = D.mutable_data();
        int64_t *j = J.mutable_data();
        const double *q = Q.data();
        const threads::Team team;
        {
            py::gil_scoped_release nogil;
            each(team, q, m, k, ub, [&](Size i, int found, const Near *near) {
                for (int a = 0; a < k; ++a) {
                    d[i * k + a] = a < found ? std::sqrt(near[a].d2) : std::numeric_limits<double>::infinity();
                    j[i * k + a] = a < found ? near[a].p.id : t.n;
                }
            });
        }
        return py::make_tuple(D, J);
    }

    // The pairs of one point-to-plane step of slamfoundry.registration: the twin of its search, gathering and Jacobian. Q: the scan
    // turned but not yet shifted, shift: added here; N: one normal for each point of the tree. For each of the n points with a neighbour
    // closer than ub, in the first n rows: the normal of the neighbour, d = p - neighbour, and (n, p x n), all in NumPy's order of
    // operations, so the same bits. The sums over the rows stay with BLAS in Python.
    py::tuple pairs(const Reals &Q, const Reals &shift, const Reals &N, double ub) {
        const Size m = points(Q, "pairs");
        if (shift.ndim() != 1 || shift.shape(0) != 3) throw py::value_error("pairs: a shift of 3 numbers is needed");
        if (N.ndim() != 2 || N.shape(0) != t.n || N.shape(1) != 3) throw py::value_error("pairs: one normal for each point of the tree");
        if (std::isnan(ub)) throw py::value_error("pairs: the bound is not a number");
        ub = std::max(ub, 0.0);
        Reals normal({m, Size(3)}), diff({m, Size(3)}), jac({m, Size(6)});
        double *nv = normal.mutable_data(), *dv = diff.mutable_data(), *jv = jac.mutable_data();
        const double *q = Q.data(), *s = shift.data(), *nt = N.data();
        std::vector<double> moved(3 * m);
        std::vector<char> hit(m);
        const threads::Team team;
        Size n = 0;
        {
            py::gil_scoped_release nogil;
            for (Size i = 0; i < 3 * m; ++i) {
                moved[i] = q[i] + s[i % 3];
                if (!std::isfinite(moved[i])) throw std::invalid_argument("pairs: every coordinate must be finite");
            }
            each(team, moved.data(), m, 1, ub, [&](Size i, int found, const Near *near) {
                if (!(hit[i] = found)) return;
                const double *p = &moved[3 * i], *u = near->p.x, *e = nt + 3 * near->p.id;
                double *row = jv + 6 * i;
                for (int a = 0; a < 3; ++a) nv[3 * i + a] = row[a] = e[a], dv[3 * i + a] = p[a] - u[a];
                row[3] = p[1] * e[2] - p[2] * e[1], row[4] = p[2] * e[0] - p[0] * e[2], row[5] = p[0] * e[1] - p[1] * e[0];
            });
            for (Size i = 0; i < m; ++i) {                     // close the gaps
                if (!hit[i]) continue;
                if (i > n) std::copy_n(nv + 3 * i, 3, nv + 3 * n), std::copy_n(dv + 3 * i, 3, dv + 3 * n), std::copy_n(jv + 6 * i, 6, jv + 6 * n);
                ++n;
            }
        }
        return py::make_tuple(normal, diff, jac, n);
    }

    // The covariance of the k nearest points of every point, itself included. The sums run in the order of the neighbours, as in NumPy.
    Reals covariances(int k) const {
        const Size n = t.n;
        if (k < 1 || k > n) throw py::value_error("covariances: k must be from 1 to the number of points");
        Reals out({n, Size(3), Size(3)});
        double *S = out.mutable_data();
        const threads::Team team;
        py::gil_scoped_release nogil;
        team.chunks(n, 64, [&](int64_t, Size from, Size to) {
            std::vector<Near> near(k);
            for (Size i = from; i < to; ++i) {                 // in the order of the leaves: the next one needs the same part of the tree
                const Point &p = pts[i];
                nearest(t, p.x, k, std::numeric_limits<double>::infinity(), near.data());
                double m[3] = {}, s[6] = {}, *c = S + 9 * p.id;
                for (const Near &o : near) for (int a = 0; a < 3; ++a) m[a] += o.p.x[a];
                for (double &a : m) a /= k;
                for (const Near &o : near) {
                    const double x = o.p.x[0] - m[0], y = o.p.x[1] - m[1], z = o.p.x[2] - m[2];
                    s[0] += x * x, s[1] += x * y, s[2] += x * z, s[3] += y * y, s[4] += y * z, s[5] += z * z;
                }
                for (double &a : s) a /= k;
                c[0] = s[0], c[1] = c[3] = s[1], c[2] = c[6] = s[2], c[4] = s[3], c[5] = c[7] = s[4], c[8] = s[5];
            }
        });
        return out;
    }
};

// numpy.linalg.eigh for the matrices S (N, 3, 3), by several threads: NumPy keeps the interpreter lock while it works, so Python
// threads do not help. The same function of the same LAPACK is called, the one that NumPy has loaded with its module `linalg` (the path
// of that file), so the bits are NumPy's. None with one thread, where it is not found, and where LAPACK fails: NumPy then does it.
static py::object eigh(const Reals &S, const std::string &linalg) {
    if (S.ndim() != 3 || S.shape(1) != 3 || S.shape(2) != 3) throw py::value_error("eigh: an (N, 3, 3) array is needed");
    const threads::Team team;
    using Dsyevd = void(const char *, const char *, const int64_t *, double *, const int64_t *, double *, double *, const int64_t *, int64_t *,
                        const int64_t *, int64_t *, size_t, size_t);
    Dsyevd *dsyevd = nullptr;
#ifndef _WIN32
    if (void *lib = team.size() > 1 ? dlopen(linalg.c_str(), RTLD_LAZY | RTLD_NOLOAD) : nullptr) {
        for (const char *name : {"dsyevd_64_", "scipy_dsyevd_64_"})                // with integers of 64 bits, as in the wheels of NumPy
            if (!dsyevd) dsyevd = reinterpret_cast<Dsyevd *>(dlsym(lib, name));
        dlclose(lib);                                          // NumPy still holds it
    }
#endif
    if (!dsyevd) return py::none();
    const Size n = S.shape(0);
    const int64_t three = 3, ask = -1;
    double lwork = 0;
    int64_t liwork = 0, info = 0;
    dsyevd("V", "L", &three, nullptr, &three, nullptr, &lwork, &ask, &liwork, &ask, &info, 1, 1);
    if (info || !(lwork >= 1 && lwork < 1e6) || liwork < 1 || liwork > 1000000) return py::none();
    const int64_t nw = int64_t(lwork), ni = liwork;
    Reals values({n, Size(3)}), vectors({n, Size(3), Size(3)});
    double *w = values.mutable_data(), *v = vectors.mutable_data();
    const double *s = S.data();
    std::atomic<bool> failed{false};
    {
        py::gil_scoped_release nogil;
        team.chunks(n, 64, [&](int64_t, Size from, Size to) {
            std::vector<double> work(nw);
            std::vector<int64_t> iwork(ni);
            for (Size i = from; i < to; ++i) {
                double a[9];                                   // column by column
                int64_t bad = 0;
                for (int k = 0; k < 9; ++k) a[k] = s[9 * i + 3 * (k % 3) + k / 3];
                dsyevd("V", "L", &three, a, &three, w + 3 * i, work.data(), &nw, iwork.data(), &ni, &bad, 1, 1);
                if (bad) failed = true;
                for (int k = 0; k < 9; ++k) v[9 * i + 3 * (k % 3) + k / 3] = a[k];
            }
        });
    }
    if (failed) return py::none();
    return py::make_tuple(values, vectors);
}

PYBIND11_MODULE(tree, mod) {
    mod.def("eigh", &eigh, py::arg("S"), py::arg("linalg"));
    py::class_<Tree>(mod, "Tree")
        .def(py::init<const Reals &>(), py::arg("P"))
        .def("query", &Tree::query, py::arg("Q"), py::arg("k"), py::arg("distance_upper_bound"))
        .def("pairs", &Tree::pairs, py::arg("Q"), py::arg("shift"), py::arg("N"), py::arg("distance_upper_bound"))
        .def("covariances", &Tree::covariances, py::arg("k"))
        .def("view", [](const Tree &tree) { return py::capsule(&tree.t, VIEW); });       // for registration_cuda.cu, which holds the tree meanwhile
}
