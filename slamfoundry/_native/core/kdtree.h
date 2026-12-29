// Exact nearest neighbours of points in three dimensions and what a registration takes from them, without Python: tree.cpp binds
// these for slamfoundry.frontend.registration. A registration asks for the same points again and again, moved by a little, so from
// the second call on some candidates are kept for each query, with a distance bound that proves the answer unchanged (the idea is
// that of lidar.cpp). The search itself is in ../tree.h, the rotations for eigenvectors in ../eig3.h.
// Arrays are dense and row by row: points (n, 3), matrices (n, 3, 3), indices into the points of the tree. Any unit of length; the
// bound and the distances are in that unit. A bad argument throws std::invalid_argument. A team (../threads.h) is made by one
// thread at a time and gives the same bits with any number of threads. Build with -ffp-contract=off for the bits of Python.
#pragma once
#include "../eig3.h"
#include "../threads.h"
#include "../tree.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace kdtree {

inline void check_points(const double *p, int64_t n, const char *what) {
    if (n < 0 || n >= std::numeric_limits<int32_t>::max()) throw std::invalid_argument(std::string(what) + ": too many points");
    for (int64_t i = 0; i < 3 * n; ++i)
        if (!std::isfinite(p[i])) throw std::invalid_argument(std::string(what) + ": every coordinate must be finite");
}

class Tree {
    static constexpr int LEAF = 16, EXTRA = 2;                 // points in a leaf, candidates kept beyond the k: measured, not derived
    static constexpr int64_t MOST = 1 << 20;                   // candidates kept in all: 32 MB
    struct Anchor { double q[3], reach; int n; };
    std::vector<Node> nodes;
    std::vector<Point> pts;
    std::mutex busy;                                           // the kept candidates change in a query
    std::vector<Anchor> anchors;
    std::vector<Point> kept;
    int64_t asked = -1;                                        // the last call: its number of queries and k. The bound may change,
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
    int nearest_kept(int64_t i, const double *q, int k, double ub, Near *near, Near *wide) {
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
    template <class F> void each(const threads::Team &team, const double *q, int64_t m, int k, double ub, F &&take) {
        std::lock_guard<std::mutex> lock(busy);
        k = std::max(1, std::min(k, t.n));                     // there are no more than all points
        const bool again = asked == m && k_ == k && k <= MOST && m <= MOST / (int64_t(k) + EXTRA);
        if (!again) anchors.clear();
        else if (anchors.empty()) anchors.assign(m, Anchor{{0, 0, 0}, -1, 0}), kept.resize(m * (k + EXTRA));
        asked = m, k_ = k;
        team.chunks(m, 128, [&](int64_t, int64_t from, int64_t to) {
            std::vector<Near> near(k), wide(again ? k + EXTRA : 0);
            for (int64_t i = from; i < to; ++i)
                take(i, again ? nearest_kept(i, q + 3 * i, k, ub, near.data(), wide.data()) : nearest(t, q + 3 * i, k, ub, near.data()), near.data());
        });
    }

public:
    View t{};                                                  // what tree.h searches; points by their index in P

    Tree(const double *P, int64_t n) {                         // P (n, 3) is copied
        check_points(P, n, "Tree");
        pts.resize(n);
        for (int32_t i = 0; i < n; ++i) pts[i] = {{P[3 * i], P[3 * i + 1], P[3 * i + 2]}, i};
        if (n) box(0, int32_t(n), t.lo, t.hi), make(0, int32_t(n));
        t.nodes = nodes.data(), t.pts = pts.data(), t.size = int32_t(nodes.size()), t.n = int32_t(n);
    }
    Tree(const Tree &) = delete;

    // cKDTree.query: the distances d and indices j, (m, k) by rows, of the k nearest points closer than ub to each of Q (m, 3);
    // (inf, number of points) where there are fewer than k. One thread at a time goes through the kept candidates.
    void query(const threads::Team &team, const double *Q, int64_t m, int k, double ub, double *d, int64_t *j) {
        check_points(Q, m, "query");
        if (k < 1) throw std::invalid_argument("query: k must be at least 1");
        if (std::isnan(ub)) throw std::invalid_argument("query: the bound is not a number");
        ub = std::max(ub, 0.0);
        each(team, Q, m, k, ub, [&](int64_t i, int found, const Near *near) {
            for (int a = 0; a < k; ++a) {
                d[i * k + a] = a < found ? std::sqrt(near[a].d2) : std::numeric_limits<double>::infinity();
                j[i * k + a] = a < found ? near[a].p.id : t.n;
            }
        });
    }

    // The pairs of one point-to-plane step of slamfoundry.registration: the twin of its search, gathering and Jacobian. Q: the scan
    // (m, 3) turned but not yet shifted, shift (3): added here; N (size of the tree, 3): a normal for each of its points. For each
    // of the n points with a neighbour closer than ub, in the first n rows of normal (m, 3), diff (m, 3) and jac (m, 6): the normal
    // of the neighbour, d = p - neighbour, and (n, p x n), all in NumPy's order of operations, so the same bits. The sums over the
    // rows stay with BLAS in Python. Returns n; the rows after it hold nothing of use.
    int64_t pairs(const threads::Team &team, const double *Q, int64_t m, const double *shift, const double *N, double ub,
                  double *normal, double *diff, double *jac) {
        check_points(Q, m, "pairs");
        if (std::isnan(ub)) throw std::invalid_argument("pairs: the bound is not a number");
        ub = std::max(ub, 0.0);
        std::vector<double> moved(3 * m);
        std::vector<char> hit(m);
        for (int64_t i = 0; i < 3 * m; ++i) {
            moved[i] = Q[i] + shift[i % 3];
            if (!std::isfinite(moved[i])) throw std::invalid_argument("pairs: every coordinate must be finite");
        }
        each(team, moved.data(), m, 1, ub, [&](int64_t i, int found, const Near *near) {
            if (!(hit[i] = found)) return;
            const double *p = &moved[3 * i], *u = near->p.x, *e = N + 3 * near->p.id;
            double *row = jac + 6 * i;
            for (int a = 0; a < 3; ++a) normal[3 * i + a] = row[a] = e[a], diff[3 * i + a] = p[a] - u[a];
            row[3] = p[1] * e[2] - p[2] * e[1], row[4] = p[2] * e[0] - p[0] * e[2], row[5] = p[0] * e[1] - p[1] * e[0];
        });
        int64_t n = 0;
        for (int64_t i = 0; i < m; ++i) {                      // close the gaps
            if (!hit[i]) continue;
            if (i > n) std::copy_n(normal + 3 * i, 3, normal + 3 * n), std::copy_n(diff + 3 * i, 3, diff + 3 * n), std::copy_n(jac + 6 * i, 6, jac + 6 * n);
            ++n;
        }
        return n;
    }

    // The covariance of the k nearest points of every point, itself included, S (n, 3, 3) by the index in P. The
    // sums run in the order of the neighbours, as in NumPy.
    void covariances(const threads::Team &team, int k, double *S) const {
        const int64_t n = t.n;
        if (k < 1 || k > n) throw std::invalid_argument("covariances: k must be from 1 to the number of points");
        team.chunks(n, 64, [&](int64_t, int64_t from, int64_t to) {
            std::vector<Near> near(k);
            for (int64_t i = from; i < to; ++i) {              // in the order of the leaves: the next one needs the same part of the tree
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
    }
};

// The eigenvalues (N, 3), from the smallest, and unit eigenvectors, in the columns of (N, 3, 3), of the symmetric matrices S (N, 3, 3),
// by the rotations of eig3.h. The lower triangle is read. They agree with numpy.linalg.eigh as far as the matrix fixes them, and no
// further: a vector may have the other sign, and equal eigenvalues may get other vectors of their plane. False where a number is not
// finite or a matrix does not converge (in Python the answer is None: NumPy then does it, or says why not).
inline bool eigh(const threads::Team &team, const double *S, int64_t n, double *w, double *V) {
    std::atomic<bool> failed{false};
    team.chunks(n, 256, [&](int64_t, int64_t from, int64_t to) {
        for (int64_t i = 9 * from; i < 9 * to; ++i)
            if (!std::isfinite(S[i])) failed = true;
        for (int64_t i = from; i < to; i += eig3::LANES)
            if (!eig3::solve(S + 9 * i, int(std::min<int64_t>(eig3::LANES, to - i)), w + 3 * i, V + 9 * i)) failed = true;
    });
    return !failed;
}

}  // namespace kdtree
