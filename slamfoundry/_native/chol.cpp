// Sparse Cholesky factorisation of one pattern many times: the twin of the SuperLU calls in slamfoundry.optim.solve.
// Multifrontal (Duff and Reid 1983; Liu 1992). The constructor does the symbolic work once: elimination tree, postorder,
// supernodes, relaxed as CHOLMOD does it (Chen, Davis, Hager and Rajamanickam 2008), and where every number goes. `solve` then
// only computes. The order of the unknowns is the caller's; a postorder on top of it changes no fill.
#include "arrays.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Reals = arrays::Cast<double>;
using Index = arrays::Cast<int32_t>;
using std::vector;
typedef int64_t I;

// Four numbers at once. Every element sees the same operations in the same order for any width of the machine's registers, and
// nothing is fused, so the result does not depend on the machine.
#if defined(__GNUC__)
typedef double V __attribute__((vector_size(32), aligned(8), may_alias));
#define INLINE inline __attribute__((always_inline))
#else
struct V { double x[4]; };
static inline V operator*(V a, V b) { for (int k = 0; k < 4; ++k) a.x[k] *= b.x[k]; return a; }
static inline V &operator-=(V &a, V b) { for (int k = 0; k < 4; ++k) a.x[k] -= b.x[k]; return a; }
#define INLINE inline
#endif
// A cloned function is inline and never static: GNU ld 2.38 with -s leaves the pointer of a static one unfilled, and the
// first call crashes.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define CLONES __attribute__((target_clones("avx2", "default")))
#else
#define CLONES
#endif

// C (8 x nc, nc <= 4) -= A (8 x p) B (nc x p)^T, all column by column with leading dimension ld.
static INLINE void tile(double *c, const double *a, const double *b, I ld, I p, int nc) {
    V u[4], w[4];
    for (int j = 0; j < nc; ++j) { std::memcpy(&u[j], c + j * ld, 32); std::memcpy(&w[j], c + j * ld + 4, 32); }
    for (I k = 0; k < p; ++k) {
        V x, y;
        std::memcpy(&x, a + k * ld, 32); std::memcpy(&y, a + k * ld + 4, 32);
        for (int j = 0; j < nc; ++j) {
            double t = b[k * ld + j];
            V s = {t, t, t, t};
            u[j] -= x * s; w[j] -= y * s;
        }
    }
    for (int j = 0; j < nc; ++j) { std::memcpy(c + j * ld, &u[j], 32); std::memcpy(c + j * ld + 4, &w[j], 32); }
}

// Factor the first w columns of the lower triangle of F (m x m) and update the rest. False if a pivot is not positive. The leading
// dimension is m + 8: the rows past m are zero and stay zero, so that a tile may run over the end.
static const I PAD = 8;
CLONES inline bool front(double *F, I m, I w) {
    const I nb = 16, ld = m + PAD;
    for (I k0 = 0; k0 < w; k0 += nb) {
        const I k1 = std::min(k0 + nb, w);
        for (I k = k0; k < k1; ++k) {                          // the panel, column by column
            double *ck = F + k * ld;
            for (I p = k0; p < k; ++p) {
                const double *cp = F + p * ld, t = cp[k];
                for (I i = k; i < m; ++i) ck[i] -= cp[i] * t;
            }
            if (!(ck[k] > 0) || !std::isfinite(ck[k])) return false;
            const double d = std::sqrt(ck[k]);
            ck[k] = d;
            for (I i = k + 1; i < m; ++i) ck[i] /= d;
        }
        const double *A = F + k0 * ld;
        const I p = k1 - k0;
        for (I j = k1; j < m; j += 4) {                        // the rest, in strips of four columns
            const int nc = (int)std::min<I>(4, m - j);
            for (I i = j; i < m; i += 8) {
                if (nc == 4) tile(F + j * ld + i, A + i, A + j, ld, p, 4);
                else tile(F + j * ld + i, A + i, A + j, ld, p, nc);
            }
        }
    }
    return true;
}

struct Node {
    I first, w, m;                // first column, columns, rows of the front (the columns included)
    I rows, L;                    // where its row numbers and its part of L start
    I runs, n_runs;               // its update matrix in the parent's front, as runs (from, to, length)
    int parent;
    vector<int> children;
};

struct Run { int32_t from, to, len; };

class Cholesky {
  public:
    Cholesky(const Index &indptr, const Index &indices) {
        if (indptr.ndim() != 1 || indices.ndim() != 1 || indptr.shape(0) < 1) throw py::value_error("indptr and indices: the CSC pattern of a matrix is needed");
        n = indptr.shape(0) - 1;
        const int32_t *p = indptr.data(), *r = indices.data();
        nnz = indices.shape(0);
        if (p[0] != 0 || p[n] != nnz) throw py::value_error("indptr does not fit indices");
        for (I j = 0; j < n; ++j) if (p[j + 1] < p[j]) throw py::value_error("indptr must not fall");
        for (I k = 0; k < nnz; ++k) if (r[k] < 0 || r[k] >= n) throw py::value_error("an index outside the matrix");
        py::gil_scoped_release nogil;
        analyse(p, r);
    }

    // Factorises A, given by its values at the pattern; only the lower triangle is read. Returns the number of this factor, for again,
    // or 0 if A is not positive definite: there is no factor then, not even the one before.
    I factor_only(const Reals &data) {
        if (data.ndim() != 1 || data.shape(0) != nnz) throw py::value_error("data: one number for each index is needed");
        const double *a = data.data();
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> one(busy);
        return renew(a);
    }

    // x with A x = b, for A as in factor_only. None if A is not positive definite.
    py::object solve(const Reals &data, const Reals &b) {
        if (data.ndim() != 1 || data.shape(0) != nnz) throw py::value_error("data: one number for each index is needed");
        if (b.ndim() != 1 || b.shape(0) != n) throw py::value_error("b: one number for each row is needed");
        py::array_t<double> out(n);
        double *x = out.mutable_data();
        const double *a = data.data(), *rhs = b.data();
        bool ok;
        {
            py::gil_scoped_release nogil;
            std::lock_guard<std::mutex> one(busy);               // the working memory is shared
            ok = renew(a) != 0;
            if (ok) substitute(rhs, x);
        }
        return ok ? py::object(out) : py::object(py::none());
    }

    // x with A x = b for the A of the factor with this number, as factor_only gave it out. A factor replaced since, also by one
    // that failed, is refused and never used.
    py::array_t<double> again(const Reals &b, I count) {
        if (b.ndim() != 1 || b.shape(0) != n) throw py::value_error("b: one number for each row is needed");
        py::array_t<double> out(n);
        double *x = out.mutable_data();
        const double *rhs = b.data();
        bool held;
        {
            py::gil_scoped_release nogil;
            std::lock_guard<std::mutex> one(busy);
            held = count == valid && count > 0;
            if (held) substitute(rhs, x);
        }
        if (!held) throw py::value_error("again: that factor has been replaced");
        return out;
    }

    // What the numbers of a factorisation take, known before any of it is asked for: L, the largest front and the stack
    I bytes() const { return (I)sizeof(double) * (n_L + biggest * (biggest + PAD) + deepest + n + biggest); }

    I n = 0, nnz = 0, n_L = 0, factorisations = 0;

  private:
    vector<int32_t> place, rows;                 // caller's column -> ours; row numbers of all fronts
    vector<Node> node;
    vector<Run> runs;
    vector<I> entry, target, from;               // per front: the entries of the matrix (index into data) and where they go
    std::unique_ptr<double[]> L;
    vector<double> work, stack, y;
    std::mutex busy;
    I biggest = 0, deepest = 0, valid = 0;       // the largest front; the most numbers on the stack; the number of the factor in L, 0 for none

    // With busy held. The count and the factor it belongs to change together. Memory is taken here, at the first factorisation:
    // whoever only asks how large the factor would be pays for the pattern alone.
    I renew(const double *a) {
        valid = 0;                               // L is overwritten from here on, whether or not it succeeds
        if (!L) {
            work.resize(biggest * (biggest + PAD));
            stack.resize(deepest);
            y.resize(n + biggest);
            L.reset(new double[n_L]);            // last: with it all is there
        }
        ++factorisations;
        if (factor(a)) valid = factorisations;
        return valid;
    }

    void analyse(const int32_t *p, const int32_t *r) {
        // rows of the lower triangle: for row i the columns j < i
        vector<I> at(n + 1, 0);
        for (I j = 0; j < n; ++j) for (I k = p[j]; k < p[j + 1]; ++k) if (r[k] > j) ++at[r[k] + 1];
        for (I i = 0; i < n; ++i) at[i + 1] += at[i];
        vector<int32_t> left(at[n]);
        { vector<I> to(at.begin(), at.end() - 1);
          for (I j = 0; j < n; ++j) for (I k = p[j]; k < p[j + 1]; ++k) if (r[k] > j) left[to[r[k]]++] = (int32_t)j; }
        vector<int32_t> parent(n, -1), up(n, -1);                // elimination tree with path compression (Liu 1990)
        for (I i = 0; i < n; ++i)
            for (I k = at[i]; k < at[i + 1]; ++k)
                for (I j = left[k]; j != -1 && j < i;) {
                    I next = up[j];
                    up[j] = (int32_t)i;
                    if (next == -1) parent[j] = (int32_t)i;
                    j = next;
                }
        vector<int32_t> head(n, -1), next(n, -1), todo;          // postorder
        for (I j = n - 1; j >= 0; --j) if (parent[j] >= 0) { next[j] = head[parent[j]]; head[parent[j]] = (int32_t)j; }
        place.assign(n, 0);
        int32_t c = 0;
        for (I root = 0; root < n; ++root) {
            if (parent[root] >= 0) continue;
            todo.push_back((int32_t)root);
            while (!todo.empty()) {
                int32_t j = todo.back();
                if (head[j] >= 0) { todo.push_back(head[j]); head[j] = next[head[j]]; }
                else { place[j] = c++; todo.pop_back(); }
            }
        }
        vector<int32_t> par(n);
        for (I j = 0; j < n; ++j) par[place[j]] = parent[j] < 0 ? -1 : place[parent[j]];
        vector<vector<int32_t>> below(n);                        // rows of A under the diagonal, in the new order
        for (I j = 0; j < n; ++j) for (I k = p[j]; k < p[j + 1]; ++k) if (r[k] > j) {
            int32_t u = place[j], v = place[r[k]];
            below[std::min(u, v)].push_back(std::max(u, v));
        }
        // row structure of every column of L from its children, supernodes on the way
        vector<vector<int32_t>> s(n), kids(n);
        for (I j = 0; j < n; ++j) if (par[j] >= 0) kids[par[j]].push_back((int32_t)j);
        vector<int32_t> mark(n, -1);
        struct Super { I first, w; vector<int32_t> s; int32_t par; I zeros; };
        vector<Super> sup;
        for (I j = 0; j < n; ++j) {
            vector<int32_t> t;
            mark[j] = (int32_t)j;
            auto add = [&](const vector<int32_t> &v) { for (int32_t i : v) if (mark[i] != j) { mark[i] = (int32_t)j; t.push_back(i); } };
            add(below[j]);
            for (int32_t k : kids[j]) add(s[k]);
            std::sort(t.begin(), t.end());
            bool same = j > 0 && kids[j].size() == 1 && kids[j][0] == j - 1 && s[j - 1].size() == t.size() + 1;
            for (int32_t k : kids[j]) if (!(same && k == j - 1)) vector<int32_t>().swap(s[k]);
            if (same) { vector<int32_t>().swap(s[j - 1]); ++sup.back().w; sup.back().s = t; sup.back().par = par[j]; }
            else sup.push_back({j, 1, t, par[j], 0});
            s[j] = std::move(t);
        }
        vector<Super> big;                                       // join a supernode and its parent where that stores few zeros
        for (Super &q : sup) {
            while (!big.empty()) {
                Super &a = big.back();
                if (a.par < q.first || a.par >= q.first + q.w || a.first + a.w != q.first) break;
                const I w = a.w + q.w, m = w + (I)q.s.size();
                const I z = a.zeros + q.zeros + a.w * (q.w + (I)q.s.size() - (I)a.s.size());
                const double share = (double)z / (double)(w * m - w * (w - 1) / 2);
                if (!(w <= 4 || (w <= 16 && share < 0.8) || (w <= 48 && share < 0.1) || share < 0.05)) break;
                q.first = a.first; q.w = w; q.zeros = z;
                big.pop_back();
            }
            big.push_back(std::move(q));
        }
        vector<int32_t> of(n);
        node.resize(big.size());
        n_L = 0;
        for (size_t k = 0; k < big.size(); ++k) {
            Super &q = big[k];
            Node &e = node[k];
            e.first = q.first; e.w = q.w; e.m = q.w + (I)q.s.size(); e.rows = (I)rows.size(); e.L = n_L; e.parent = -1; e.runs = e.n_runs = 0;
            for (I j = 0; j < q.w; ++j) { rows.push_back((int32_t)(q.first + j)); of[q.first + j] = (int32_t)k; }
            rows.insert(rows.end(), q.s.begin(), q.s.end());
            n_L += e.m * e.w;
            biggest = std::max(biggest, e.m);
        }
        auto where = [&](const Node &e, int32_t i) { const int32_t *b = rows.data() + e.rows; return (I)(std::lower_bound(b, b + e.m, i) - b); };
        I depth = 0;
        for (size_t k = 0; k < node.size(); ++k) {
            Node &e = node[k];
            for (int c : e.children) depth -= (node[c].m - node[c].w) * (node[c].m - node[c].w);
            const I u = e.m - e.w;
            depth += u * u;
            deepest = std::max(deepest, depth);
            if (!u) continue;
            e.parent = of[rows[e.rows + e.w]];
            node[e.parent].children.push_back((int)k);
            e.runs = (I)runs.size();
            for (I i = 0; i < u; ++i) {
                const int32_t to = (int32_t)where(node[e.parent], rows[e.rows + e.w + i]);
                if (i && runs.back().to + runs.back().len == to) ++runs.back().len;
                else runs.push_back({(int32_t)i, to, 1});
            }
            e.n_runs = (I)runs.size() - e.runs;
        }
        // the entries of the lower triangle, sorted by front
        vector<I> count(node.size() + 1, 0);
        auto each = [&](auto f) { for (I j = 0; j < n; ++j) for (I k = p[j]; k < p[j + 1]; ++k) if (r[k] >= j) {
            const int32_t u = place[j], v = place[r[k]]; f(k, std::min(u, v), std::max(u, v)); } };
        each([&](I, int32_t j, int32_t) { ++count[of[j] + 1]; });
        for (size_t k = 0; k < node.size(); ++k) count[k + 1] += count[k];
        from = count;
        entry.resize(count.back()); target.resize(count.back());
        each([&](I k, int32_t j, int32_t i) { const Node &e = node[of[j]]; const I q = count[of[j]]++;
            entry[q] = k; target[q] = (j - e.first) * (e.m + PAD) + where(e, i); });
    }

    bool factor(const double *a) {
        double *top = stack.data();                              // update matrices of finished children lie on a stack
        for (size_t k = 0; k < node.size(); ++k) {
            const Node &e = node[k];
            const I m = e.m, w = e.w, u = m - w, ld = m + PAD;
            double *F = work.data();
            for (I j = 0; j < m; ++j) std::memset(F + j * ld + j, 0, (ld - j) * sizeof(double));
            for (I q = from[k]; q < from[k + 1]; ++q) F[target[q]] += a[entry[q]];
            for (size_t c = e.children.size(); c-- > 0;) {
                const Node &d = node[e.children[c]];
                const I s = d.m - d.w;
                top -= s * s;
                const Run *g = runs.data() + d.runs, *end = g + d.n_runs;
                for (const Run *q = g; q < end; ++q)
                    for (I j = 0; j < q->len; ++j) {
                        const double *src = top + (q->from + j) * s;
                        double *dst = F + (q->to + j) * ld;
                        for (I i = j; i < q->len; ++i) dst[q->to + i] += src[q->from + i];
                        for (const Run *t = q + 1; t < end; ++t)
                            for (I i = 0; i < t->len; ++i) dst[t->to + i] += src[t->from + i];
                    }
            }
            if (!front(F, m, w)) return false;
            for (I j = 0; j < w; ++j) std::memcpy(L.get() + e.L + j * m + j, F + j * ld + j, (m - j) * sizeof(double));
            for (I j = 0; j < u; ++j) std::memcpy(top + j * u + j, F + (w + j) * ld + w + j, (u - j) * sizeof(double));
            top += u * u;
        }
        return true;
    }

    void substitute(const double *b, double *x) {
        double *z = y.data(), *t = z + n;
        for (I j = 0; j < n; ++j) z[place[j]] = b[j];
        for (const Node &e : node) {
            const double *l = L.get() + e.L;
            const int32_t *r = rows.data() + e.rows;
            std::fill(t, t + e.m, 0.0);
            for (I j = 0; j < e.w; ++j) {
                const double *c = l + j * e.m, v = (z[e.first + j] - t[j]) / c[j];
                z[e.first + j] = v;
                for (I i = j + 1; i < e.m; ++i) t[i] += c[i] * v;
            }
            for (I i = e.w; i < e.m; ++i) z[r[i]] -= t[i];
        }
        for (size_t k = node.size(); k-- > 0;) {
            const Node &e = node[k];
            const double *l = L.get() + e.L;
            const int32_t *r = rows.data() + e.rows;
            for (I i = 0; i < e.m; ++i) t[i] = z[r[i]];
            for (I j = e.w; j-- > 0;) {
                const double *c = l + j * e.m;
                double v = t[j];
                for (I i = j + 1; i < e.m; ++i) v -= c[i] * t[i];
                t[j] = v / c[j];
            }
            for (I j = 0; j < e.w; ++j) z[e.first + j] = t[j];
        }
        for (I j = 0; j < n; ++j) x[j] = z[place[j]];
    }
};

PYBIND11_MODULE(chol, mod) {
    py::class_<Cholesky>(mod, "Cholesky")
        .def(py::init<const Index &, const Index &>(), py::arg("indptr"), py::arg("indices"))
        .def("factor", &Cholesky::factor_only, py::arg("data"))
        .def("solve", &Cholesky::solve, py::arg("data"), py::arg("b"))
        .def("again", &Cholesky::again, py::arg("b"), py::arg("count"))
        .def_readonly("factorisations", &Cholesky::factorisations)
        .def_readonly("n_L", &Cholesky::n_L)
        .def_property_readonly("bytes", &Cholesky::bytes);
}
