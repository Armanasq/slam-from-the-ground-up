// The inner loops of bundle adjustment: the residuals and Jacobians of slamfoundry.ba.bal_blocks and pinhole_blocks, the
// normal equations of normal_blocks, both in one loop for a BAL problem, and the elimination of the points with its
// back-substitution, which reduced_camera_matrix, schur_blocks and schur_solve do with sparse matrices. The reduced camera
// matrix is built either dense (schur) or as the blocks of a pattern (schur_blocks), by the same loop. The work and the
// notation are in core/ba.h; here the shapes and indices are checked and the arrays made.
#include "ba.h"
#include "threads.h"
#include <algorithm>
#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>
#include <pybind11/stl.h>

static py::array_t<double> zeros(std::vector<Size> shape) {
    py::array_t<double> a(std::move(shape));
    std::fill_n(a.mutable_data(), a.size(), 0.0);
    return a;
}

// The twin of slamfoundry.ba.bal_blocks: r (m, 2), Jc (m, 2, 9), Jp (m, 2, 3), or r alone without jac.
static py::object bal_blocks(const Doubles &T, const Doubles &X, const Doubles &c, const Doubles &z, bool jac) {
    const Size m = X.ndim() == 2 ? X.shape(0) : 0;
    need(T, {m, 4, 4}, "T"); need(X, {m, 3}, "X"); need(c, {m, 3}, "c"); need(z, {m, 2}, "z");
    const Size n = jac ? m : 0;
    py::array_t<double> r({m, Size(2)}), Jc({n, Size(2), Size(9)}), Jp({n, Size(2), Size(3)});
    const double *T_ = T.data(), *X_ = X.data(), *c_ = c.data(), *z_ = z.data();
    double *r_ = r.mutable_data(), *Jc_ = Jc.mutable_data(), *Jp_ = Jp.mutable_data();
    {
        py::gil_scoped_release nogil;
        ba::bal_blocks(m, T_, X_, c_, z_, r_, jac ? Jc_ : nullptr, Jp_);
    }
    if (!jac) return r;
    return py::make_tuple(r, Jc, Jp);
}

// The twin of slamfoundry.ba.pinhole_blocks, with d = 2, or 3 with the baseline b.
static py::object pinhole_blocks(const Doubles &T, const Doubles &X, const Doubles &K, const Doubles &z,
                                 std::optional<double> b, bool jac) {
    const Size m = X.ndim() == 2 ? X.shape(0) : 0, d = b ? 3 : 2, w = z.ndim() == 2 ? z.shape(1) : 0;
    need(T, {m, 4, 4}, "T"); need(X, {m, 3}, "X"); need(K, {3, 3}, "K"); need(z, {m, w}, "z");
    if (w < d) throw py::value_error("slamfoundry._native.ba: wrong shape of z");
    const Size n = jac ? m : 0;
    py::array_t<double> r({m, d}), Jc({n, d, Size(6)}), Jp({n, d, Size(3)});
    const double *T_ = T.data(), *X_ = X.data(), *z_ = z.data();
    double *r_ = r.mutable_data(), *Jc_ = Jc.mutable_data(), *Jp_ = Jp.mutable_data();
    {
        py::gil_scoped_release nogil;
        ba::pinhole_blocks(m, d, w, T_, X_, K.data(), z_, b, r_, jac ? Jc_ : nullptr, Jp_);
    }
    if (!jac) return r;
    return py::make_tuple(r, Jc, Jp);
}

// U, V, W, gc, gp from residuals, Jacobians and the square roots of the weights.
static py::tuple normal_blocks(const Doubles &r, const Doubles &Jc, const Doubles &Jp, const Doubles &sw,
                               const Ints &ci, const Ints &pj, Size C, Size P) {
    if (Jc.ndim() != 3 || C < 0 || P < 0) throw py::value_error("slamfoundry._native.ba: wrong shape of Jc, C or P");
    const Size m = Jc.shape(0), d = Jc.shape(1), cdim = Jc.shape(2);
    need(r, {m, d}, "r"); need(Jp, {m, d, 3}, "Jp"); need(sw, {m}, "sw"); need(ci, {m}, "ci"); need(pj, {m}, "pj");
    need_range(ci, C, "ci"); need_range(pj, P, "pj");
    auto U = zeros({C, cdim, cdim}), V = zeros({P, 3, 3}), W = zeros({m, cdim, 3});
    auto gc = zeros({C, cdim}), gp = zeros({P, 3});
    const double *r_ = r.data(), *A = Jc.data(), *B = Jp.data(), *s = sw.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *u0 = U.mutable_data(), *v0 = V.mutable_data(), *w0 = W.mutable_data(), *gc0 = gc.mutable_data(),
           *gp0 = gp.mutable_data();
    {
        py::gil_scoped_release nogil;
        ba::normal_blocks(m, d, cdim, r_, A, B, s, cam, pt, u0, v0, w0, gc0, gp0);
    }
    return py::make_tuple(U, V, W, gc, gp);
}

static void check_state(const Doubles &T, const Doubles &X, const Doubles &c, const Doubles &z, const Doubles &w,
                        const Ints &ci, const Ints &pj) {
    if (T.ndim() != 3 || X.ndim() != 2 || z.ndim() != 2) throw py::value_error("slamfoundry._native.ba: wrong shape of T, X or z");
    const Size C = T.shape(0), P = X.shape(0), m = z.shape(0);
    need(T, {C, 4, 4}, "T"); need(X, {P, 3}, "X"); need(c, {C, 3}, "c"); need(z, {m, 2}, "z"); need(w, {m}, "w or s");
    need(ci, {m}, "ci"); need(pj, {m}, "pj"); need_range(ci, C, "ci"); need_range(pj, P, "pj");
}

// The residuals (m, 2) of a BAL problem, divided by s: BA.residual without an array of poses per observation.
static py::array_t<double> bal_residual(const Doubles &T, const Doubles &X, const Doubles &c, const Doubles &z,
                                        const Doubles &s, const Ints &ci, const Ints &pj) {
    check_state(T, X, c, z, s, ci, pj);
    const Size m = z.shape(0);
    py::array_t<double> r({m, Size(2)});
    const double *T_ = T.data(), *X_ = X.data(), *c_ = c.data(), *z_ = z.data(), *s_ = s.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *r_ = r.mutable_data();
    const threads::Team team;
    py::gil_scoped_release nogil;
    ba::bal_residual(team, m, T_, X_, c_, z_, s_, cam, pt, r_);
    return r;
}

// bal_blocks and normal_blocks in one loop: U, V, W, gc, gp of a BAL problem at the state (T, X, c), each observation
// scaled by w (m,).
static py::tuple bal_normal(const Doubles &T, const Doubles &X, const Doubles &c, const Doubles &z, const Doubles &w,
                            const Ints &ci, const Ints &pj) {
    check_state(T, X, c, z, w, ci, pj);
    const Size C = T.shape(0), P = X.shape(0), m = z.shape(0), n = 9;
    auto U = zeros({C, n, n}), V = zeros({P, 3, 3}), W = zeros({m, n, 3}), gc = zeros({C, n}), gp = zeros({P, 3});
    const double *T_ = T.data(), *X_ = X.data(), *c_ = c.data(), *z_ = z.data(), *s = w.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *u0 = U.mutable_data(), *v0 = V.mutable_data(), *w0 = W.mutable_data(), *gc0 = gc.mutable_data(),
           *gp0 = gp.mutable_data();
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        ba::bal_normal(team, C, P, m, T_, X_, c_, z_, s, cam, pt, u0, v0, w0, gc0, gp0);
    }
    return py::make_tuple(U, V, W, gc, gp);
}

// The shapes and indices of a pinhole problem; returns the rows of one residual.
static Size check_pinhole(const Doubles &T, const Doubles &X, const Doubles &K, const Doubles &z, std::optional<double> b, const Doubles &s,
                          const Ints &ci, const Ints &pj) {
    if (T.ndim() != 3 || X.ndim() != 2 || z.ndim() != 2) throw py::value_error("slamfoundry._native.ba: wrong shape of T, X or z");
    const Size C = T.shape(0), P = X.shape(0), m = z.shape(0), d = b ? 3 : 2;
    need(T, {C, 4, 4}, "T"); need(X, {P, 3}, "X"); need(K, {3, 3}, "K"); need(s, {m}, "s");
    if (z.shape(1) < d) throw py::value_error("slamfoundry._native.ba: wrong shape of z");
    need(ci, {m}, "ci"); need(pj, {m}, "pj"); need_range(ci, C, "ci"); need_range(pj, P, "pj");
    return d;
}

// The residuals (m, d) of a pinhole or stereo problem, divided by s: BA.residual without an array of poses per observation.
static py::array_t<double> pinhole_residual(const Doubles &T, const Doubles &X, const Doubles &K, const Doubles &z, std::optional<double> b,
                                            const Doubles &s, const Ints &ci, const Ints &pj) {
    const Size d = check_pinhole(T, X, K, z, b, s, ci, pj), m = z.shape(0), w = z.shape(1);
    py::array_t<double> r({m, d});
    const double *T_ = T.data(), *X_ = X.data(), *K_ = K.data(), *z_ = z.data(), *s_ = s.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *r_ = r.mutable_data();
    const threads::Team team;
    py::gil_scoped_release nogil;
    ba::pinhole_residual(team, m, w, T_, X_, K_, z_, b, s_, cam, pt, r_);
    return r;
}

// pinhole_blocks and normal_blocks in one loop: U, V, W, gc, gp of a pinhole or stereo problem with pixel sigma s (m,), each observation
// scaled by sw (m,), the square root of its weight.
static py::tuple pinhole_normal(const Doubles &T, const Doubles &X, const Doubles &K, const Doubles &z, std::optional<double> b,
                                const Doubles &s, const Doubles &sw, const Ints &ci, const Ints &pj) {
    check_pinhole(T, X, K, z, b, s, ci, pj);
    const Size C = T.shape(0), P = X.shape(0), m = z.shape(0), w = z.shape(1), n = 6;
    need(sw, {m}, "sw");
    auto U = zeros({C, n, n}), V = zeros({P, 3, 3}), W = zeros({m, n, 3}), gc = zeros({C, n}), gp = zeros({P, 3});
    const double *T_ = T.data(), *X_ = X.data(), *K_ = K.data(), *z_ = z.data(), *s_ = s.data(), *sw_ = sw.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *u0 = U.mutable_data(), *v0 = V.mutable_data(), *w0 = W.mutable_data(), *gc0 = gc.mutable_data(),
           *gp0 = gp.mutable_data();
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        ba::pinhole_normal(team, C, P, m, w, T_, X_, K_, z_, b, s_, sw_, cam, pt, u0, v0, w0, gc0, gp0);
    }
    return py::make_tuple(U, V, W, gc, gp);
}

// np.linalg.inv for the blocks V (P, 3, 3) of the points, which are symmetric and positive definite.
static py::array_t<double> inverse_blocks(const Doubles &V) {
    const Size P = V.ndim() == 3 ? V.shape(0) : 0;
    need(V, {P, 3, 3}, "V");
    py::array_t<double> R({P, Size(3), Size(3)});
    const double *v = V.data();
    double *r = R.mutable_data();
    bool ok;
    {
        py::gil_scoped_release nogil;
        ok = ba::inverses(P, v, r);
    }
    if (!ok) {
        PyErr_SetString(py::module_::import("numpy.linalg").attr("LinAlgError").ptr(),
                        "a point's block is not positive definite");
        throw py::error_already_set();
    }
    return R;
}

static Size check_schur(const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj, const Doubles &gp, Size C) {
    if (W.ndim() != 3 || Vi.ndim() != 3) throw py::value_error("slamfoundry._native.ba: wrong shape of W or Vi");
    const Size m = W.shape(0), P = Vi.shape(0);
    need(W, {m, W.shape(1), 3}, "W"); need(Vi, {P, 3, 3}, "Vi"); need(ci, {m}, "ci"); need(pj, {m}, "pj");
    need(gp, {P, 3}, "gp"); need_range(ci, C, "ci"); need_range(pj, P, "pj");
    return W.shape(1);
}

// S, dense, and the right-hand side.
static py::tuple schur(const Doubles &U, const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj,
                       const Doubles &gc, const Doubles &gp) {
    if (U.ndim() != 3) throw py::value_error("slamfoundry._native.ba: wrong shape of U");
    const Size C = U.shape(0), cdim = check_schur(Vi, W, ci, pj, gp, C), m = W.shape(0), P = Vi.shape(0), N = C * cdim;
    need(U, {C, cdim, cdim}, "U"); need(gc, {C, cdim}, "gc");
    auto S = zeros({N, N}), rhs = zeros({N});
    const double *u0 = U.data(), *vi0 = Vi.data(), *w0 = W.data(), *gc0 = gc.data(), *gp0 = gp.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *s0 = S.mutable_data(), *b0 = rhs.mutable_data();
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        ba::schur(team, C, cdim, m, P, u0, vi0, w0, gc0, gp0, cam, pt, s0, b0);
    }
    return py::make_tuple(S, rhs);
}

// schur with S kept as the blocks of its upper triangle. Returns the blocks (K, c, c) and the right-hand side.
static py::tuple schur_blocks(const Doubles &U, const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj,
                              const Doubles &gc, const Doubles &gp, const Ints &ptr, const Ints &cols) {
    if (U.ndim() != 3) throw py::value_error("slamfoundry._native.ba: wrong shape of U");
    const Size C = U.shape(0), cdim = check_schur(Vi, W, ci, pj, gp, C), m = W.shape(0), P = Vi.shape(0);
    need(U, {C, cdim, cdim}, "U"); need(gc, {C, cdim}, "gc"); need(ptr, {C + 1}, "ptr");
    const Size K = cols.ndim() == 1 ? cols.shape(0) : -1;
    const int64_t *p0 = ptr.data(), *j0 = cols.data();
    if (K < 0 || p0[0] != 0 || p0[C] != K || !std::is_sorted(p0, p0 + C + 1))
        throw py::value_error("slamfoundry._native.ba: ptr does not fit cols");
    auto S = zeros({K, cdim, cdim});
    auto rhs = zeros({C * cdim});
    const double *u0 = U.data(), *vi0 = Vi.data(), *w0 = W.data(), *gc0 = gc.data(), *gp0 = gp.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *s0 = S.mutable_data(), *b0 = rhs.mutable_data();
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        ba::schur_blocks(team, C, cdim, m, P, u0, vi0, w0, gc0, gp0, cam, pt, p0, j0, s0, b0);
    }
    return py::make_tuple(S, rhs);
}

// The step of each point given the step dc of the cameras, stacked (3 P,).
static py::array_t<double> back_substitute(const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj,
                                           const Doubles &gp, const Doubles &dc) {
    if (dc.ndim() != 1 || W.ndim() != 3 || W.shape(1) == 0 || dc.shape(0) % W.shape(1))
        throw py::value_error("slamfoundry._native.ba: wrong shape of dc or W");
    const Size cdim = check_schur(Vi, W, ci, pj, gp, dc.shape(0) / W.shape(1)), m = W.shape(0), P = Vi.shape(0);
    auto dp = zeros({3 * P});
    const double *vi0 = Vi.data(), *w0 = W.data(), *gp0 = gp.data(), *dc0 = dc.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *out = dp.mutable_data();
    {
        py::gil_scoped_release nogil;
        ba::back_substitute(cdim, m, P, vi0, w0, gp0, dc0, cam, pt, out);
    }
    return dp;
}

// The twin of slamfoundry.ba._Iterative.factor: S unformed, and solve for conjugate gradients on it. Made once for the observations; factor
// fills it for each new U, V^-1 and W, and rhs and solve take the number that factor gave, so that a factor replaced since, also by one that
// failed, is refused and never used. It keeps its own F and U, no view of the caller's. One call at a time.
class Unformed {
  public:
    Unformed(const Ints &ci, const Ints &pj, Size C, Size P, Size c) {
        const Size most = INT32_MAX, m = ci.ndim() == 1 ? ci.shape(0) : -1;       // C c c stays far inside 64 bits
        if (C < 0 || C > most || P < 0 || P > most || c < 1 || c > 16) throw py::value_error("slamfoundry._native.ba: wrong C, P or c");
        need(ci, {m}, "ci"); need(pj, {m}, "pj"); need_range(ci, C, "ci"); need_range(pj, P, "pj");
        cameras = C, points = P, cdim = c, count = m;
        cam.assign(ci.data(), ci.data() + m), pt.assign(pj.data(), pj.data() + m);
    }

    // The number of this factor, for rhs and solve, or 0 where a block of the points or of the preconditioner is not positive definite:
    // there is no factor then, not even the one before.
    Size factor(const Doubles &U, const Doubles &Vi, const Doubles &W, const arrays::Exact<bool> &free) {
        need(U, {cameras, cdim, cdim}, "U"); need(Vi, {points, 3, 3}, "Vi"); need(W, {count, cdim, 3}, "W");
        need(free, {cameras * cdim}, "free");
        const double *u0 = U.data(), *vi = Vi.data(), *w = W.data();
        const bool *f = free.data();
        const threads::Team team;
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> one(busy);
        valid = 0;                                                  // overwritten from here on, whether or not it succeeds
        if (!s) {                                                   // memory is taken and the observations are grouped here, once: U and
            u.resize(cameras * cdim * cdim);                        // Vi have shown that C and P are sizes of real arrays
            held.reset(new bool[cameras * cdim]);
            s.emplace(cameras, cdim, count, points, cam.data(), pt.data());
        }
        std::copy_n(u0, u.size(), u.data());
        std::copy_n(f, cameras * cdim, held.get());
        if (!s->factor(team, u.data(), vi, w, held.get())) return 0;
        return valid = ++made;
    }

    py::array_t<double> rhs(const Doubles &gc, const Doubles &gp, Size number) {
        need(gc, {cameras, cdim}, "gc"); need(gp, {points, 3}, "gp");
        auto b = zeros({cameras * cdim});
        const double *gc0 = gc.data(), *gp0 = gp.data();
        double *b0 = b.mutable_data();
        const threads::Team team;
        const bool there = with(number, [&] { s->rhs(team, gc0, gp0, b0); });
        if (!there) throw py::value_error("slamfoundry._native.ba: that factor has been replaced");
        return b;
    }

    // (x, products, first and last squared residual, whether S was seen not to be positive definite)
    py::tuple solve(const Doubles &b, double eta, Size most, Size number) {
        need(b, {cameras * cdim}, "b");
        if (!(eta > 0) || most < 0) throw py::value_error("slamfoundry._native.ba: eta has to be above 0 and most not below");
        auto x = zeros({cameras * cdim});
        const double *b0 = b.data();
        double *x0 = x.mutable_data();
        const threads::Team team;
        ba::Unformed::End e{};
        const bool there = with(number, [&] { e = s->solve(team, b0, eta, most, x0); });
        if (!there) throw py::value_error("slamfoundry._native.ba: that factor has been replaced");
        return py::make_tuple(x, e.products, e.first, e.last, e.indefinite);
    }

  private:
    // Runs f without the interpreter lock and with busy held, if the factor with this number is the one that is there.
    template <class F> bool with(Size number, F f) {
        py::gil_scoped_release nogil;
        std::lock_guard<std::mutex> one(busy);
        if (number != valid || number == 0) return false;
        f();
        return true;
    }

    std::vector<int64_t> cam, pt;
    std::vector<double> u;
    std::unique_ptr<bool[]> held;
    std::optional<ba::Unformed> s;
    std::mutex busy;
    Size cameras = 0, points = 0, cdim = 1, count = 0, made = 0, valid = 0;
};

PYBIND11_MODULE(ba, mod) {
    py::class_<Unformed>(mod, "Unformed")
        .def(py::init<const Ints &, const Ints &, Size, Size, Size>(), py::arg("ci"), py::arg("pj"), py::arg("C"), py::arg("P"), py::arg("c"))
        .def("factor", &Unformed::factor, py::arg("U"), py::arg("Vi"), py::arg("W"), py::arg("free"))
        .def("rhs", &Unformed::rhs, py::arg("gc"), py::arg("gp"), py::arg("number"))
        .def("solve", &Unformed::solve, py::arg("b"), py::arg("eta"), py::arg("most"), py::arg("number"));
    mod.def("bal_blocks", &bal_blocks, py::arg("T"), py::arg("X"), py::arg("c"), py::arg("z"), py::arg("jac"));
    mod.def("pinhole_blocks", &pinhole_blocks, py::arg("T"), py::arg("X"), py::arg("K"), py::arg("z"), py::arg("b"),
            py::arg("jac"));
    mod.def("normal_blocks", &normal_blocks, py::arg("r"), py::arg("Jc"), py::arg("Jp"), py::arg("sw"), py::arg("ci"),
            py::arg("pj"), py::arg("C"), py::arg("P"));
    mod.def("bal_residual", &bal_residual, py::arg("T"), py::arg("X"), py::arg("c"), py::arg("z"), py::arg("s"),
            py::arg("ci"), py::arg("pj"));
    mod.def("bal_normal", &bal_normal, py::arg("T"), py::arg("X"), py::arg("c"), py::arg("z"), py::arg("w"),
            py::arg("ci"), py::arg("pj"));
    mod.def("pinhole_residual", &pinhole_residual, py::arg("T"), py::arg("X"), py::arg("K"), py::arg("z"), py::arg("b"),
            py::arg("s"), py::arg("ci"), py::arg("pj"));
    mod.def("pinhole_normal", &pinhole_normal, py::arg("T"), py::arg("X"), py::arg("K"), py::arg("z"), py::arg("b"),
            py::arg("s"), py::arg("sw"), py::arg("ci"), py::arg("pj"));
    mod.def("inverse", &inverse_blocks, py::arg("V"));
    mod.def("schur", &schur, py::arg("U"), py::arg("Vi"), py::arg("W"), py::arg("ci"), py::arg("pj"), py::arg("gc"),
            py::arg("gp"));
    mod.def("schur_blocks", &schur_blocks, py::arg("U"), py::arg("Vi"), py::arg("W"), py::arg("ci"), py::arg("pj"),
            py::arg("gc"), py::arg("gp"), py::arg("ptr"), py::arg("cols"));
    mod.def("back_substitute", &back_substitute, py::arg("Vi"), py::arg("W"), py::arg("ci"), py::arg("pj"),
            py::arg("gp"), py::arg("dc"));
}
