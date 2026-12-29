// The binding of core/msckf.h, where the work is: the MSCKF's inner loops, the twins of code in slamfoundry.vio. Here the shapes
// are checked and the arrays made.
#include "arrays.h"
#include "core/msckf.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <string>
#include <utility>
namespace py = pybind11;
using Array = arrays::Cast<double>;

static void need(const Array &a, std::initializer_list<py::ssize_t> shape, const char *name) {
    bool ok = a.ndim() == static_cast<py::ssize_t>(shape.size());
    py::ssize_t k = 0;
    for (py::ssize_t s : shape) ok = ok && a.shape(k++) == s;
    if (!ok) throw py::value_error(std::string("msckf: ") + name + " has the wrong shape");
}

static msckf::Camera camera(const Array &K, double b, const Array &T_BC) {
    need(K, {3, 3}, "K");
    need(T_BC, {4, 4}, "T_BC");
    return msckf::camera(K.data(), b, T_BC.data());
}

static Array triangulate(const Array &K, double b, const Array &T_BC, const Array &R, const Array &p, const Array &z,
                         const Array &X0, int iters) {
    const msckf::Camera c = camera(K, b, T_BC);
    if (z.ndim() != 2) throw py::value_error("msckf: z has the wrong shape");
    const py::ssize_t m = z.shape(0);
    need(z, {m, 3}, "z");
    need(R, {m, 3, 3}, "R");
    need(p, {m, 3}, "p");
    need(X0, {3}, "X0");
    const double *Rd = R.data(), *pd = p.data(), *zd = z.data();
    msckf::V3 X = msckf::vec(X0.data());
    bool ok;
    {
        py::gil_scoped_release nogil;
        ok = msckf::gauss_newton(c, Rd, pd, zd, m, iters, X);
    }
    if (!ok) {                                                   // the exception np.linalg.solve raises
        PyErr_SetString(py::module_::import("numpy.linalg").attr("LinAlgError").ptr(), "Singular matrix");
        throw py::error_already_set();
    }
    Array out(3);
    std::copy(X.begin(), X.end(), out.mutable_data());
    return out;
}

// Whitened residual r (M), Hx (M, n) and Hf (M, 3) of one feature at X seen from m clones. The residual is taken at the
// estimates (R, p), the Jacobian at (Rl, pl); col[o] is the first of clone o's six columns (theta, p) in Hx.
static py::tuple rows(const Array &K, double b, const Array &T_BC, const Array &R, const Array &p, const Array &Rl,
                      const Array &pl, const Array &z, const Array &X_, double sigma,
                      const arrays::Exact<int64_t> &col, py::ssize_t n) {
    const msckf::Camera c = camera(K, b, T_BC);
    if (z.ndim() != 2) throw py::value_error("msckf: z has the wrong shape");
    const py::ssize_t m = z.shape(0);
    need(z, {m, 3}, "z");
    need(R, {m, 3, 3}, "R");
    need(p, {m, 3}, "p");
    need(Rl, {m, 3, 3}, "Rl");
    need(pl, {m, 3}, "pl");
    need(X_, {3}, "X");
    if (col.ndim() != 1 || col.shape(0) != m) throw py::value_error("msckf: col has the wrong shape");
    if (n < 0 || n > INT32_MAX) throw py::value_error("msckf: n is negative or too large");       // 8 n bytes per row have to fit
    const int64_t *cd = col.data();
    const double *zd = z.data(), *Rd = R.data(), *pd = p.data(), *Rld = Rl.data(), *pld = pl.data();
    py::ssize_t M = 0;
    for (py::ssize_t o = 0; o < m; ++o) {
        if (cd[o] < 0 || cd[o] > n - 6) throw py::value_error("msckf: a clone's columns are outside the state");
        M += std::isfinite(zd[3 * o + 2]) ? 3 : 2;
    }
    const msckf::V3 X = msckf::vec(X_.data());
    Array r(M), Hx({M, n}), Hf({M, py::ssize_t(3)});
    double *rd = r.mutable_data(), *x = Hx.mutable_data(), *f = Hf.mutable_data();
    {
        py::gil_scoped_release nogil;
        msckf::rows(c, m, Rd, pd, Rld, pld, zd, X, sigma, cd, n, M, rd, x, f);
    }
    return py::make_tuple(r, Hx, Hf);
}

// One IMU sample held for dt (Filter.propagate). Returns R, v, p, F (15, 15) and the first 15 rows of the new covariance;
// the caller writes them back, so an input is never changed. q: the 15 diagonal entries of Q.
static py::tuple propagate(const Array &R_, const Array &v_, const Array &p_, const Array &v_fe, const Array &p_fe,
                           const Array &w_, const Array &a_, const Array &gw, const Array &q, const Array &P, double dt,
                           bool to_stamp, bool fej) {
    need(R_, {3, 3}, "R");
    need(q, {15}, "q");
    const std::pair<const Array *, const char *> three[] = {{&v_, "v"}, {&p_, "p"}, {&v_fe, "v_fe"}, {&p_fe, "p_fe"},
                                                            {&w_, "w"}, {&a_, "a"}, {&gw, "g"}};
    for (const auto &t : three) need(*t.first, {3}, t.second);
    if (P.ndim() != 2 || P.shape(0) < 15 || P.shape(1) != P.shape(0))
        throw py::value_error("msckf: P has the wrong shape");
    const py::ssize_t n = P.shape(0), k15 = 15, k3 = 3;
    const msckf::M3 R0 = msckf::mat(R_.data());
    const msckf::V3 v = msckf::vec(v_.data()), p = msckf::vec(p_.data()), w = msckf::vec(w_.data()), a = msckf::vec(a_.data()), g = msckf::vec(gw.data());
    const msckf::V3 vf = msckf::vec(v_fe.data()), pf = msckf::vec(p_fe.data());
    const double *qd = q.data(), *Pd = P.data();
    Array R1_({k3, k3}), v1_(3), p1_(3), F_({k15, k15}), top_({k15, n});
    double *F = F_.mutable_data(), *top = top_.mutable_data(), *R1d = R1_.mutable_data(), *v1 = v1_.mutable_data(),
           *p1 = p1_.mutable_data();
    {
        py::gil_scoped_release nogil;
        msckf::propagate(R0, v, p, vf, pf, w, a, g, qd, Pd, n, dt, to_stamp, fej, R1d, v1, p1, F, top);
    }
    return py::make_tuple(R1_, v1_, p1_, F_, top_);
}

PYBIND11_MODULE(msckf, mod) {
    mod.def("triangulate", &triangulate, py::arg("K"), py::arg("b"), py::arg("T_BC"), py::arg("R"), py::arg("p"),
            py::arg("z"), py::arg("X0"), py::arg("iters"));
    mod.def("rows", &rows, py::arg("K"), py::arg("b"), py::arg("T_BC"), py::arg("R"), py::arg("p"), py::arg("Rl"),
            py::arg("pl"), py::arg("z"), py::arg("X"), py::arg("sigma"), py::arg("col"), py::arg("n"));
    mod.def("propagate", &propagate, py::arg("R"), py::arg("v"), py::arg("p"), py::arg("v_fe"), py::arg("p_fe"),
            py::arg("w"), py::arg("a"), py::arg("g"), py::arg("q"), py::arg("P"), py::arg("dt"), py::arg("to_stamp"),
            py::arg("fej"));
}
