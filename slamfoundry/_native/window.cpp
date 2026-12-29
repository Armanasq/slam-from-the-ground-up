// The twins of slamfoundry.vio's Window._reduced and _cost, without the prior. The work and the flat layout of the arrays are in
// core/window.h; here the shapes and index ranges are checked and the arrays made.
#include "arrays.h"
#include "core/window.h"
#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using Doubles = arrays::Cast<double>;
using Index = arrays::Exact<int64_t>;       // no forcecast: a float index is refused, not cut
using window::Window, window::XS, window::PS;
using idx = window::idx;

static void need(bool ok, const char *what) {
    if (!ok) throw py::value_error(std::string("window: ") + what);
}

static Window view(const Doubles &x, const Doubles &l, const Index &kf, const Index &lm, const Doubles &z, const Index &at,
                   const Doubles &pim, const Doubles &walk, const Doubles &K, const Doubles &T, double base, double sigma,
                   double huber) {
    need(x.ndim() == 2 && x.shape(1) == XS, "x must be (n, 21)");
    need(l.ndim() == 2 && l.shape(1) == 3, "l must be (m, 3)");
    need(kf.ndim() == 1 && lm.ndim() == 1 && z.ndim() == 2 && z.shape(1) == 3 && kf.shape(0) == z.shape(0)
         && lm.shape(0) == z.shape(0), "kf (o,), lm (o,) and z (o, 3) must have the same length");
    need(at.ndim() == 1 && pim.ndim() == 2 && pim.shape(1) == PS && pim.shape(0) == at.shape(0),
         "at (f,) and pim (f, 148) must have the same length");
    need(walk.ndim() == 1 && walk.shape(0) == 6, "walk must be (6,)");
    need(K.ndim() == 2 && K.shape(0) == 3 && K.shape(1) == 3 && T.ndim() == 2 && T.shape(0) == 4 && T.shape(1) == 4,
         "K must be (3, 3) and T_BC (4, 4)");
    Window w;
    w.n = x.shape(0); w.m = l.shape(0); w.o = z.shape(0); w.f = at.shape(0);
    w.x = w.xj = x.data(); w.l = l.data(); w.z = z.data(); w.pim = pim.data(); w.walk = walk.data();
    w.kf = kf.data(); w.lm = lm.data(); w.at = at.data();
    for (idx i = 0; i < w.o; ++i)
        need(w.kf[i] >= 0 && w.kf[i] < w.n && w.lm[i] >= 0 && w.lm[i] < w.m, "an observation points outside x or l");
    for (idx i = 0; i < w.f; ++i) need(w.at[i] >= 0 && w.at[i] < w.n - 1, "an IMU factor points outside x");
    const double *k = K.data(), *t = T.data();
    w.fx = k[0]; w.fy = k[4]; w.cx = k[2]; w.cy = k[5];
    w.base = base; w.sigma = sigma; w.huber = huber;
    for (int i = 0; i < 3; ++i) {
        w.tCB[i] = -(t[i] * t[3] + t[4 + i] * t[7] + t[8 + i] * t[11]);
        for (int j = 0; j < 3; ++j) w.RCB[3 * i + j] = t[4 * j + i];
    }
    return w;
}

static py::array_t<double> zeros(std::vector<idx> shape) {
    py::array_t<double> a(shape);
    std::fill(a.mutable_data(), a.mutable_data() + a.size(), 0.0);
    return a;
}

PYBIND11_MODULE(window, mod) {
    mod.def("reduce", [](const Doubles &x, const Doubles &l, const Index &kf, const Index &lm, const Doubles &z,
                         const Index &at, const Doubles &pim, const Doubles &walk, const Doubles &K, const Doubles &T_BC,
                         double base, double sigma, double huber, double lam, const std::optional<Doubles> &x_jac) {
        need(lam >= 0, "lam must not be negative");
        Window w = view(x, l, kf, lm, z, at, pim, walk, K, T_BC, base, sigma, huber);
        if (x_jac) {
            need(x_jac->ndim() == 2 && x_jac->shape(0) == w.n && x_jac->shape(1) == XS, "x_jac must have the shape of x");
            w.xj = x_jac->data();
            w.first = true;
        }
        auto S = zeros({15 * w.n, 15 * w.n}), b = zeros({15 * w.n}), l0 = zeros({w.m, 3}), Y = zeros({w.m, 3, 6 * w.n});
        double *s = S.mutable_data(), *g = b.mutable_data(), *t = l0.mutable_data(), *y = Y.mutable_data(), c;
        {
            py::gil_scoped_release nogil;
            c = w.reduce(lam, s, g, t, y);
        }
        return py::make_tuple(S, b, c, l0, Y);
    }, py::arg("x"), py::arg("l"), py::arg("kf"), py::arg("lm"), py::arg("z"), py::arg("at"), py::arg("pim"), py::arg("walk"),
       py::arg("K"), py::arg("T_BC"), py::arg("b"), py::arg("sigma"), py::arg("huber"), py::arg("lam") = 0.0, py::arg("x_jac") = py::none());
    mod.def("cost", [](const Doubles &x, const Doubles &l, const Index &kf, const Index &lm, const Doubles &z,
                       const Index &at, const Doubles &pim, const Doubles &walk, const Doubles &K, const Doubles &T_BC,
                       double base, double sigma, double huber) {
        const Window w = view(x, l, kf, lm, z, at, pim, walk, K, T_BC, base, sigma, huber);
        py::gil_scoped_release nogil;
        return w.cost();
    }, py::arg("x"), py::arg("l"), py::arg("kf"), py::arg("lm"), py::arg("z"), py::arg("at"), py::arg("pim"), py::arg("walk"),
       py::arg("K"), py::arg("T_BC"), py::arg("b"), py::arg("sigma"), py::arg("huber"));
}
