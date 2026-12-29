// The bindings of core/direct.h, where the work is: the twins of _reference and _step of slamfoundry.direct. Here the shapes are
// checked and the arrays made.
#include "arrays.h"
#include "core/direct.h"
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Reals = arrays::Cast<double>;

static void shape(const Reals &a, std::initializer_list<py::ssize_t> want, const char *what) {
    bool ok = a.ndim() == (py::ssize_t)want.size();
    py::ssize_t k = 0;
    for (py::ssize_t s : want) { ok = ok && a.shape(k) == s; k++; }
    if (!ok) throw py::value_error(what);
}

static void image(const Reals &I) {
    if (I.ndim() != 2 || I.shape(0) < 2 || I.shape(1) < 2) throw py::value_error("image: (H, W), at least 2 x 2, is needed");
}

static void camera(const Reals &K, double *k) {
    shape(K, {3, 3}, "K: (3, 3) is needed");
    k[0] = K.at(0, 0); k[1] = K.at(0, 1); k[2] = K.at(0, 2); k[3] = K.at(1, 1); k[4] = K.at(1, 2);
}

PYBIND11_MODULE(direct, mod) {
    mod.def("reference", [](const Reals &I, const Reals &U, const Reals &X, const Reals &K) {
        image(I);
        py::ssize_t n = U.ndim() ? U.shape(0) : 0;
        shape(U, {n, 2}, "pixels: (N, 2) is needed");
        shape(X, {n, 3}, "points: (N, 3), one for each pixel, is needed");
        double k[5]; camera(K, k);
        const double *u = U.data();
        Reals ref(n), J({n, (py::ssize_t)6});
        double *r = ref.mutable_data(), *j = J.mutable_data();
        { py::gil_scoped_release nogil; direct::reference(I.data(), I.shape(0), I.shape(1), n, u, X.data(), k, r, j); }
        return py::make_tuple(ref, J); });
    mod.def("step", [](const Reals &I, const Reals &ref, const Reals &J, const Reals &X, const Reals &K, const Reals &T, double a, double b, double huber) {
        image(I);
        py::ssize_t n = ref.ndim() ? ref.shape(0) : 0;
        shape(ref, {n}, "reference values: (N,) is needed");
        shape(J, {n, 6}, "Jacobian: (N, 6), one row for each reference value, is needed");
        shape(X, {n, 3}, "points: (N, 3), one for each reference value, is needed");
        shape(T, {4, 4}, "T: (4, 4) is needed");
        double k[5], c[2]; camera(K, k);
        Reals H({8, 8}), g(8);
        double *h = H.mutable_data(), *s = g.mutable_data();
        int64_t used;
        { py::gil_scoped_release nogil;
          used = direct::step(I.data(), I.shape(0), I.shape(1), n, X.data(), k, T.data(), ref.data(), J.data(), a, b, huber, h, s, c); }
        return py::make_tuple(used, c[0], c[1], H, g); });
}
