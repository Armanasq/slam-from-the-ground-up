// The bindings of core/sums.h, where the work is: the twin of the NumPy code in slamfoundry.registration for NDT and GICP.
// The inner loop exists twice, there and in registration.rs. setup.py takes the Rust one where rustc is found, because there it is
// the faster of the two (docs/native-kernels.md), and the C++ one elsewhere. Here the shapes are checked and the arrays made.
#include "arrays.h"
#include "core/sums.h"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Reals = arrays::Cast<double>;
using Index = arrays::Exact<int64_t>;

static void shape(const Reals &a, std::initializer_list<py::ssize_t> tail, const char *what) {
    bool ok = a.ndim() == (py::ssize_t)tail.size() + 1;
    py::ssize_t k = 1;
    for (py::ssize_t s : tail) ok = ok && a.shape(k++) == s;
    if (!ok) throw py::value_error(what);
}

static py::object sums(bool ndt, const Reals &P, const Reals &Mu, const Reals &A, const Reals &C, const Reals &R, const Index &I, const Index &J) {
    shape(P, {3}, "P: (N, 3) is needed");
    shape(Mu, {3}, "Mu: (M, 3) is needed");
    shape(A, {3, 3}, "A: (M, 3, 3) is needed");
    if (A.shape(0) != Mu.shape(0)) throw py::value_error("A and Mu: one matrix for each mean is needed");
    if (!ndt) {
        shape(C, {3, 3}, "C: (N, 3, 3) is needed");
        shape(R, {3}, "R: (3, 3) is needed");
        if (C.shape(0) != P.shape(0) || R.shape(0) != 3) throw py::value_error("C: one matrix for each point, and R: (3, 3), are needed");
    }
    if (I.ndim() != 1 || J.ndim() != 1 || I.shape(0) != J.shape(0)) throw py::value_error("i and j: two lists of the same length are needed");
    Reals H({6, 6}), g(6);
    double *h = H.mutable_data(), *b = g.mutable_data();
    const double *p = P.data(), *mu = Mu.data(), *a = A.data(), *c = C.data(), *r = R.data();
    const int64_t *i = I.data(), *j = J.data(), n = I.shape(0), n_p = P.shape(0), n_mu = Mu.shape(0);
    const threads::Team team;
    bool done = false;
    {
        py::gil_scoped_release nogil;
        done = registration::sums(team, ndt, p, n_p, mu, n_mu, a, c, r, i, j, n, h, b);
    }
    if (!done) return py::none();
    return py::make_tuple(H, g);
}

PYBIND11_MODULE(registration, mod) {
#ifdef RUST_LOOP
    mod.attr("language") = "Rust";
#else
    mod.attr("language") = "C++";
#endif
    mod.def("ndt", [](const Reals &P, const Reals &Mu, const Reals &info, const Index &I, const Index &J) {
        return sums(true, P, Mu, info, Reals(), Reals(), I, J); });
    mod.def("gicp", [](const Reals &P, const Reals &C, const Reals &R, const Reals &Q, const Reals &D, const Index &I, const Index &J) {
        return sums(false, P, Q, D, C, R, I, J); });
}
