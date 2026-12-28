// The sums of one Gauss-Newton step of registration: the twin of the NumPy code in slamfoundry.registration for NDT and GICP.
// The inner loop exists twice, here and in registration.rs. setup.py takes the Rust one where rustc is found, because there it is
// the faster of the two (docs/native-kernels.md), and this one elsewhere. The checks of the input are here for both.
#include "registration.h"
#include "threads.h"
#include <cstdint>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Reals = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<int64_t, py::array::c_style>;

// Pairs (i, j): residual p_i - mu_j with information M. ndt: M = A_j, weighted by exp(-m/2). Otherwise GICP: M = (A_j + R C_i R^T)^-1.
// H (6 x 6) and g (6) in the order (translation, rotation), with the Jacobian [I, -hat(p)]. Returns 1 if a matrix has no inverse.
#ifdef RUST_LOOP
extern "C" int registration_sums(int ndt, int64_t n, const double *P, const double *Mu, const double *A, const double *C, const double *R,
                                 const int64_t *I, const int64_t *J, double *H, double *g, int64_t n_p, int64_t n_mu);
#else
static int registration_sums(int ndt, int64_t n, const double *P, const double *Mu, const double *A, const double *C, const double *R,
                             const int64_t *I, const int64_t *J, double *H, double *g, int64_t, int64_t) {
  double h[21] = {0}, b[6] = {0};
  for (int64_t k = 0; k < n; k++)
    if (!add_pair(ndt, P + 3 * I[k], Mu + 3 * J[k], A + 9 * J[k], ndt ? nullptr : C + 9 * I[k], R, h, b)) return 1;
  unpack(h, b, H, g);
  return 0;
}
#endif

static void shape(const Reals &a, std::initializer_list<py::ssize_t> tail, const char *what) {
    bool ok = a.ndim() == (py::ssize_t)tail.size() + 1;
    py::ssize_t k = 1;
    for (py::ssize_t s : tail) ok = ok && a.shape(k++) == s;
    if (!ok) throw py::value_error(what);
}

static void inside(const Index &a, py::ssize_t n, const char *what) {
    const int64_t *p = a.data();
    for (py::ssize_t k = 0; k < a.shape(0); ++k)
        if (p[k] < 0 || p[k] >= n) throw py::value_error(what);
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
    inside(I, P.shape(0), "i: an index outside P");
    inside(J, Mu.shape(0), "j: an index outside Mu");
    Reals H({6, 6}), g(6);
    double *h = H.mutable_data(), *b = g.mutable_data();
    std::fill_n(h, 36, 0.0), std::fill_n(b, 6, 0.0);
    constexpr int64_t CHUNK = 1024;
    struct Part { double H[36], g[6]; int bad; };
    std::vector<Part> parts((I.shape(0) + CHUNK - 1) / CHUNK);
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        const double *p = P.data(), *mu = Mu.data(), *a = A.data(), *c = C.data(), *r = R.data();
        const int64_t *i = I.data(), *j = J.data(), n_p = P.shape(0), n_mu = Mu.shape(0);
        team.chunks(I.shape(0), CHUNK, [&](int64_t k, int64_t from, int64_t to) {
            Part &s = parts[k];
            s.bad = registration_sums(ndt, to - from, p, mu, a, c, r, i + from, j + from, s.H, s.g, n_p, n_mu);
        });
    }
    for (const Part &s : parts) {                       // in the order of the pairs
        if (s.bad) return py::none();
        for (int k = 0; k < 36; ++k) h[k] += s.H[k];
        for (int k = 0; k < 6; ++k) b[k] += s.g[k];
    }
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
