// The sums of one Gauss-Newton step of registration: the twin of the NumPy code in slamfoundry.registration for NDT and GICP.
// The inner loop exists twice, here and in registration.rs. setup.py takes the Rust one where rustc is found, because there it is
// the faster of the two (docs/native-kernels.md), and this one elsewhere. The checks of the input are here for both.
#include <cmath>
#include <cstdint>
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
  for (int64_t k = 0; k < n; k++) {
    const double *p = P + 3 * I[k], *u = Mu + 3 * J[k], *a = A + 9 * J[k];
    double q0 = p[0] - u[0], q1 = p[1] - u[1], q2 = p[2] - u[2], m[9], w = 1;
    if (ndt) { for (int r = 0; r < 9; r++) m[r] = a[r]; }
    else {
      const double *c = C + 9 * I[k]; double t[9], s[9];
      for (int r = 0; r < 3; r++) for (int d = 0; d < 3; d++) t[3*r+d] = R[3*r]*c[d] + R[3*r+1]*c[3+d] + R[3*r+2]*c[6+d];
      for (int r = 0; r < 3; r++) for (int d = 0; d < 3; d++) s[3*r+d] = a[3*r+d] + (t[3*r]*R[3*d] + t[3*r+1]*R[3*d+1] + t[3*r+2]*R[3*d+2]);
      double c0 = s[4]*s[8] - s[5]*s[7], c1 = s[5]*s[6] - s[3]*s[8], c2 = s[3]*s[7] - s[4]*s[6], det = s[0]*c0 + s[1]*c1 + s[2]*c2;
      if (!(det > 0)) return 1;
      double v = 1 / det;
      m[0] = c0*v; m[1] = (s[2]*s[7] - s[1]*s[8])*v; m[2] = (s[1]*s[5] - s[2]*s[4])*v;
      m[3] = c1*v; m[4] = (s[0]*s[8] - s[2]*s[6])*v; m[5] = (s[2]*s[3] - s[0]*s[5])*v;
      m[6] = c2*v; m[7] = (s[1]*s[6] - s[0]*s[7])*v; m[8] = (s[0]*s[4] - s[1]*s[3])*v;
    }
    double e0 = m[0]*q0 + m[1]*q1 + m[2]*q2, e1 = m[3]*q0 + m[4]*q1 + m[5]*q2, e2 = m[6]*q0 + m[7]*q1 + m[8]*q2;
    if (ndt) { w = std::exp(-0.5 * (q0*e0 + q1*e1 + q2*e2)); for (int r = 0; r < 9; r++) m[r] *= w; e0 *= w; e1 *= w; e2 *= w; }
    double x = p[0], y = p[1], z = p[2];
    // N = M [-hat(p)], columns: M (0,-z,y), M (z,0,-x), M (-y,x,0)
    double n00 = m[2]*y - m[1]*z, n01 = m[0]*z - m[2]*x, n02 = m[1]*x - m[0]*y;
    double n10 = m[5]*y - m[4]*z, n11 = m[3]*z - m[5]*x, n12 = m[4]*x - m[3]*y;
    double n20 = m[8]*y - m[7]*z, n21 = m[6]*z - m[8]*x, n22 = m[7]*x - m[6]*y;
    h[0] += m[0]; h[1] += m[1]; h[2] += m[2]; h[3] += n00; h[4] += n01; h[5] += n02;
    h[6] += m[4]; h[7] += m[5]; h[8] += n10; h[9] += n11; h[10] += n12;
    h[11] += m[8]; h[12] += n20; h[13] += n21; h[14] += n22;
    h[15] += y*n20 - z*n10; h[16] += y*n21 - z*n11; h[17] += y*n22 - z*n12;
    h[18] += z*n01 - x*n21; h[19] += z*n02 - x*n22; h[20] += x*n12 - y*n02;
    b[0] += e0; b[1] += e1; b[2] += e2; b[3] += y*e2 - z*e1; b[4] += z*e0 - x*e2; b[5] += x*e1 - y*e0;
  }
  for (int r = 0, k = 0; r < 6; r++) for (int d = r; d < 6; d++, k++) H[6*r+d] = H[6*d+r] = h[k];
  for (int r = 0; r < 6; r++) g[r] = b[r];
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
    int bad;
    {
        py::gil_scoped_release nogil;
        bad = registration_sums(ndt, I.shape(0), P.data(), Mu.data(), A.data(), C.data(), R.data(), I.data(), J.data(), h, b, P.shape(0), Mu.shape(0));
    }
    if (bad) return py::none();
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
