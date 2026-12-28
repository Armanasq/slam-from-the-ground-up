// The loops of slamfoundry.direct: the twins of _reference and _step there. reference: grey value and Jacobian of every point in the first image, once per pyramid level. step: the sums of one Gauss-Newton
// step. The solution of the 8 x 8 system and the update of the pose stay in Python.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Reals = py::array_t<double, py::array::c_style | py::array::forcecast>;

static int64_t mirror(int64_t i, int64_t m) { return i < 0 ? -i : i >= m ? 2 * m - 2 - i : i; }

// K: fx, skew, cx, fy, cy. J: d(grey value) / d(rho, theta) = g^T dpi/dX [I, -hat(X)], g the Scharr gradient of the image, bilinear.
static void direct_reference(const double *I, int64_t h, int64_t w, int64_t n, const double *U, const double *X, const double *K, double *ref, double *J) {
  for (int64_t i = 0; i < n; i++, U += 2, X += 3, J += 6) {
    double x = std::clamp(U[0], 0.0, w - 1.001), y = std::clamp(U[1], 0.0, h - 1.001);
    int64_t x0 = (int64_t)x, y0 = (int64_t)y;
    double a = x - x0, b = y - y0, P[4][4];                      // the 4 x 4 pixels around the point
    for (int r = 0; r < 4; r++) for (int c = 0; c < 4; c++) P[r][c] = I[mirror(y0 - 1 + r, h) * w + mirror(x0 - 1 + c, w)];
    double q[4] = {(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b}, gx = 0, gy = 0;
    for (int k = 0; k < 4; k++) {
      int r = k / 2, c = k % 2;
      gx += q[k] * ((3 * (P[r][c+2] - P[r][c]) + 10 * (P[r+1][c+2] - P[r+1][c]) + 3 * (P[r+2][c+2] - P[r+2][c])) / 32);
      gy += q[k] * ((3 * (P[r+2][c] - P[r][c]) + 10 * (P[r+2][c+1] - P[r][c+1]) + 3 * (P[r+2][c+2] - P[r][c+2])) / 32);
    }
    ref[i] = q[0] * P[1][1] + q[1] * P[1][2] + q[2] * P[2][1] + q[3] * P[2][2];
    double v = 1 / X[2], g0 = gx * K[0] * v, g1 = (gx * K[1] + gy * K[3]) * v, g2 = -(g0 * X[0] + g1 * X[1]) * v;
    J[0] = g0; J[1] = g1; J[2] = g2;
    J[3] = X[1] * g2 - X[2] * g1; J[4] = X[2] * g0 - X[0] * g2; J[5] = X[0] * g1 - X[1] * g0;
  }
}

typedef double pair __attribute__((vector_size(16), aligned(8), may_alias));

// Rows 2 u and 2 u + 1 of the sums of W j j^T, and of W j r. Four calls and not a loop: GCC 11 does not unroll that one.
template <int u> static inline void rows(pair S[8][4], pair *s, const pair *j, pair W, pair r) {
  const pair t = W * j[u], a = {t[0], t[0]}, b = {t[1], t[1]};
  for (int v = u; v < 4; v++) { S[2*u][v] += a * j[v]; S[2*u+1][v] += b * j[v]; }
  s[u] += t * r;
}

// H (8 x 8) and g (8) of the points that lie in front of the camera and at least a pixel inside the image, in the order (rho, theta, a, b);
// cost: the sums of the Huber cost and of the squared residuals. Returns how many points that are.
static int64_t direct_step(const double *I, int64_t h, int64_t w, int64_t n, const double *X, const double *K, const double *T, const double *ref,
                           const double *J, double a, double b, double k, double *H, double *g, double *cost) {
  // The sums run over the columns (J, ref, 1); the factors e^a and the signs come in at the end. The points are taken in blocks, so that
  // the two divisions are done for two points at a time.
  enum { B = 64 };
  const double e = std::exp(a), x1 = w - 2, y1 = h - 2;
  pair S[8][4] = {}, s[4] = {};
  double M[8], huber = 0, square = 0, x[B], y[B], z[B], r[B], W[B];
  for (int c = 0; c < 4; c++) { M[c] = K[0] * T[c] + K[1] * T[4+c] + K[2] * T[8+c]; M[4+c] = K[3] * T[4+c] + K[4] * T[8+c]; }      // K T without its last row
  int64_t used = 0, at[B];
  for (int64_t i0 = 0; i0 < n; i0 += B) {
    const int m = (int)std::min<int64_t>(B, n - i0);
    const double *X0 = X + 3 * i0;
    int in = 0;
    for (int i = 0; i < m; i++) {
      const double *q = X0 + 3 * i;
      z[i] = T[8] * q[0] + T[9] * q[1] + T[10] * q[2] + T[11];
      const double v = 1 / z[i];
      x[i] = (M[0] * q[0] + M[1] * q[1] + M[2] * q[2] + M[3]) * v;
      y[i] = (M[4] * q[0] + M[5] * q[1] + M[6] * q[2] + M[7]) * v;
    }
    for (int i = 0; i < m; i++) {
      if (!(z[i] > 0.1 && x[i] >= 1 && x[i] <= x1 && y[i] >= 1 && y[i] <= y1)) continue;
      const int u = (int)x[i], v = (int)y[i];
      const double c = x[i] - u, d = y[i] - v, *p = I + v * w + u;
      const pair column = *(const pair *)p * (1 - d) + *(const pair *)(p + w) * d;
      r[in] = (1 - c) * column[0] + c * column[1] - (e * ref[i0 + i] + b);
      at[in++] = i0 + i;
    }
    for (int i = 0; i < in; i++) {
      const double size = std::fabs(r[i]), some = size < 1e-300 ? 1e-300 : size, near = some < k ? some : k;
      W[i] = near / some;                                                      // 1 up to k, also for a residual of 0
    }
    for (int i = 0; i < in; i++) {
      const double size = std::fabs(r[i]), near = size < k ? size : k;
      huber += near * (size - 0.5 * near); square += r[i] * r[i];
      const double *q = J + 6 * at[i];
      const pair j[4] = {*(const pair *)q, *(const pair *)(q + 2), *(const pair *)(q + 4), {ref[at[i]], 1}}, W2 = {W[i], W[i]}, r2 = {r[i], r[i]};
      rows<0>(S, s, j, W2, r2); rows<1>(S, s, j, W2, r2); rows<2>(S, s, j, W2, r2); rows<3>(S, s, j, W2, r2);
    }
    used += in;
  }
  const double f[8] = {e, e, e, e, e, e, -e, -1};
  for (int u = 0; u < 8; u++) { g[u] = f[u] * s[u/2][u%2]; for (int v = u; v < 8; v++) H[8*u+v] = H[8*v+u] = f[u] * f[v] * S[u][v/2][v%2]; }
  cost[0] = huber; cost[1] = square;
  return used;
}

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
        for (py::ssize_t i = 0; i < 2 * n; i++) if (!std::isfinite(u[i])) throw py::value_error("pixels: a value is not finite");
        Reals ref(n), J({n, (py::ssize_t)6});
        double *r = ref.mutable_data(), *j = J.mutable_data();
        { py::gil_scoped_release nogil; direct_reference(I.data(), I.shape(0), I.shape(1), n, u, X.data(), k, r, j); }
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
          used = direct_step(I.data(), I.shape(0), I.shape(1), n, X.data(), k, T.data(), ref.data(), J.data(), a, b, huber, h, s, c); }
        return py::make_tuple(used, c[0], c[1], H, g); });
}
