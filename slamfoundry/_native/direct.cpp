// The loops of slamfoundry.direct: the twins of _select, _reference and _step there. select: the points with a strong gradient, one per
// cell. reference: grey value and Jacobian of every point in the first image, once per pyramid level. step: the sums of one Gauss-Newton
// step. The solution of the 8 x 8 system and the update of the pose stay in Python.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Reals = py::array_t<double, py::array::c_style | py::array::forcecast>;

static int64_t mirror(int64_t i, int64_t m) { return i < 0 ? -i : i >= m ? 2 * m - 2 - i : i; }

// The k-th smallest of a[0..n), which is left with nothing larger before it: quickselect whose partition has no branch to mispredict,
// which std::nth_element of GCC has.
static double kth(double *a, int64_t n, int64_t k) {
  auto split = [](double *a, int64_t n, auto before) {
    int64_t l = 0;
    for (int64_t i = 0; i < n; i++) { double v = a[i]; a[i] = a[l]; a[l] = v; l += before(v); }
    return l; };
  auto middle = [](double x, double y, double z) { return std::max(std::min(x, y), std::min(std::max(x, y), z)); };
  while (n > 1) {
    auto near = [=](int64_t i) { return middle(a[i], a[i + n/9], a[i + 2 * (n/9)]); };
    double p = middle(near(0), near(3 * (n/9)), near(6 * (n/9)));
    int64_t l = split(a, n, [p](double v) { return v < p; });
    if (k < l) { n = l; continue; }
    a += l; n -= l; k -= l;
    l = split(a, n, [p](double v) { return v <= p; });
    if (k < l) return p;
    a += l; n -= l; k -= l;
  }
  return a[0];
}

// The Scharr gradient of row y between its neighbours p, q, r at the columns l, x, m. The order of the sums is NumPy's.
struct Row {
  const double *p, *q, *r;
  int64_t w;
  Row(const double *I, int64_t y, int64_t h, int64_t w) : p(I + mirror(y - 1, h) * w), q(I + y * w), r(I + mirror(y + 1, h) * w), w(w) {}
  double gx(int64_t l, int64_t m) const { return (3 * ((p[m] - p[l]) + (r[m] - r[l])) + 10 * (q[m] - q[l])) / 32; }
  double gy(int64_t l, int64_t x, int64_t m) const { return (3 * ((r[l] - p[l]) + (r[m] - p[m])) + 10 * (r[x] - p[x])) / 32; }
  double square(int64_t l, int64_t x, int64_t m) const { double a = gx(l, m), b = gy(l, x, m); return a * a + b * b; }
  double length(int64_t x) const { int64_t l = mirror(x - 1, w), m = mirror(x + 1, w); return std::hypot(gx(l, m), gy(l, x, m)); }
};

// In each whole cell the first pixel with the largest Scharr gradient, among those where ok is set and the gradient is above least plus the
// median of the pixel's block. Its length costs a call of hypot, so its square is compared first and hypot decides between those that
// differ by less than NEAR, a thousand times the rounding error. g: room for the squares (h w), part: for one block, U: for one pixel
// (u, v) per cell. Returns how many.
static constexpr double NEAR = 1e-12;

static int64_t direct_select(const double *I, const uint8_t *ok, int64_t h, int64_t w, int64_t cell, int64_t block, double least, double *g, double *part, int64_t *U) {
  for (int64_t y = 0; y < h; y++) {
    const Row row(I, y, h, w);
    double *o = g + y * w;
    o[0] = row.square(1, 0, 1); o[w-1] = row.square(w - 2, w - 1, w - 2);
    #pragma GCC ivdep
    for (int64_t x = 1; x < w - 1; x++) o[x] = row.square(x - 1, x, x + 1);
  }
  const int64_t bw = (w + block - 1) / block, cw = w / cell;
  std::vector<double> least_of(bw * ((h + block - 1) / block)), same;
  for (size_t b = 0; b < least_of.size(); b++) {
    const int64_t y0 = b / bw * block, x0 = b % bw * block, y1 = std::min(y0 + block, h), x1 = std::min(x0 + block, w);
    int64_t n = 0, bad = 0;
    for (int64_t y = y0; y < y1; y++) for (int64_t x = x0; x < x1; x++) { double v = g[y*w+x]; part[n++] = v; bad += v != v; }
    double m = NAN;
    if (!bad) {                                                                // the lengths of the one or two squares in the middle
      const double hi = kth(part, n, n / 2), lo = n % 2 ? hi : *std::max_element(part, part + n / 2);
      const double from = lo * (1 - NEAR), to = hi * (1 + NEAR);
      int64_t k = n / 2;
      same.clear();
      for (int64_t y = y0; y < y1; y++) {
        const double *u = g + y * w;
        int64_t below = 0, in = 0;
        for (int64_t x = x0; x < x1; x++) { below += u[x] < from; in += u[x] <= to; }
        k -= below;
        if (in > below) for (int64_t x = x0; x < x1; x++) if (u[x] >= from && u[x] <= to) same.push_back(u[x] > 0 ? Row(I, y, h, w).length(x) : 0);
      }
      std::sort(same.begin(), same.end());
      m = n % 2 ? same[k] : (same[k - 1] + same[k]) / 2;
    }
    least_of[b] = m + least;
  }
  int64_t n = 0;
  for (int64_t c = 0; c < h / cell * cw; c++) {
    double best = 0, from = 0;                                                 // the largest length, and the square it takes to beat it
    for (int64_t y = c / cw * cell; y < (c / cw + 1) * cell; y++)
      for (int64_t x = c % cw * cell; x < (c % cw + 1) * cell; x++)
        if (const double v = g[y*w+x]; v > from && ok[y*w+x]) {
          const double least = least_of[y / block * bw + x / block];
          if (!(least < 0 || v > least * least * (1 - NEAR))) continue;
          const double a = Row(I, y, h, w).length(x);
          if (a > best && a > least) { best = a; from = v * (1 - NEAR); U[2*n] = x; U[2*n+1] = y; }
        }
    n += best > 0;
  }
  return n;
}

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
    mod.def("select", [](const Reals &I, const py::array_t<bool, py::array::c_style> &ok, py::ssize_t cell, py::ssize_t block, double least) {
        image(I);
        if (ok.ndim() != 2 || ok.shape(0) != I.shape(0) || ok.shape(1) != I.shape(1)) throw py::value_error("ok: one value for each pixel is needed");
        if (cell < 1 || block < 1) throw py::value_error("cell and block: at least 1 pixel is needed");
        const int64_t h = I.shape(0), w = I.shape(1), side = std::min<int64_t>(block, std::max(h, w));
        std::vector<int64_t> U(2 * (h / cell) * (w / cell) + 2);
        int64_t n;
        { py::gil_scoped_release nogil;
          std::unique_ptr<double[]> room(new double[h * w + side * side]);
          n = direct_select(I.data(), (const uint8_t *)ok.data(), h, w, cell, side, least, room.get(), room.get() + h * w, U.data()); }
        py::array_t<int64_t> out({(py::ssize_t)n, (py::ssize_t)2});
        std::copy(U.begin(), U.begin() + 2 * n, out.mutable_data());
        return out; });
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
