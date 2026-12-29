// The MSCKF's inner loops: the twins of slamfoundry.vio.triangulate, of the per-clone loop in Filter._feature_rows, and of
// Filter.propagate. Conventions as in slamfoundry/estimation/vio.py: R = R_WB, p = p_WB, T_BC the left camera in the body frame,
// z = (u_L, v_L, u_R) with u_R = NaN for a point without a stereo match, attitude error on the left (world frame).
#include "arrays.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <string>
#include <utility>
namespace py = pybind11;
using Array = arrays::Cast<double>;
using V3 = std::array<double, 3>;
using M3 = std::array<double, 9>;                                // row by row

static void need(const Array &a, std::initializer_list<py::ssize_t> shape, const char *name) {
    bool ok = a.ndim() == static_cast<py::ssize_t>(shape.size());
    py::ssize_t k = 0;
    for (py::ssize_t s : shape) ok = ok && a.shape(k++) == s;
    if (!ok) throw py::value_error(std::string("msckf: ") + name + " has the wrong shape");
}

static V3 vec(const double *a) { return {a[0], a[1], a[2]}; }

static M3 mat(const double *a) {
    M3 m;
    std::copy(a, a + 9, m.begin());
    return m;
}

static M3 mul(const M3 &a, const M3 &b) {
    M3 c;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
    return c;
}

static M3 transpose(const M3 &a) { return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]}; }

static V3 mul(const M3 &a, const V3 &x) {
    return {a[0] * x[0] + a[1] * x[1] + a[2] * x[2], a[3] * x[0] + a[4] * x[1] + a[5] * x[2],
            a[6] * x[0] + a[7] * x[1] + a[8] * x[2]};
}

static M3 hat(const V3 &w) { return {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0}; }

// ---------------------------------------------------------------- stereo projection
struct Camera {
    double fx, fy, cx, cy, b;
    M3 RCB;
    V3 tCB;
};

static Camera camera(const Array &K, double b, const Array &T_BC) {
    need(K, {3, 3}, "K");
    need(T_BC, {4, 4}, "T_BC");
    const double *k = K.data(), *T = T_BC.data();
    Camera c{k[0], k[4], k[2], k[5], b, {T[0], T[4], T[8], T[1], T[5], T[9], T[2], T[6], T[10]}, {}};
    c.tCB = mul(c.RCB, V3{T[3], T[7], T[11]});
    for (double &x : c.tCB) x = -x;
    return c;
}

// Pixels z and, when J is given, dz/dX for the world point X (vio.project times R_CB R^T).
static V3 project(const Camera &c, const M3 &R, const V3 &p, const V3 &X, M3 *J) {
    const M3 Rt = transpose(R);
    const V3 q = mul(c.RCB, mul(Rt, V3{X[0] - p[0], X[1] - p[1], X[2] - p[2]}));
    const double x = q[0] + c.tCB[0], y = q[1] + c.tCB[1], d = q[2] + c.tCB[2];
    if (J) {
        const M3 A = mul(c.RCB, Rt);
        const double a = c.fx / d, b = c.fy / d;
        const double u = -c.fx * x / (d * d), v = -c.fy * y / (d * d), w = -c.fx * (x - c.b) / (d * d);
        for (int j = 0; j < 3; ++j) {
            (*J)[j] = a * A[j] + u * A[6 + j];
            (*J)[3 + j] = b * A[3 + j] + v * A[6 + j];
            (*J)[6 + j] = a * A[j] + w * A[6 + j];
        }
    }
    return {c.fx * x / d + c.cx, c.fy * y / d + c.cy, c.fx * (x - c.b) / d + c.cx};
}

// x = A^-1 b by Gaussian elimination with row pivoting, as LAPACK's gesv. False when a pivot is exactly zero.
static bool solve3(M3 A, V3 b, V3 &x) {
    for (int k = 0; k < 3; ++k) {
        int m = k;
        for (int i = k + 1; i < 3; ++i)
            if (std::fabs(A[3 * i + k]) > std::fabs(A[3 * m + k])) m = i;
        if (A[3 * m + k] == 0) return false;
        if (m != k) {
            for (int j = 0; j < 3; ++j) std::swap(A[3 * k + j], A[3 * m + j]);
            std::swap(b[k], b[m]);
        }
        for (int i = k + 1; i < 3; ++i) {
            const double l = A[3 * i + k] / A[3 * k + k];
            for (int j = k + 1; j < 3; ++j) A[3 * i + j] -= l * A[3 * k + j];
            b[i] -= l * b[k];
        }
    }
    for (int k = 2; k >= 0; --k) {
        for (int j = k + 1; j < 3; ++j) b[k] -= A[3 * k + j] * x[j];
        x[k] = b[k] / A[3 * k + k];
    }
    return true;
}

// A step that makes the squared pixel error larger is halved until it does not, as in vio.triangulate.
static bool gauss_newton(const Camera &c, const double *R, const double *p, const double *z, py::ssize_t m, int iters,
                         V3 &X) {
    V3 best = X, d{};
    double e_best = std::numeric_limits<double>::infinity();
    int steps = 0;
    for (int64_t n = 0; n < 5 * int64_t(iters); ++n) {             // 5 * iters wraps in 32 bits
        M3 H{};
        V3 g{};
        double e = 0;
        for (py::ssize_t o = 0; o < m; ++o) {
            M3 J;
            const V3 zh = project(c, mat(R + 9 * o), vec(p + 3 * o), X, &J);
            const int rows = std::isfinite(z[3 * o + 2]) ? 3 : 2;
            double eo = 0;
            for (int k = 0; k < rows; ++k) eo += (zh[k] - z[3 * o + k]) * (zh[k] - z[3 * o + k]);
            e += eo;
            for (int i = 0; i < 3; ++i) {                        // summed per view first, the order of J.T @ J in NumPy
                double Hi[3] = {}, gi = 0;
                for (int k = 0; k < rows; ++k) {
                    for (int j = 0; j < 3; ++j) Hi[j] += J[3 * k + i] * J[3 * k + j];
                    gi += J[3 * k + i] * (zh[k] - z[3 * o + k]);
                }
                for (int j = 0; j < 3; ++j) H[3 * i + j] += Hi[j];
                g[i] += gi;
            }
        }
        if (e > e_best * (1 + 1e-9) + 1e-12) {
            for (int i = 0; i < 3; ++i) d[i] *= 0.5, X[i] = best[i] - d[i];
            continue;
        }
        best = X;
        e_best = e;
        if (steps == iters) return true;
        for (int i = 0; i < 3; ++i) H[4 * i] += 1e-9;
        if (!solve3(H, g, d)) return false;
        for (int i = 0; i < 3; ++i) X[i] -= d[i];
        ++steps;
        if (std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) < 1e-8) return true;
    }
    X = best;
    return true;
}

static Array triangulate(const Array &K, double b, const Array &T_BC, const Array &R, const Array &p, const Array &z,
                         const Array &X0, int iters) {
    const Camera c = camera(K, b, T_BC);
    if (z.ndim() != 2) throw py::value_error("msckf: z has the wrong shape");
    const py::ssize_t m = z.shape(0);
    need(z, {m, 3}, "z");
    need(R, {m, 3, 3}, "R");
    need(p, {m, 3}, "p");
    need(X0, {3}, "X0");
    const double *Rd = R.data(), *pd = p.data(), *zd = z.data();
    V3 X = vec(X0.data());
    bool ok;
    {
        py::gil_scoped_release nogil;
        ok = gauss_newton(c, Rd, pd, zd, m, iters, X);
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
    const Camera c = camera(K, b, T_BC);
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
    const V3 X = vec(X_.data());
    Array r(M), Hx({M, n}), Hf({M, py::ssize_t(3)});
    double *rd = r.mutable_data(), *x = Hx.mutable_data(), *f = Hf.mutable_data();
    {
        py::gil_scoped_release nogil;
        std::fill(x, x + M * n, 0.0);
        for (py::ssize_t o = 0; o < m; ++o) {
            const V3 zh = project(c, mat(Rd + 9 * o), vec(pd + 3 * o), X, nullptr), q = vec(pld + 3 * o);
            M3 J;
            project(c, mat(Rld + 9 * o), q, X, &J);
            const M3 T = mul(J, hat({X[0] - q[0], X[1] - q[1], X[2] - q[2]}));
            const int k_end = std::isfinite(zd[3 * o + 2]) ? 3 : 2;
            for (int k = 0; k < k_end; ++k, ++rd, x += n, f += 3) {
                *rd = (zd[3 * o + k] - zh[k]) / sigma;
                for (int j = 0; j < 3; ++j) {
                    x[cd[o] + j] = T[3 * k + j] / sigma;
                    x[cd[o] + 3 + j] = -J[3 * k + j] / sigma;
                    f[j] = J[3 * k + j] / sigma;
                }
            }
        }
    }
    return py::make_tuple(r, Hx, Hf);
}

// ---------------------------------------------------------------- propagation
// The coefficients of slamfoundry.lie: closed forms from 0.2 rad, below it the Taylor series to theta^8.
static double coef(double th, double closed, const std::array<double, 5> &t) {
    const double s = th * th;
    return th >= 0.2 ? closed : t[0] + s * (t[1] + s * (t[2] + s * (t[3] + s * t[4])));
}

// Exp(w) = I + A K + B K^2 and its right Jacobian Jr(w) = I - B K + C K^2, with K = hat(w).
static void exp_and_jr(const V3 &w, M3 &E, M3 &Jr) {
    const double th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]), s = std::sin(th), c = std::cos(th);
    const double A = coef(th, s / th, {1, -1. / 6, 1. / 120, -1. / 5040, 1. / 362880});
    const double B = coef(th, (1 - c) / (th * th), {1. / 2, -1. / 24, 1. / 720, -1. / 40320, 1. / 3628800});
    const double C = coef(th, (th - s) / (th * th * th), {1. / 6, -1. / 120, 1. / 5040, -1. / 362880, 1. / 39916800});
    const M3 K = hat(w), KK = mul(K, K);
    for (int i = 0; i < 9; ++i) {
        const double one = i % 4 == 0;
        E[i] = one + A * K[i] + B * KK[i];
        Jr[i] = one - B * K[i] + C * KK[i];
    }
}

static void put(double *F, int row, int col, const M3 &B, double s) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) F[15 * (row + i) + col + j] = s * B[3 * i + j];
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
    const M3 R0 = mat(R_.data());
    const V3 v = vec(v_.data()), p = vec(p_.data()), w = vec(w_.data()), a = vec(a_.data()), g = vec(gw.data());
    const V3 vf = vec(v_fe.data()), pf = vec(p_fe.data());
    const double *qd = q.data(), *Pd = P.data();
    Array R1_({k3, k3}), v1_(3), p1_(3), F_({k15, k15}), top_({k15, n});
    double *F = F_.mutable_data(), *top = top_.mutable_data(), *R1d = R1_.mutable_data(), *v1 = v1_.mutable_data(),
           *p1 = p1_.mutable_data();
    {
        py::gil_scoped_release nogil;
        M3 E, Jw;
        exp_and_jr({w[0] * dt, w[1] * dt, w[2] * dt}, E, Jw);
        for (double &x : Jw) x *= dt;
        const M3 R1 = mul(R0, E), Rk = to_stamp ? R1 : R0;       // the rotation comes first, or last
        const V3 Ra = mul(Rk, a);
        for (int i = 0; i < 3; ++i) {
            p1[i] = p[i] + v[i] * dt + 0.5 * (Ra[i] + g[i]) * dt * dt;
            v1[i] = v[i] + (Ra[i] + g[i]) * dt;
        }
        std::copy(R1.begin(), R1.end(), R1d);
        std::fill(F, F + 225, 0.0);
        for (int i = 0; i < 15; ++i) F[16 * i] = 1;
        put(F, 0, 9, mul(R1, Jw), -1);
        V3 dv, dp;                                               // the velocity and position the rotation error moves
        for (int i = 0; i < 3; ++i) {
            dv[i] = fej ? v1[i] - vf[i] - g[i] * dt : Ra[i] * dt;
            dp[i] = fej ? p1[i] - pf[i] - vf[i] * dt - 0.5 * g[i] * dt * dt : 0.5 * Ra[i] * dt * dt;
        }
        put(F, 6, 0, hat(dv), -1);
        put(F, 3, 0, hat(dp), -1);
        put(F, 3, 6, {1, 0, 0, 0, 1, 0, 0, 0, 1}, dt);
        put(F, 3, 12, Rk, -0.5 * dt * dt);
        put(F, 6, 12, Rk, -dt);
        if (to_stamp) {                                          // the gyro bias turned Rk before it rotated a
            const M3 G = mul(mul(hat(Ra), Rk), Jw);
            put(F, 3, 9, G, 0.5 * dt * dt);
            put(F, 6, 9, G, dt);
        }
        // top = F P[:15], then its left block becomes the symmetric part of top[:, :15] F^T + Q
        std::fill(top, top + 15 * n, 0.0);
        for (int i = 0; i < 15; ++i)
            for (int k = 0; k < 15; ++k)
                for (py::ssize_t j = 0; j < n; ++j) top[i * n + j] += F[15 * i + k] * Pd[k * n + j];
        double S[225];
        for (int i = 0; i < 15; ++i)
            for (int j = 0; j < 15; ++j) {
                double s = i == j ? qd[i] : 0.0;
                for (int k = 0; k < 15; ++k) s += top[i * n + k] * F[15 * j + k];
                S[15 * i + j] = s;
            }
        for (int i = 0; i < 15; ++i)
            for (int j = 0; j < 15; ++j) top[i * n + j] = 0.5 * (S[15 * i + j] + S[15 * j + i]);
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
