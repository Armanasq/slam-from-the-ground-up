// The MSCKF's inner loops without Python: msckf.cpp binds them, the twins of slamfoundry.vio.triangulate, of the per-clone loop in
// Filter._feature_rows, and of Filter.propagate. Conventions as in slamfoundry/estimation/vio.py: R = R_WB, p = p_WB, T_BC the
// left camera in the body frame, z = (u_L, v_L, u_R) with u_R = NaN for a point without a stereo match, attitude error on the left
// (world frame). Matrices are row by row. Nothing is checked: sizes, pointers and columns are the caller's job.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

namespace msckf {

// The product where propagate takes it is kept out of line (mul_apart). Inlined from a header into propagate, it made propagate
// 4 % slower than before the move.
#if defined(__GNUC__)
#define MSCKF_APART __attribute__((noinline)) inline
#else
#define MSCKF_APART inline
#endif

using V3 = std::array<double, 3>;
using M3 = std::array<double, 9>;                                // row by row

inline V3 vec(const double *a) { return {a[0], a[1], a[2]}; }

inline M3 mat(const double *a) {
    M3 m;
    std::copy(a, a + 9, m.begin());
    return m;
}

inline M3 mul(const M3 &a, const M3 &b) {
    M3 c;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
    return c;
}

MSCKF_APART M3 mul_apart(const M3 &a, const M3 &b) { return mul(a, b); }

inline M3 transpose(const M3 &a) { return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]}; }

inline V3 mul(const M3 &a, const V3 &x) {
    return {a[0] * x[0] + a[1] * x[1] + a[2] * x[2], a[3] * x[0] + a[4] * x[1] + a[5] * x[2],
            a[6] * x[0] + a[7] * x[1] + a[8] * x[2]};
}

inline M3 hat(const V3 &w) { return {0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0}; }

// ---------------------------------------------------------------- stereo projection
struct Camera {
    double fx, fy, cx, cy, b;
    M3 RCB;
    V3 tCB;
};

// K (3, 3) of the left camera, b its baseline in m, T (4, 4) the left camera in the body frame.
inline Camera camera(const double *k, double b, const double *T) {
    Camera c{k[0], k[4], k[2], k[5], b, {T[0], T[4], T[8], T[1], T[5], T[9], T[2], T[6], T[10]}, {}};
    c.tCB = mul(c.RCB, V3{T[3], T[7], T[11]});
    for (double &x : c.tCB) x = -x;
    return c;
}

// Pixels z and, when J is given, dz/dX for the world point X (vio.project times R_CB R^T).
inline V3 project(const Camera &c, const M3 &R, const V3 &p, const V3 &X, M3 *J) {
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
inline bool solve3(M3 A, V3 b, V3 &x) {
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
inline bool gauss_newton(const Camera &c, const double *R, const double *p, const double *z, int64_t m, int iters,
                         V3 &X) {
    V3 best = X, d{};
    double e_best = std::numeric_limits<double>::infinity();
    int steps = 0;
    for (int64_t n = 0; n < 5 * int64_t(iters); ++n) {             // 5 * iters wraps in 32 bits
        M3 H{};
        V3 g{};
        double e = 0;
        for (int64_t o = 0; o < m; ++o) {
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

// Whitened residual r (M), Hx (M, n) and Hf (M, 3) of one feature at X seen from m clones. The residual is taken at the
// estimates (R, p), the Jacobian at (Rl, pl); col[o] is the first of clone o's six columns (theta, p) in Hx, with
// 0 <= col[o] <= n - 6. M: 3 rows for each observation with a finite u_R, else 2.
inline void rows(const Camera &c, int64_t m, const double *R, const double *p, const double *Rl, const double *pl, const double *z,
                 const V3 &X, double sigma, const int64_t *col, int64_t n, int64_t M, double *rd, double *x, double *f) {
    std::fill(x, x + M * n, 0.0);
    for (int64_t o = 0; o < m; ++o) {
        const V3 zh = project(c, mat(R + 9 * o), vec(p + 3 * o), X, nullptr), q = vec(pl + 3 * o);
        M3 J;
        project(c, mat(Rl + 9 * o), q, X, &J);
        const M3 T = mul(J, hat({X[0] - q[0], X[1] - q[1], X[2] - q[2]}));
        const int k_end = std::isfinite(z[3 * o + 2]) ? 3 : 2;
        for (int k = 0; k < k_end; ++k, ++rd, x += n, f += 3) {
            *rd = (z[3 * o + k] - zh[k]) / sigma;
            for (int j = 0; j < 3; ++j) {
                x[col[o] + j] = T[3 * k + j] / sigma;
                x[col[o] + 3 + j] = -J[3 * k + j] / sigma;
                f[j] = J[3 * k + j] / sigma;
            }
        }
    }
}

// The coefficients of slamfoundry.lie: closed forms from 0.2 rad, below it the Taylor series to theta^8.
inline double coef(double th, double closed, const std::array<double, 5> &t) {
    const double s = th * th;
    return th >= 0.2 ? closed : t[0] + s * (t[1] + s * (t[2] + s * (t[3] + s * t[4])));
}

// Exp(w) = I + A K + B K^2 and its right Jacobian Jr(w) = I - B K + C K^2, with K = hat(w).
inline void exp_and_jr(const V3 &w, M3 &E, M3 &Jr) {
    const double th = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]), s = std::sin(th), c = std::cos(th);
    const double A = coef(th, s / th, {1, -1. / 6, 1. / 120, -1. / 5040, 1. / 362880});
    const double B = coef(th, (1 - c) / (th * th), {1. / 2, -1. / 24, 1. / 720, -1. / 40320, 1. / 3628800});
    const double C = coef(th, (th - s) / (th * th * th), {1. / 6, -1. / 120, 1. / 5040, -1. / 362880, 1. / 39916800});
    const M3 K = hat(w), KK = mul_apart(K, K);
    for (int i = 0; i < 9; ++i) {
        const double one = i % 4 == 0;
        E[i] = one + A * K[i] + B * KK[i];
        Jr[i] = one - B * K[i] + C * KK[i];
    }
}

inline void put(double *F, int row, int col, const M3 &B, double s) {
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) F[15 * (row + i) + col + j] = s * B[3 * i + j];
}

// One IMU sample held for dt (Filter.propagate): w and a are the sample less the biases, g is gravity, v_fe and p_fe the
// first estimates, q the 15 diagonal entries of Q, P (n, n) the covariance, n >= 15. Writes R1, v1, p1, F (15, 15) and top,
// the first 15 rows of the new covariance (15, n).
inline void propagate(const M3 &R0, const V3 &v, const V3 &p, const V3 &vf, const V3 &pf, const V3 &w, const V3 &a, const V3 &g,
                      const double *qd, const double *Pd, int64_t n, double dt, bool to_stamp, bool fej, double *R1d, double *v1,
                      double *p1, double *F, double *top) {
    M3 E, Jw;
    exp_and_jr({w[0] * dt, w[1] * dt, w[2] * dt}, E, Jw);
    for (double &x : Jw) x *= dt;
    const M3 R1 = mul_apart(R0, E), Rk = to_stamp ? R1 : R0;       // the rotation comes first, or last
    const V3 Ra = mul(Rk, a);
    for (int i = 0; i < 3; ++i) {
        p1[i] = p[i] + v[i] * dt + 0.5 * (Ra[i] + g[i]) * dt * dt;
        v1[i] = v[i] + (Ra[i] + g[i]) * dt;
    }
    std::copy(R1.begin(), R1.end(), R1d);
    std::fill(F, F + 225, 0.0);
    for (int i = 0; i < 15; ++i) F[16 * i] = 1;
    put(F, 0, 9, mul_apart(R1, Jw), -1);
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
        const M3 G = mul_apart(mul_apart(hat(Ra), Rk), Jw);
        put(F, 3, 9, G, 0.5 * dt * dt);
        put(F, 6, 9, G, dt);
    }
    // top = F P[:15], then its left block becomes the symmetric part of top[:, :15] F^T + Q
    std::fill(top, top + 15 * n, 0.0);
    for (int i = 0; i < 15; ++i)
        for (int k = 0; k < 15; ++k)
            for (int64_t j = 0; j < n; ++j) top[i * n + j] += F[15 * i + k] * Pd[k * n + j];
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

}  // namespace msckf
