// Pose graphs without Python: residuals and Jacobians of a measured relative pose on SE(2) and SE(3); graph.cpp binds them for
// slamfoundry.optim.factors.Between. The formulas are those of slamfoundry.core.lie, with the same series below 0.2 rad. Poses are
// homogeneous matrices, row by row. Nothing is checked but the size k of the matrices: a number that is not finite gives such a result.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace graph {

inline double poly(double x, const double *c) { return c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * c[4]))); }
constexpr double BELOW = 0.2;
inline double A(double t) { static const double c[] = {1, -1. / 6, 1. / 120, -1. / 5040, 1. / 362880}; return t >= BELOW ? std::sin(t) / t : poly(t * t, c); }
inline double B(double t) { static const double c[] = {1. / 2, -1. / 24, 1. / 720, -1. / 40320, 1. / 3628800}; return t >= BELOW ? (1 - std::cos(t)) / (t * t) : poly(t * t, c); }
inline double C(double t) { static const double c[] = {1. / 6, -1. / 120, 1. / 5040, -1. / 362880, 1. / 39916800}; return t >= BELOW ? (t - std::sin(t)) / (t * t * t) : poly(t * t, c); }
inline double D(double t) { static const double c[] = {-1. / 24, 1. / 720, -1. / 40320, 1. / 3628800, -1. / 479001600}; return t >= BELOW ? (1 - t * t / 2 - std::cos(t)) / (t * t * t * t) : poly(t * t, c); }
inline double E(double t) { static const double c[] = {-1. / 120, 1. / 5040, -1. / 362880, 1. / 39916800, -1. / 6227020800.}; return t >= BELOW ? (t - std::sin(t) - t * t * t / 6) / (t * t * t * t * t) : poly(t * t, c); }
inline double F(double t) { static const double c[] = {1. / 12, 1. / 720, 1. / 30240, 1. / 1209600, 1. / 47900160}; return t >= BELOW ? 1 / (t * t) - 1 / (2 * t * std::tan(t / 2)) : poly(t * t, c); }

struct M3 { double a[3][3]; };
inline M3 operator*(const M3 &x, const M3 &y) {
    M3 z;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) z.a[i][j] = x.a[i][0] * y.a[0][j] + x.a[i][1] * y.a[1][j] + x.a[i][2] * y.a[2][j];
    return z;
}
inline M3 hat(const double *w) { return {{{0, -w[2], w[1]}, {w[2], 0, -w[0]}, {-w[1], w[0], 0}}}; }
inline double norm(const double *w) { return std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]); }

// Jl^-1(w) = I - K/2 + F K^2
inline M3 jl_inv(const double *w) {
    const M3 K = hat(w), KK = K * K;
    const double f = F(norm(w));
    M3 J;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) J.a[i][j] = (i == j) - 0.5 * K.a[i][j] + f * KK.a[i][j];
    return J;
}

inline void log_so3(const M3 &R, double *out) {
    const double w[3] = {(R.a[2][1] - R.a[1][2]) / 2, (R.a[0][2] - R.a[2][0]) / 2, (R.a[1][0] - R.a[0][1]) / 2};
    const double s = norm(w), c = (R.a[0][0] + R.a[1][1] + R.a[2][2] - 1) / 2, th = std::atan2(s, c);
    if (!(c < 0)) { const double q = A(th); for (int k = 0; k < 3; ++k) out[k] = w[k] / q; return; }
    M3 S;                                                        // beyond 90 degrees: the axis from (1 - c) a a^T
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) S.a[i][j] = (R.a[i][j] + R.a[j][i]) / 2 - (i == j) * c;
    int i = 0;
    for (int k = 1; k < 3; ++k) if (S.a[k][k] > S.a[i][i]) i = k;
    const double q = std::sqrt(S.a[i][i] * (1 - c));
    const double a[3] = {S.a[i][0] / q, S.a[i][1] / q, S.a[i][2] / q};
    const double sign = a[0] * w[0] + a[1] * w[1] + a[2] * w[2] >= 0 ? th : -th;
    for (int k = 0; k < 3; ++k) out[k] = sign * a[k];
}

// The block Q of the left Jacobian of SE(3) (eq-q-se3).
inline M3 q_se3(const double *rho, const double *w) {
    const M3 P = hat(rho), W = hat(w), WP = W * P, PW = P * W, WPW = WP * W, WWP = W * WP, PWW = PW * W, X = WPW * W, Y = W * WPW;
    const double t = norm(w), c = C(t), d = D(t), e = E(t);
    M3 Q;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j)
        Q.a[i][j] = 0.5 * P.a[i][j] + c * (WP.a[i][j] + PW.a[i][j] + WPW.a[i][j]) - d * (WWP.a[i][j] + PWW.a[i][j] - 3 * WPW.a[i][j])
                    - 0.5 * (d - 3 * e) * (X.a[i][j] + Y.a[i][j]);
    return Q;
}

struct Pose3 {
    M3 R; double t[3];
    explicit Pose3(const double *T) { for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) R.a[i][j] = T[4 * i + j]; t[i] = T[4 * i + 3]; } }
    Pose3() {}
};
inline Pose3 times(const Pose3 &x, const Pose3 &y) {
    Pose3 z;
    z.R = x.R * y.R;
    for (int i = 0; i < 3; ++i) z.t[i] = x.R.a[i][0] * y.t[0] + x.R.a[i][1] * y.t[1] + x.R.a[i][2] * y.t[2] + x.t[i];
    return z;
}
inline Pose3 inverse(const Pose3 &x) {
    Pose3 z;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) z.R.a[i][j] = x.R.a[j][i];
    for (int i = 0; i < 3; ++i) z.t[i] = -(x.R.a[0][i] * x.t[0] + x.R.a[1][i] * x.t[1] + x.R.a[2][i] * x.t[2]);
    return z;
}

inline void between3(const double *zi, const double *xi, const double *xj, bool exact, double *r, double *Ji, double *Jj) {
    const Pose3 X(xi), Y(xj), T = times(times(Pose3(zi), inverse(X)), Y);
    log_so3(T.R, r + 3);
    const M3 V = jl_inv(r + 3);
    for (int i = 0; i < 3; ++i) r[i] = V.a[i][0] * T.t[0] + V.a[i][1] * T.t[1] + V.a[i][2] * T.t[2];
    if (!Ji) return;
    const Pose3 U = times(inverse(Y), X);
    M3 K = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}}, N = {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}};   // Jr^-1 = [[K, N], [0, K]]
    if (exact) {
        double m[6];
        for (int k = 0; k < 6; ++k) m[k] = -r[k];
        K = jl_inv(m + 3);
        N = K * q_se3(m, m + 3) * K;
    }
    const M3 KR = K * U.R, S = K * (hat(U.t) * U.R), NR = N * U.R;       // times Ad(U) = [[R, t^ R], [0, R]]
    std::memset(Ji, 0, 36 * sizeof(double)); std::memset(Jj, 0, 36 * sizeof(double));
    const double n = exact ? -1 : 0;
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
        Jj[6 * i + j] = Jj[6 * (i + 3) + j + 3] = K.a[i][j];
        Jj[6 * i + j + 3] = n * N.a[i][j];
        Ji[6 * i + j] = Ji[6 * (i + 3) + j + 3] = -KR.a[i][j];
        Ji[6 * i + j + 3] = -(S.a[i][j] + n * NR.a[i][j]);
    }
}

#ifdef __GNUC__
__attribute__((noinline))   // inlined, GCC packs it, and then the time of between2 depends on where the arrays lie
#endif
inline void mul3(const double *x, const double *y, double *z) {
    for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) z[3 * i + j] = x[3 * i] * y[j] + x[3 * i + 1] * y[3 + j] + x[3 * i + 2] * y[6 + j];
}
inline void inv2(const double *T, double *z) {
    z[0] = T[0]; z[1] = T[3]; z[3] = T[1]; z[4] = T[4];
    z[2] = -(T[0] * T[2] + T[3] * T[5]); z[5] = -(T[1] * T[2] + T[4] * T[5]);
    z[6] = z[7] = 0; z[8] = 1;
}

inline void between2(const double *zi, const double *xi, const double *xj, bool exact, double *r, double *Ji, double *Jj) {
    double a[9], b[9], T[9];
    inv2(xi, a); mul3(zi, a, b); mul3(b, xj, T);
    const double th = std::atan2(T[3], T[0]), h = std::fabs(th), p = A(h), b0 = B(h), q = th * b0, den = p * p + q * q;
    r[0] = (p * T[2] + q * T[5]) / den; r[1] = (p * T[5] - q * T[2]) / den; r[2] = th;
    if (!Ji) return;
    double K[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (exact) {                                                 // the inverse of Jr = [[V, c], [0, 1]]
        const double c = C(h), u = r[0] * th * c - r[1] * b0, v = r[0] * b0 + r[1] * th * c;
        K[0] = K[4] = p / den; K[1] = -q / den; K[3] = q / den;
        K[2] = -(K[0] * u + K[1] * v); K[5] = -(K[3] * u + K[4] * v);
    }
    inv2(xj, a); mul3(a, xi, b);
    const double Ad[9] = {b[0], b[1], b[5], b[3], b[4], -b[2], 0, 0, 1};
    mul3(K, Ad, Ji);
    for (int k = 0; k < 9; ++k) { Ji[k] = -Ji[k]; Jj[k] = K[k]; }
}

// Of m measurements Z of Xi^-1 Xj, given as Zinv: r = Log(Zinv Xi^-1 Xj), (m, d), and, unless Ji is null, the Jacobians of r by right
// perturbations of Xi and Xj, (m, d, d). k = 3: SE(2), poses (m, 3, 3), d = 3, order (x, y, angle). k = 4: SE(3), poses (m, 4, 4),
// d = 6, order (translation, rotation). exact: with the inverse right Jacobian of r; otherwise that is taken for the identity.
inline void between(const double *Zinv, const double *Xi, const double *Xj, int64_t m, int64_t k, bool exact, double *r, double *Ji, double *Jj) {
    if (k != 3 && k != 4) throw std::invalid_argument("Zinv: (m, 3, 3) or (m, 4, 4) is needed");
    const int64_t d = k == 3 ? 3 : 6;
    for (int64_t q = 0; q < m; ++q)
        (k == 3 ? between2 : between3)(Zinv + q * k * k, Xi + q * k * k, Xj + q * k * k, exact, r + q * d, Ji ? Ji + q * d * d : nullptr,
                                       Ji ? Jj + q * d * d : nullptr);
}

}  // namespace graph
