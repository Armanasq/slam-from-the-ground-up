// IMU preintegration of one interval with noise, without Python: preint.cpp binds it as the twin of the loop in
// slamfoundry.sensors.preint.preintegrate, where the formulas and the hold of the samples are described. Matrices are row by row;
// the state of the covariance is (phi, v, p), and with a bias random walk (phi, v, p, b_g, b_a).
// Build with -ffp-contract=off for the bits of Python.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace preint {

// Where the results go, row by row: dR, dv (frame of the first stamp, gravity removed), dp, their first-order derivatives to the
// gyroscope and accelerometer biases, and the covariance S, 9 x 9 or with a bias walk 15 x 15.
struct Out { double *dR, *dv, *dp, *dR_dbg, *dv_dbg, *dv_dba, *dp_dbg, *dp_dba, *S; };

// ---------------------------------------------------------------- 3x3 algebra
inline void mul(const double *a, const double *b, double *c) {             // c = a b
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
}
inline void tmul(const double *a, const double *b, double *c) {            // c = a^T b
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c[3 * i + j] = a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j];
}

// ---------------------------------------------------------------- SO(3): slamfoundry.lie.exp_so3 and jr_so3
struct Coef { double A, B, C; };                               // sin(th)/th, (1 - cos th)/th^2, (th - sin th)/th^3
inline Coef coef(double th) {
    const double x = th * th;
    if (th >= 0.2) {                                           // slamfoundry.lie.SERIES_BELOW; a NaN goes on to the series
        const double s = std::sin(th);
        return {s / th, (1 - std::cos(th)) / x, (th - s) / (x * th)};
    }
    return {1 + x * (-1.0 / 6 + x * (1.0 / 120 + x * (-1.0 / 5040 + x / 362880))),
            1.0 / 2 + x * (-1.0 / 24 + x * (1.0 / 720 + x * (-1.0 / 40320 + x / 3628800))),
            1.0 / 6 + x * (-1.0 / 120 + x * (1.0 / 5040 + x * (-1.0 / 362880 + x / 39916800)))};
}
inline void poly(const double *w, double a, double b, double *M) {         // I + a K + b K^2, K = hat(w)
    double x = w[0], y = w[1], z = w[2];
    double xy = b * x * y, xz = b * x * z, yz = b * y * z, x2 = b * x * x, y2 = b * y * y, z2 = b * z * z;
    x *= a; y *= a; z *= a;
    M[0] = 1 - y2 - z2; M[1] = xy - z; M[2] = xz + y;
    M[3] = xy + z; M[4] = 1 - x2 - z2; M[5] = yz - x;
    M[6] = xz - y; M[7] = yz + x; M[8] = 1 - x2 - y2;
}
inline void exp_jr(const double *w, double h, double *E, double *J) {      // Exp(w h) and J_r(w h) h
    const double v[3] = {w[0] * h, w[1] * h, w[2] * h};
    const Coef c = coef(std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
    poly(v, c.A, c.B, E);
    poly(v, -c.B, c.C, J);
    for (int i = 0; i < 9; ++i) J[i] *= h;
}

// ---------------------------------------------------------------- the loop
template <int M> inline void put(double *X, int row, int col, const double *a, double s) {   // the 3x3 block s a
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) X[M * (row + i) + col + j] = s * a[3 * i + j];
}

// S <- A S A^T + B diag(q) B^T, for M states and N noises. All zeros take part, so that a NaN spreads as in NumPy.
template <int M, int N> inline void cov_step(const double *A, const double *B, const double *q, double *S) {
    double AS[M * M] = {}, T[M * M] = {};
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < M; ++k)
            for (int j = 0; j < M; ++j) AS[M * i + j] += A[M * i + k] * S[M * k + j];
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < M; ++j) {
            double s = 0, t = 0;
            for (int k = 0; k < M; ++k) s += AS[M * i + k] * A[M * j + k];
            for (int k = 0; k < N; ++k) t += B[N * i + k] * q[k] * B[N * j + k];
            T[M * i + j] = s + t;
        }
    std::copy(T, T + M * M, S);
}

// M = 9: sig = (sigma_g, sigma_a). M = 15: sig = (sigma_g, sigma_a, sigma_bg, sigma_ba).
template <int M> inline void integrate(const double *gyro, const double *acc, int64_t n, double dt, const double *bg,
                                       const double *ba, const double *sig, const Out &o) {
    constexpr int N = M == 9 ? 6 : 12;
    static const double I3[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int i = 0; i < 9; i += 4) o.dR[i] = 1;
    for (int64_t k = 0; k <= n; ++k) {
        const double hm = k == 0 ? 0.0 : 0.5 * dt, H = hm + (k == n ? 0.0 : 0.5 * dt), h2 = 0.5 * (H * H);
        double w[3], a[3], Em[9], E[9], Et[9], Jc[9], J[9], Rc[9], Rca[9], X[9], Y[9];
        for (int i = 0; i < 3; ++i) {
            w[i] = gyro[3 * k + i] - bg[i];
            a[i] = acc[3 * k + i] - ba[i];
        }
        exp_jr(w, hm, Em, Jc);
        exp_jr(w, H, E, J);
        mul(o.dR, Em, Rc);                                                 // Delta R at the sample's stamp
        const double K[9] = {0, -a[2], a[1], a[2], 0, -a[0], -a[1], a[0], 0};
        mul(Rc, K, Rca);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) Et[3 * i + j] = E[3 * j + i];

        double A[M * M] = {}, B[M * N] = {}, q[N];
        for (int i = 0; i < M; ++i) A[M * i + i] = 1;
        put<M>(A, 0, 0, Et, 1);
        for (int i = 0; i < 3; ++i)                                        // X = Rca Em^T
            for (int j = 0; j < 3; ++j)
                X[3 * i + j] = Rca[3 * i] * Em[3 * j] + Rca[3 * i + 1] * Em[3 * j + 1] + Rca[3 * i + 2] * Em[3 * j + 2];
        put<M>(A, 3, 0, X, -H);
        put<M>(A, 6, 0, X, -h2);
        put<M>(A, 6, 3, I3, H);
        mul(Rca, Jc, X);
        put<N>(B, 0, 0, J, 1);
        put<N>(B, 3, 0, X, -H);                                            // gyro noise before the stamp turns a
        put<N>(B, 6, 0, X, -h2);
        put<N>(B, 3, 3, Rc, H);
        put<N>(B, 6, 3, Rc, h2);
        for (int i = 0; i < 6; ++i) q[i] = sig[i / 3] * sig[i / 3] / dt;
        if constexpr (M == 15) {                                           // the drifting bias enters like the white noise
            for (int i = 0; i < 9; ++i) std::copy(B + N * i, B + N * i + 6, A + M * i + 9);
            for (int i = 0; i < 6; ++i) {
                B[N * (9 + i) + 6 + i] = 1;
                q[6 + i] = sig[2 + i / 3] * sig[2 + i / 3] * H;
            }
        }
        cov_step<M, N>(A, B, q, o.S);

        // Position before velocity before rotation: each uses the values before this sample
        tmul(Em, o.dR_dbg, X);
        for (int i = 0; i < 9; ++i) X[i] -= Jc[i];
        mul(Rca, X, Y);                                                    // Rca dRc/dbg
        tmul(E, o.dR_dbg, X);
        for (int i = 0; i < 9; ++i) {
            o.dp_dba[i] += o.dv_dba[i] * H - Rc[i] * h2;
            o.dp_dbg[i] += o.dv_dbg[i] * H - Y[i] * h2;
            o.dv_dba[i] -= Rc[i] * H;
            o.dv_dbg[i] -= Y[i] * H;
            o.dR_dbg[i] = X[i] - J[i];
        }
        for (int i = 0; i < 3; ++i) {
            const double f = Rc[3 * i] * a[0] + Rc[3 * i + 1] * a[1] + Rc[3 * i + 2] * a[2];
            o.dp[i] += o.dv[i] * H + f * h2;
            o.dv[i] += f * H;
        }
        mul(o.dR, E, X);
        std::copy(X, X + 9, o.dR);
    }
}

// gyro (rad/s) and acc (m/s^2), (samples, 3): taken dt seconds apart at both stamps and between, at least 2. bg, ba (3): the biases,
// held constant. sig: the continuous white-noise densities (sigma_g, sigma_a), and with walk the bias random-walk densities
// (sigma_bg, sigma_ba) after them. The arrays of o are written from the start, whatever they held. A bad argument throws
// std::invalid_argument.
inline void preintegrate(const double *gyro, const double *acc, int64_t samples, double dt, const double *bg, const double *ba,
                         const double *sig, bool walk, const Out &o) {
    if (samples < 2) throw std::invalid_argument("preint: gyro must be (n + 1, 3) with n at least 1");
    if (dt == 0) throw std::invalid_argument("preint: dt is zero");
    const int64_t m = walk ? 15 : 9;
    for (double *x : {o.dR, o.dR_dbg, o.dv_dbg, o.dv_dba, o.dp_dbg, o.dp_dba}) std::fill_n(x, 9, 0.0);
    std::fill_n(o.dv, 3, 0.0), std::fill_n(o.dp, 3, 0.0), std::fill_n(o.S, m * m, 0.0);
    if (walk) integrate<15>(gyro, acc, samples - 1, dt, bg, ba, sig, o);
    else integrate<9>(gyro, acc, samples - 1, dt, bg, ba, sig, o);
}

}  // namespace preint
