// The sliding window of slamfoundry.vio: one linearisation with the landmarks eliminated, and one evaluation of the cost.
// The twins are Window._reduced (with _imu_jac_exact for the IMU rows) and Window._cost, both without the prior, which
// stays in Python with the Levenberg-Marquardt loop, the keyframes and the landmarks.
//
// Flat layout, all doubles, matrices by rows:
//   x (n, 21)     R 9, p 3, v 3, b_g 3, b_a 3
//   pim (f, 148)  the fields of vio._Pim without cov: dR 9, dv 3, dp 3, dt 1, b_g 3, b_a 3, dR_dbg 9, dv_dbg 9, dv_dba 9,
//                 dp_dbg 9, dp_dba 9, W 81; factor f joins keyframes at[f] and at[f] + 1
//   observation o of landmark lm[o] in keyframe kf[o]: z[o] = (u_L, v_L, u_R), u_R = NaN without a stereo match
// Perturbation of a keyframe: (phi, p, v, b_g, b_a), 15 numbers, phi on the right.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
namespace py = pybind11;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Index = py::array_t<int64_t, py::array::c_style>;       // no forcecast: a float index is refused, not cut
using idx = py::ssize_t;

static const double GRAVITY = 9.81;                           // slamfoundry.imu.GRAVITY; a test compares the two
enum { XS = 21, PS = 148 };
enum { P = 9, V = 12, BG = 15, BA = 18 };                      // offsets in a row of x
enum { DR = 0, DV = 9, DP = 12, DT = 15, BG0 = 16, BA0 = 19, RG = 22, VG = 31, VA = 40, PG = 49, PA = 58, WH = 67 };

// ---------------------------------------------------------------- 3x3 algebra
static void mul(const double *a, const double *b, double *c) {             // c = a b
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
}
static void tmul(const double *a, const double *b, double *c) {            // c = a^T b
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) c[3 * i + j] = a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j];
}
static void mulv(const double *a, const double *x, double *y) {            // y = a x
    for (int i = 0; i < 3; ++i) y[i] = a[3 * i] * x[0] + a[3 * i + 1] * x[1] + a[3 * i + 2] * x[2];
}
static void tmulv(const double *a, const double *x, double *y) {           // y = a^T x
    for (int i = 0; i < 3; ++i) y[i] = a[i] * x[0] + a[3 + i] * x[1] + a[6 + i] * x[2];
}
static void hat(const double *w, double *K) {
    K[0] = 0; K[1] = -w[2]; K[2] = w[1]; K[3] = w[2]; K[4] = 0; K[5] = -w[0]; K[6] = -w[1]; K[7] = w[0]; K[8] = 0;
}

// ---------------------------------------------------------------- SO(3): vio._so3_poly, _so3_coef and _log
static void poly(const double *w, double a, double b, double *M) {         // I + a K + b K^2, K = hat(w)
    double x = w[0], y = w[1], z = w[2];
    double xy = b * x * y, xz = b * x * z, yz = b * y * z, x2 = b * x * x, y2 = b * y * y, z2 = b * z * z;
    x *= a; y *= a; z *= a;
    M[0] = 1 - y2 - z2; M[1] = xy - z; M[2] = xz + y;
    M[3] = xy + z; M[4] = 1 - x2 - z2; M[5] = yz - x;
    M[6] = xz - y; M[7] = yz + x; M[8] = 1 - x2 - y2;
}
struct Coef { double A, B, C, F; };
static Coef coef(double th) {
    if (th < 1e-4) return {1 - th * th / 6, 0.5 - th * th / 24, 1.0 / 6, 1.0 / 12};
    double A = std::sin(th) / th, h = std::sin(0.5 * th) / th, B = 2 * h * h;
    return {A, B, (1 - A) / (th * th), (1 - 0.5 * A / B) / (th * th)};
}
static double norm3(const double *v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
static double log3(const double *R, double *w) {                           // returns the angle
    double v[3] = {0.5 * (R[7] - R[5]), 0.5 * (R[2] - R[6]), 0.5 * (R[3] - R[1])}, s = norm3(v);
    double th = std::atan2(s, 0.5 * (R[0] + R[4] + R[8] - 1)), f = s < 1e-8 ? 1 + th * th / 6 : th / s;
    for (int i = 0; i < 3; ++i) w[i] = f * v[i];
    return th;
}

// ---------------------------------------------------------------- the IMU factor: vio._imu_jac_exact
// Residual r (9), and with J the Jacobian (9 x 30) wrt the 15 + 15 coordinates of both keyframes (that of b_j is zero).
static void imu_factor(const double *xi, const double *xj, const double *m, double *r, double *J) {
    double T = m[DT], dbg[3], dba[3], w[3], Exp[9], M[9], dR[9], E[9], dv[3], dp[3], yv[3], yp[3];
    for (int i = 0; i < 3; ++i) {
        double gT = i == 2 ? -GRAVITY * T : 0.0;
        dbg[i] = xi[BG + i] - m[BG0 + i];
        dba[i] = xi[BA + i] - m[BA0 + i];
        dv[i] = xj[V + i] - xi[V + i] - gT;
        dp[i] = xj[P + i] - xi[P + i] - (xi[V + i] + 0.5 * gT) * T;
    }
    mulv(m + RG, dbg, w);
    Coef c = coef(norm3(w));
    poly(w, c.A, c.B, Exp);
    tmul(xi, xj, M);                                           // R_i^T R_j
    mul(m + DR, Exp, dR);
    tmul(dR, M, E);
    double th = log3(E, r);
    tmulv(xi, dv, yv);
    tmulv(xi, dp, yp);
    for (int i = 0; i < 3; ++i) {
        double a = 0, b = 0;                                   // the bias correction of dv and dp
        for (int k = 0; k < 3; ++k) {
            a += m[VG + 3 * i + k] * dbg[k] + m[VA + 3 * i + k] * dba[k];
            b += m[PG + 3 * i + k] * dbg[k] + m[PA + 3 * i + k] * dba[k];
        }
        r[3 + i] = yv[i] - m[DV + i] - a;
        r[6 + i] = yp[i] - m[DP + i] - b;
    }
    if (!J) return;
    double Ji[9], Jr[9], A[9], B[9], Hv[9], Hp[9];
    poly(r, 0.5, coef(th).F, Ji);
    poly(w, -c.B, c.C, Jr);
    mul(Jr, m + RG, A);
    tmul(E, A, B);
    mul(Ji, B, A);                                             // J_r^-1 E^T J_r(w) dR_dbg
    hat(yv, Hv);
    hat(yp, Hp);
    std::fill(J, J + 270, 0.0);
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) {
            double *J0 = J + 30 * i, *J1 = J + 30 * (3 + i), *J2 = J + 30 * (6 + i), Rt = xi[3 * k + i];
            int q = 3 * i + k;
            J0[k] = -(Ji[3 * i] * M[3 * k] + Ji[3 * i + 1] * M[3 * k + 1] + Ji[3 * i + 2] * M[3 * k + 2]);   // -Ji M^T
            J0[9 + k] = -A[q];
            J0[15 + k] = Ji[q];
            J1[k] = Hv[q]; J2[k] = Hp[q];
            J1[6 + k] = J2[3 + k] = -Rt;
            J2[6 + k] = -T * Rt;
            J1[21 + k] = J2[18 + k] = Rt;
            J1[9 + k] = -m[VG + q]; J1[12 + k] = -m[VA + q];
            J2[9 + k] = -m[PG + q]; J2[12 + k] = -m[PA + q];
        }
}

// ---------------------------------------------------------------- the window
constexpr double BEHIND = 1e3;       // whitened error charged for a point behind the camera; the same in slamfoundry/estimation/_vio_window.py

struct Window {
    idx n, m, o, f;
    const double *xj;                                          // the states where the Jacobians are taken: x, or, with
    bool first = false;                                        // first, the first estimates
    const double *x, *l, *z, *pim, *walk;
    const int64_t *kf, *lm, *at;
    double fx, fy, cx, cy, base, sigma, huber, RCB[9], tCB[3];

    // y = R^T (X - p) and Xc, the point in the camera, for the pose s; false when it is less than 0.1 m in front of it.
    bool place(const double *s, const double *X, double *y, double *Xc) const {
        double d[3] = {X[0] - s[P], X[1] - s[P + 1], X[2] - s[P + 2]};
        tmulv(s, d, y);
        mulv(RCB, y, Xc);
        for (int k = 0; k < 3; ++k) Xc[k] += tCB[k];
        return !(Xc[2] < 0.1);
    }

    // Whitened residual r of observation i; false when the point is less than 0.1 m in front of the camera or behind it.
    // y = R^T (X - p), Xc the point in the camera. A NaN depth counts as in front, as in NumPy: the NaN shows in the cost.
    bool residual(idx i, double *y, double *Xc, double *r) const {
        const double *u = z + 3 * i;
        if (!place(x + XS * kf[i], l + 3 * lm[i], y, Xc)) return false;
        r[0] = (fx * Xc[0] / Xc[2] + cx - u[0]) / sigma;
        r[1] = (fy * Xc[1] / Xc[2] + cy - u[1]) / sigma;
        r[2] = std::isfinite(u[2]) ? (fx * (Xc[0] - base) / Xc[2] + cx - u[2]) / sigma : 0.0;
        return true;
    }

    double rho(double e) const { return e <= huber ? 0.5 * e * e : huber * e - 0.5 * huber * huber; }

    // Whitened IMU and bias-walk residuals of factor i: half their squared norm. rw (9), rb (6); J as in imu_factor.
    double imu(idx i, double *rw, double *rb, double *J) const {
        const double *a = x + XS * at[i], *b = a + XS, *q = pim + PS * i, *W = q + WH;
        double r[9], s = std::sqrt(q[DT]), c = 0;
        if (J && first) imu_factor(xj + XS * at[i], xj + XS * (at[i] + 1), q, r, J);
        imu_factor(a, b, q, r, first ? nullptr : J);
        for (int j = 0; j < 9; ++j) {
            rw[j] = 0;
            for (int k = 0; k < 9; ++k) rw[j] += W[9 * j + k] * r[k];
            c += rw[j] * rw[j];
        }
        for (int j = 0; j < 6; ++j) {
            rb[j] = (b[BG + j] - a[BG + j]) / (walk[j] * s);
            c += rb[j] * rb[j];
        }
        return 0.5 * c;
    }

    double cost() const {
        double c = 0, y[3], Xc[3], r[3], rw[9], rb[6];
        for (idx i = 0; i < o; ++i) c += rho(residual(i, y, Xc, r) ? norm3(r) : BEHIND);    // a step behind a point is refused
        for (idx i = 0; i < f; ++i) c += imu(i, rw, rb, nullptr);
        return c;
    }

    // S (15n, 15n), b (15n): the normal equations with the landmarks eliminated. The step of the landmarks for a step
    // dx of the poses is -(l0 + Y dx), l0 (m, 3), Y (m, 3, 6n) over (phi, p) of each keyframe. All four start at zero.
    // lam damps the landmarks' blocks, lam times their diagonal, before they are eliminated. With Jacobians taken elsewhere
    // than at x (first estimates) the landmarks are eliminated without a ridge, which would add information.
    double reduce(double lam, double *S, double *b, double *l0, double *Y) const {
        const idx N = 15 * n, Q = 6 * n;
        std::vector<double> G(9 * n), Hll(9 * m, 0.0), Hlc(18 * n * m, 0.0);            // Hlc[l][k]: 3 x 6
        std::vector<char> seen(n * m, 0);
        for (idx k = 0; k < n; ++k)                                                     // R_CB R^T: world to camera
            for (int i = 0; i < 3; ++i) mulv(xj + XS * k, RCB + 3 * i, &G[9 * k + 3 * i]);
        double c = 0;
        for (idx i = 0; i < o; ++i) {
            double y[3], Xc[3], r[3], Jc[18], Jl[9];
            const idx k = kf[i], j = lm[i];
            seen[n * j + k] = 1;
            if (!residual(i, y, Xc, r)) { c += rho(BEHIND); continue; }                 // pulls on nothing, costs what cost() charges
            const double e = norm3(r), w = e <= huber ? 1.0 : huber / std::max(e, 1e-12);
            c += rho(e);
            if (first && !place(xj + XS * k, l + 3 * j, y, Xc)) continue;
            const double iz = 1 / Xc[2], D[9] = {fx * iz, 0, -fx * Xc[0] * iz * iz, 0, fy * iz, -fy * Xc[1] * iz * iz,
                                                 fx * iz, 0, -fx * (Xc[0] - base) * iz * iz};
            const int rows = std::isfinite(z[3 * i + 2]) ? 3 : 2;
            double DC[9];
            mul(D, RCB, DC);
            mul(D, &G[9 * k], Jl);
            for (int a = 0; a < rows; ++a) {
                const double *g = DC + 3 * a;                                          // g hat(y) = g x y
                double *q = Jc + 6 * a, *h = Jl + 3 * a;
                q[0] = (g[1] * y[2] - g[2] * y[1]) / sigma;
                q[1] = (g[2] * y[0] - g[0] * y[2]) / sigma;
                q[2] = (g[0] * y[1] - g[1] * y[0]) / sigma;
                for (int d = 0; d < 3; ++d) { h[d] /= sigma; q[3 + d] = -h[d]; }
            }
            double *Sk = S + 15 * k * N + 15 * k, *bk = b + 15 * k, *H = &Hll[9 * j], *C = &Hlc[18 * (n * j + k)];
            for (int a = 0; a < rows; ++a) {
                const double *q = Jc + 6 * a, *h = Jl + 3 * a;
                for (int u = 0; u < 6; ++u) {
                    bk[u] += w * q[u] * r[a];
                    for (int v = u; v < 6; ++v) Sk[N * u + v] += w * q[u] * q[v];
                }
                for (int u = 0; u < 3; ++u) {
                    l0[3 * j + u] += w * h[u] * r[a];                                   // g_l for now
                    for (int v = 0; v < 3; ++v) H[3 * u + v] += w * h[u] * h[v];
                    for (int v = 0; v < 6; ++v) C[6 * u + v] += w * h[u] * q[v];
                }
            }
        }
        for (idx j = 0; j < m; ++j) {
            double *H = &Hll[9 * j], *g = l0 + 3 * j, *Yj = Y + 3 * Q * j, I[9], h[3];
            const double *Cj = &Hlc[18 * n * j];
            const char *sj = &seen[n * j];
            for (int d = 0; d < 9; d += 4) H[d] *= 1 + lam;
            if (first) {
                generalised(H, I);
            } else {
                const double ridge = 1e-9 + 1e-9 * (H[0] + H[4] + H[8]);                // as vio._inv3
                for (int d = 0; d < 9; d += 4) H[d] += ridge;
                inverse(H, I);
            }
            for (idx a = 0; a < n; ++a) {
                if (!sj[a]) continue;
                const double *A = Cj + 18 * a;
                double E[18];                                                           // H_ll^-1 H_lc
                for (int u = 0; u < 3; ++u)
                    for (int v = 0; v < 6; ++v) {
                        E[6 * u + v] = I[3 * u] * A[v] + I[3 * u + 1] * A[6 + v] + I[3 * u + 2] * A[12 + v];
                        Yj[Q * u + 6 * a + v] = E[6 * u + v];
                    }
                for (int v = 0; v < 6; ++v) b[15 * a + v] -= E[v] * g[0] + E[6 + v] * g[1] + E[12 + v] * g[2];
                for (idx d = a; d < n; ++d) {
                    if (!sj[d]) continue;
                    const double *B = Cj + 18 * d;
                    for (int u = 0; u < 6; ++u) {
                        double *s = S + (15 * a + u) * N + 15 * d;
                        for (int v = 0; v < 6; ++v) s[v] -= E[u] * B[v] + E[6 + u] * B[6 + v] + E[12 + u] * B[12 + v];
                    }
                }
            }
            mulv(I, g, h);
            std::copy(h, h + 3, g);
        }
        for (idx i = 0; i < f; ++i) {
            double rw[9], rb[6], J[270], WJ[270] = {0};
            c += imu(i, rw, rb, J);
            const double *W = pim + PS * i + WH, s = std::sqrt(pim[PS * i + DT]);
            for (int a = 0; a < 9; ++a)
                for (int k = 0; k < 9; ++k)
                    for (int v = 0; v < 24; ++v) WJ[30 * a + v] += W[9 * a + k] * J[30 * k + v];
            double *Si = S + 15 * at[i] * N + 15 * at[i], *bi = b + 15 * at[i];
            for (int u = 0; u < 24; ++u)
                for (int a = 0; a < 9; ++a) {
                    const double t = WJ[30 * a + u];
                    bi[u] += t * rw[a];
                    for (int v = u; v < 24; ++v) Si[N * u + v] += t * WJ[30 * a + v];
                }
            for (int u = 0; u < 6; ++u) {                                               // b_j - b_i, the bias walk
                const double t = 1 / (walk[u] * s);
                bi[9 + u] -= t * rb[u];
                bi[24 + u] += t * rb[u];
                Si[N * (9 + u) + 9 + u] += t * t;
                Si[N * (24 + u) + 24 + u] += t * t;
                Si[N * (9 + u) + 24 + u] -= t * t;
            }
        }
        for (idx a = 0; a < N; ++a)                                                     // only the upper half was written
            for (idx d = a + 1; d < N; ++d) S[N * d + a] = S[N * a + d];
        return c;
    }

    static void inverse(const double *H, double *I) {                                   // symmetric 3x3
        const double a = H[4] * H[8] - H[5] * H[5], b = H[2] * H[5] - H[1] * H[8], c = H[1] * H[5] - H[2] * H[4];
        const double k = 1 / (H[0] * a + H[1] * b + H[2] * c);
        I[0] = k * a; I[1] = I[3] = k * b; I[2] = I[6] = k * c;
        I[4] = k * (H[0] * H[8] - H[2] * H[2]);
        I[5] = I[7] = k * (H[1] * H[2] - H[0] * H[5]);
        I[8] = k * (H[0] * H[4] - H[1] * H[1]);
    }

    // A generalised inverse I (H I H = H) of a positive semidefinite 3x3, by sweeping out the largest diagonal entry left until that
    // is rounding. The Schur complement is the same for every one of them, because the landmark's rows span H.
    static void generalised(double *H, double *I) {
        bool in[3] = {false, false, false};
        const double least = 1e-12 * std::max({H[0], H[4], H[8]});
        for (int n = 0; n < 3; ++n) {
            int p = -1;
            for (int i = 0; i < 3; ++i)
                if (!in[i] && H[4 * i] > least && (p < 0 || H[4 * i] > H[4 * p])) p = i;
            if (p < 0) break;
            const double d = 1 / H[4 * p], row[3] = {H[3 * p], H[3 * p + 1], H[3 * p + 2]};
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    H[3 * i + j] = i == p && j == p ? -d : i == p ? row[j] * d : j == p ? row[i] * d : H[3 * i + j] - row[i] * d * row[j];
            in[p] = true;
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) I[3 * i + j] = in[i] && in[j] ? -H[3 * i + j] : 0.0;
    }
};

static void need(bool ok, const char *what) {
    if (!ok) throw py::value_error(std::string("window: ") + what);
}

static Window view(const Doubles &x, const Doubles &l, const Index &kf, const Index &lm, const Doubles &z, const Index &at,
                   const Doubles &pim, const Doubles &walk, const Doubles &K, const Doubles &T, double base, double sigma,
                   double huber) {
    need(x.ndim() == 2 && x.shape(1) == XS, "x must be (n, 21)");
    need(l.ndim() == 2 && l.shape(1) == 3, "l must be (m, 3)");
    need(kf.ndim() == 1 && lm.ndim() == 1 && z.ndim() == 2 && z.shape(1) == 3 && kf.shape(0) == z.shape(0)
         && lm.shape(0) == z.shape(0), "kf (o,), lm (o,) and z (o, 3) must have the same length");
    need(at.ndim() == 1 && pim.ndim() == 2 && pim.shape(1) == PS && pim.shape(0) == at.shape(0),
         "at (f,) and pim (f, 148) must have the same length");
    need(walk.ndim() == 1 && walk.shape(0) == 6, "walk must be (6,)");
    need(K.ndim() == 2 && K.shape(0) == 3 && K.shape(1) == 3 && T.ndim() == 2 && T.shape(0) == 4 && T.shape(1) == 4,
         "K must be (3, 3) and T_BC (4, 4)");
    Window w;
    w.n = x.shape(0); w.m = l.shape(0); w.o = z.shape(0); w.f = at.shape(0);
    w.x = w.xj = x.data(); w.l = l.data(); w.z = z.data(); w.pim = pim.data(); w.walk = walk.data();
    w.kf = kf.data(); w.lm = lm.data(); w.at = at.data();
    for (idx i = 0; i < w.o; ++i)
        need(w.kf[i] >= 0 && w.kf[i] < w.n && w.lm[i] >= 0 && w.lm[i] < w.m, "an observation points outside x or l");
    for (idx i = 0; i < w.f; ++i) need(w.at[i] >= 0 && w.at[i] < w.n - 1, "an IMU factor points outside x");
    const double *k = K.data(), *t = T.data();
    w.fx = k[0]; w.fy = k[4]; w.cx = k[2]; w.cy = k[5];
    w.base = base; w.sigma = sigma; w.huber = huber;
    for (int i = 0; i < 3; ++i) {
        w.tCB[i] = -(t[i] * t[3] + t[4 + i] * t[7] + t[8 + i] * t[11]);
        for (int j = 0; j < 3; ++j) w.RCB[3 * i + j] = t[4 * j + i];
    }
    return w;
}

static py::array_t<double> zeros(std::vector<idx> shape) {
    py::array_t<double> a(shape);
    std::fill(a.mutable_data(), a.mutable_data() + a.size(), 0.0);
    return a;
}

PYBIND11_MODULE(window, mod) {
    mod.def("reduce", [](const Doubles &x, const Doubles &l, const Index &kf, const Index &lm, const Doubles &z,
                         const Index &at, const Doubles &pim, const Doubles &walk, const Doubles &K, const Doubles &T_BC,
                         double base, double sigma, double huber, double lam, const std::optional<Doubles> &x_jac) {
        need(lam >= 0, "lam must not be negative");
        Window w = view(x, l, kf, lm, z, at, pim, walk, K, T_BC, base, sigma, huber);
        if (x_jac) {
            need(x_jac->ndim() == 2 && x_jac->shape(0) == w.n && x_jac->shape(1) == XS, "x_jac must have the shape of x");
            w.xj = x_jac->data();
            w.first = true;
        }
        auto S = zeros({15 * w.n, 15 * w.n}), b = zeros({15 * w.n}), l0 = zeros({w.m, 3}), Y = zeros({w.m, 3, 6 * w.n});
        double *s = S.mutable_data(), *g = b.mutable_data(), *t = l0.mutable_data(), *y = Y.mutable_data(), c;
        {
            py::gil_scoped_release nogil;
            c = w.reduce(lam, s, g, t, y);
        }
        return py::make_tuple(S, b, c, l0, Y);
    }, py::arg("x"), py::arg("l"), py::arg("kf"), py::arg("lm"), py::arg("z"), py::arg("at"), py::arg("pim"), py::arg("walk"),
       py::arg("K"), py::arg("T_BC"), py::arg("b"), py::arg("sigma"), py::arg("huber"), py::arg("lam") = 0.0, py::arg("x_jac") = py::none());
    mod.def("cost", [](const Doubles &x, const Doubles &l, const Index &kf, const Index &lm, const Doubles &z,
                       const Index &at, const Doubles &pim, const Doubles &walk, const Doubles &K, const Doubles &T_BC,
                       double base, double sigma, double huber) {
        const Window w = view(x, l, kf, lm, z, at, pim, walk, K, T_BC, base, sigma, huber);
        py::gil_scoped_release nogil;
        return w.cost();
    }, py::arg("x"), py::arg("l"), py::arg("kf"), py::arg("lm"), py::arg("z"), py::arg("at"), py::arg("pim"), py::arg("walk"),
       py::arg("K"), py::arg("T_BC"), py::arg("b"), py::arg("sigma"), py::arg("huber"));
}
