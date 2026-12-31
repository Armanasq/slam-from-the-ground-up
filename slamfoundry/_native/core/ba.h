// Bundle adjustment without Python: residuals and Jacobians of the BAL and the pinhole camera, the normal equations, the elimination of
// the points and its back-substitution. ba.cpp binds them for slamfoundry.estimation.ba, and ba_cuda.cu takes the arithmetic of one
// observation and of one point block, which the processor and the card share.
//
// Observation k is of point pt[k] by camera cam[k]; H = J^T J has blocks U (C, c, c) per camera, V (P, 3, 3) per point and W (m, c, 3) per
// observation; g = J^T r is gc (C, c) and gp (P, 3). Arrays are dense and row by row, poses are 4 x 4 (world to camera). The outputs that
// are added into start at zero. Sizes, pointers and indices are the caller's: nothing is checked but that a block is in its pattern. A team
// (../threads.h) is made by one thread at a time and gives the same bits with any number of threads. Build with -ffp-contract=off for the
// bits of Python.
#pragma once
#include "../threads.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef __CUDACC__
#define BA_HD __host__ __device__
#else
#define BA_HD
#endif

namespace ba {

using Size = std::ptrdiff_t;

// The camera point R x + t. The order of the sum is the one of NumPy's einsum, so that residuals agree to the last bit.
BA_HD inline void to_camera(const double *T, const double *x, double *p) {
    for (int i = 0; i < 3; ++i) p[i] = T[4 * i] * x[0] + T[4 * i + 2] * x[2] + T[4 * i + 1] * x[1] + T[4 * i + 3];
}

// One row of the Jacobians from a, the derivative of that residual by the camera point (eq-pnp-jac): b = a R for the
// point and for rho, and -b x^ = x cross b for theta.
BA_HD inline void chain(const double *a, const double *T, const double *x, double *Jc, double *Jp) {
    double b[3];
    for (int j = 0; j < 3; ++j) b[j] = a[0] * T[j] + a[1] * T[4 + j] + a[2] * T[8 + j];
    for (int j = 0; j < 3; ++j) Jc[j] = Jp[j] = b[j];
    Jc[3] = b[2] * x[1] - b[1] * x[2];
    Jc[4] = b[0] * x[2] - b[2] * x[0];
    Jc[5] = b[1] * x[0] - b[0] * x[1];
}

// One observation z of point x by the BAL camera (T, c): r (2), and unless Jc is null the Jacobians Jc (2, 9), Jp (2, 3).
BA_HD inline void bal_observation(const double *T, const double *x, const double *c, const double *z, double *r, double *Jc,
                               double *Jp) {
    const double f = c[0], k1 = c[1], k2 = c[2];
    double P[3];
    to_camera(T, x, P);
    const double iz = 1.0 / P[2], p[2] = {-P[0] * iz, -P[1] * iz}, r2 = p[0] * p[0] + p[1] * p[1];
    const double rad = 1 + k1 * r2 + k2 * r2 * r2;
    for (int i = 0; i < 2; ++i) r[i] = f * rad * p[i] - z[i];
    if (!Jc) return;
    const double g = 2 * (k1 + 2 * k2 * r2), off = f * (g * p[0] * p[1]);
    const double D[2][2] = {{f * (rad + g * p[0] * p[0]), off}, {off, f * (rad + g * p[1] * p[1])}};
    for (int i = 0; i < 2; ++i) {                                          // D = d prediction / d p, p = -P_xy / P_z
        const double a[3] = {-D[i][0] * iz, -D[i][1] * iz, -(D[i][0] * p[0] + D[i][1] * p[1]) * iz};
        double *J = Jc + 9 * i;
        chain(a, T, x, J, Jp + 3 * i);
        J[6] = rad * p[i]; J[7] = f * r2 * p[i]; J[8] = f * r2 * r2 * p[i];
    }
}

// The inverse of a symmetric positive definite 3x3 matrix from V = L D L^T. False when a pivot is not positive: V is
// singular to rounding, or holds a NaN.
BA_HD inline bool inverse(const double *V, double *R) {
    const double l1 = V[1] / V[0], l2 = V[2] / V[0], d2 = V[4] - l1 * V[1], e = V[5] - l1 * V[2], l3 = e / d2;
    const double d3 = V[8] - l2 * V[2] - l3 * e;
    if (!(V[0] > 0 && d2 > 0 && d3 > 0)) return false;
    const double m = l1 * l3 - l2, i1 = 1 / V[0], i2 = 1 / d2, i3 = 1 / d3;    // the rows of L^-1: 1; -l1, 1; m, -l3, 1
    R[0] = i1 + l1 * l1 * i2 + m * m * i3;
    R[1] = R[3] = -l1 * i2 - m * l3 * i3;
    R[2] = R[6] = m * i3;
    R[4] = i2 + l3 * l3 * i3;
    R[5] = R[7] = -l3 * i3;
    R[8] = i3;
    return true;
}

// r (m, 2) and, unless Jc is null, Jc (m, 2, 9) and Jp (m, 2, 3) of m observations, each with a pose, a point, a camera (f, k1, k2) and a
// pixel of its own.
inline void bal_blocks(Size m, const double *T, const double *X, const double *c, const double *z, double *r, double *Jc, double *Jp) {
    for (Size k = 0; k < m; ++k)
        bal_observation(T + 16 * k, X + 3 * k, c + 3 * k, z + 2 * k, r + 2 * k, Jc ? Jc + 18 * k : nullptr,
                        Jc ? Jp + 6 * k : nullptr);
}

// One observation z of point x by the pinhole camera K (3, 3) at pose T: r (d), and unless Jc is null Jc (d, 6), Jp (d, 3). d = 2, or 3 with
// the baseline b, where the third row is the right image's u and is zero for a monocular observation (z[2] NaN).
inline void pinhole_observation(const double *T, const double *x, const double *K, const double *z, std::optional<double> b, double *r,
                                double *Jc, double *Jp) {
    const double fx = K[0], skew = K[1], cx = K[2], fy = K[4], cy = K[5];
    const double base = b.value_or(0.0);
    double P[3];
    to_camera(T, x, P);
    const double y = P[1] / P[2];
    const auto u = [&](double Px) { return fx * (Px / P[2]) + skew * y + cx; };
    // d u / d (camera point), at camera x = Px: the left pixel, and with Px - b the right one
    const auto du = [&](double Px, double *a) {
        a[0] = fx / P[2]; a[1] = skew / P[2]; a[2] = -(fx * (Px / P[2]) + skew * y) / P[2];
    };
    r[0] = u(P[0]) - z[0];
    r[1] = fy * y + cy - z[1];
    if (b) r[2] = std::isnan(z[2]) ? 0.0 : u(P[0] - base) - z[2];               // NaN: no right pixel
    if (!Jc) return;
    double a[3][3] = {{}, {0.0, fy / P[2], -(fy * y) / P[2]}, {}};
    du(P[0], a[0]);
    if (b && !std::isnan(z[2])) du(P[0] - base, a[2]);
    for (Size i = 0; i < (b ? 3 : 2); ++i) chain(a[i], T, x, Jc + i * 6, Jp + i * 3);
}

// r (m, d) and, unless Jc is null, Jc (m, d, 6) and Jp (m, d, 3) of m observations, each with a pose, a point and w pixel values of its own.
inline void pinhole_blocks(Size m, Size d, Size w, const double *T, const double *X, const double *K, const double *z, std::optional<double> b,
                           double *r, double *Jc, double *Jp) {
    for (Size k = 0; k < m; ++k)
        pinhole_observation(T + 16 * k, X + 3 * k, K, z + w * k, b, r + d * k, Jc ? Jc + d * k * 6 : nullptr, Jc ? Jp + d * k * 3 : nullptr);
}

// Runs f(c) with c known to the compiler for the two camera sizes in use (6: a pose, 9: a BAL camera), which lets it
// unroll the inner loops. Any other size takes the general path.
template <class F> inline void with_camera_size(Size c, F f) {
    if (c == 6) f(std::integral_constant<Size, 6>());
    else if (c == 9) f(std::integral_constant<Size, 9>());
    else f(c);
}

// Adds one observation to the normal equations: residual r (d), Jacobians A (d, c) and B (d, 3), all scaled by sw, the
// square root of its weight. Scaling J first, as the NumPy code does, keeps U and V symmetric to the last bit.
// Cam, Pt, Cross: which of (U, gc), (V, gp) and W; the pointers of the others are not read.
template <bool Cam = true, bool Pt = true, bool Cross = true, class N>
inline void accumulate(N c, Size d, double sw, const double *r, const double *A, const double *B, double *a,
                       double *u, double *v, double *w, double *gu, double *gv) {
    for (Size i = 0; i < d; ++i) {                                         // one row of the residual at a time
        const double e = sw * r[i];
        double b[3];
        for (Size x = 0; x < c; ++x) a[x] = sw * A[i * c + x];
        for (Size x = 0; x < 3; ++x) b[x] = sw * B[i * 3 + x];
        for (Size x = 0; x < c; ++x) {
            if constexpr (Cam)
                for (Size y = 0; y < c; ++y) u[x * c + y] += a[x] * a[y];
            if constexpr (Cross)
                for (Size y = 0; y < 3; ++y) w[x * 3 + y] += a[x] * b[y];
            if constexpr (Cam) gu[x] += a[x] * e;
        }
        if constexpr (Pt)
            for (Size x = 0; x < 3; ++x) {
                for (Size y = 0; y < 3; ++y) v[x * 3 + y] += b[x] * b[y];
                gv[x] += b[x] * e;
            }
    }
}

// U, V, W, gc, gp from residuals r (m, d), Jacobians Jc (m, d, cdim), Jp (m, d, 3) and the square roots sw (m,) of the weights.
inline void normal_blocks(Size m, Size d, Size cdim, const double *r, const double *Jc, const double *Jp, const double *sw, const int64_t *cam,
                          const int64_t *pt, double *U, double *V, double *W, double *gc, double *gp) {
    std::vector<double> row(cdim);
    double *a = row.data();
    with_camera_size(cdim, [&](auto c) {
        for (Size k = 0; k < m; ++k)
            accumulate(c, d, sw[k], r + k * d, Jc + k * d * c, Jp + k * d * 3, a, U + cam[k] * c * c, V + pt[k] * 9,
                       W + k * c * 3, gc + cam[k] * c, gp + pt[k] * 3);
    });
}

// The residuals (m, 2) of a BAL problem with cameras T, c and points X, divided by s (m,).
inline void bal_residual(const threads::Team &team, Size m, const double *T, const double *X, const double *c, const double *z, const double *s,
                         const int64_t *cam, const int64_t *pt, double *r) {
    team.chunks(m, 4096, [&](int64_t, int64_t from, int64_t to) {
        for (Size k = from; k < to; ++k) {
            bal_observation(T + 16 * cam[k], X + 3 * pt[k], c + 3 * cam[k], z + 2 * k, r + 2 * k, nullptr, nullptr);
            for (int i = 0; i < 2; ++i) r[2 * k + i] /= s[k];
        }
    });
}

// The residuals (m, d) of a pinhole problem with poses T and points X, divided by s (m,), z (m, w).
inline void pinhole_residual(const threads::Team &team, Size m, Size w, const double *T, const double *X, const double *K, const double *z,
                             std::optional<double> b, const double *s, const int64_t *cam, const int64_t *pt, double *r) {
    const Size d = b ? 3 : 2;
    team.chunks(m, 4096, [&](int64_t, int64_t from, int64_t to) {
        for (Size k = from; k < to; ++k) {
            pinhole_observation(T + 16 * cam[k], X + 3 * pt[k], K, z + w * k, b, r + d * k, nullptr, nullptr);
            for (Size i = 0; i < d; ++i) r[d * k + i] /= s[k];
        }
    });
}

// The observations of each of n cameras or points, those of i being order[start[i]] .. order[start[i + 1] - 1], in the order of
// `from`, or ascending.
inline void group(const int64_t *of, Size m, Size n, std::vector<Size> &start, std::vector<Size> &order, const Size *from = nullptr) {
    start.assign(n + 1, 0);
    order.resize(m);
    for (Size k = 0; k < m; ++k) ++start[of[k] + 1];
    for (Size i = 0; i < n; ++i) start[i + 1] += start[i];
    std::vector<Size> at(start.begin(), start.end());
    for (Size q = 0; q < m; ++q) {
        const Size k = from ? from[q] : q;
        order[at[of[k]]++] = k;
    }
}

// The blocks and normal_blocks in one loop over m observations: observe(k, r, A, B) writes the residual (D) and the Jacobians (D, Cd), (D, 3)
// of observation k, which is scaled by s[k]. u0 (C, Cd, Cd), v0 (P, 3, 3), w0 (m, Cd, 3), gc0 (C, Cd) and gp0 (P, 3) start at zero.
template <int D, int Cd, class Observe>
inline void observed_normal(const threads::Team &team, Size C, Size P, Size m, Observe observe, const double *s, const int64_t *cam,
                            const int64_t *pt, double *u0, double *v0, double *w0, double *gc0, double *gp0) {
    const auto c = std::integral_constant<Size, Cd>();
    if (team.size() == 1) {
        for (Size k = 0; k < m; ++k) {
            const Size i = cam[k], p = pt[k];
            double r[D], A[D * Cd], B[D * 3], a[Cd];
            observe(k, r, A, B);
            accumulate(c, D, s[k], r, A, B, a, u0 + Cd * Cd * i, v0 + 9 * p, w0 + Cd * 3 * k, gc0 + Cd * i, gp0 + 3 * p);
        }
    } else {
        // First r, A, B and W of each observation; then the sums of each camera and of each point, over its observations in
        // their order, so they add the same numbers in the same order as the loop above.
        struct Obs { double r[D], A[D * Cd], B[D * 3]; };
        std::unique_ptr<Obs[]> obs(new Obs[m]);
        team.chunks(m, 1024, [&](int64_t, int64_t from, int64_t to) {
            double a[Cd];
            for (Size k = from; k < to; ++k) {
                Obs &o = obs[k];
                observe(k, o.r, o.A, o.B);
                accumulate<false, false, true>(c, D, s[k], o.r, o.A, o.B, a, nullptr, nullptr, w0 + Cd * 3 * k, nullptr, nullptr);
            }
        });
        std::vector<Size> cstart, corder, pstart, porder;
        group(cam, m, C, cstart, corder);
        group(pt, m, P, pstart, porder);
        team.chunks(C, 1, [&](int64_t i, int64_t, int64_t) {
            double a[Cd], u[Cd * Cd] = {}, g[Cd] = {};     // summed here: neighbouring cameras share cache lines
            for (Size q = cstart[i]; q < cstart[i + 1]; ++q) {
                const Obs &o = obs[corder[q]];
                accumulate<true, false, false>(c, D, s[corder[q]], o.r, o.A, o.B, a, u, nullptr, nullptr, g, nullptr);
            }
            std::copy_n(u, Cd * Cd, u0 + Cd * Cd * i);
            std::copy_n(g, Cd, gc0 + Cd * i);
        });
        team.chunks(P, 256, [&](int64_t, int64_t from, int64_t to) {
            double a[Cd];
            for (Size p = from; p < to; ++p)
                for (Size q = pstart[p]; q < pstart[p + 1]; ++q) {
                    const Obs &o = obs[porder[q]];
                    accumulate<false, true, false>(c, D, s[porder[q]], o.r, o.A, o.B, a, nullptr, v0 + 9 * p, nullptr, nullptr, gp0 + 3 * p);
                }
        });
    }
}

// bal_blocks and normal_blocks of a BAL problem at the state (T, X, c), each observation scaled by s (m,).
inline void bal_normal(const threads::Team &team, Size C, Size P, Size m, const double *T, const double *X, const double *c, const double *z,
                       const double *s, const int64_t *cam, const int64_t *pt, double *u0, double *v0, double *w0, double *gc0, double *gp0) {
    observed_normal<2, 9>(team, C, P, m, [&](Size k, double *r, double *A, double *B) {
        bal_observation(T + 16 * cam[k], X + 3 * pt[k], c + 3 * cam[k], z + 2 * k, r, A, B);
    }, s, cam, pt, u0, v0, w0, gc0, gp0);
}

// pinhole_blocks and normal_blocks of a pinhole problem with poses T and points X, z (m, w). A residual and its Jacobians are divided by
// the pixel sigma s (m,), as BA.blocks does it (r (1 / s), whose last bit can differ from r / s), and then scaled by sw (m,), the square root
// of the observation's weight.
inline void pinhole_normal(const threads::Team &team, Size C, Size P, Size m, Size w, const double *T, const double *X, const double *K,
                           const double *z, std::optional<double> b, const double *s, const double *sw, const int64_t *cam, const int64_t *pt,
                           double *u0, double *v0, double *w0, double *gc0, double *gp0) {
    const auto run = [&](auto d) {
        constexpr int D = decltype(d)::value;
        observed_normal<D, 6>(team, C, P, m, [&](Size k, double *r, double *A, double *B) {
            pinhole_observation(T + 16 * cam[k], X + 3 * pt[k], K, z + w * k, b, r, A, B);
            const double by = 1.0 / s[k];
            for (int i = 0; i < D; ++i) r[i] *= by;
            for (int i = 0; i < D * 6; ++i) A[i] *= by;
            for (int i = 0; i < D * 3; ++i) B[i] *= by;
        }, sw, cam, pt, u0, v0, w0, gc0, gp0);
    };
    if (b) run(std::integral_constant<int, 3>());
    else run(std::integral_constant<int, 2>());
}

// R (P, 3, 3): the inverses of the point blocks V. False where one is not positive definite, or holds a NaN.
inline bool inverses(Size P, const double *v, double *r) {
    bool ok = true;
    for (Size p = 0; p < P; ++p) ok &= inverse(v + 9 * p, r + 9 * p);
    return ok;
}

// The observations of each point, in order of camera: those of point p are order[start[p]] .. order[start[p + 1] - 1].
// Two counting sorts, by camera and then by point; the second keeps the order of the first.
inline void by_point(const int64_t *ci, const int64_t *pj, Size m, Size C, Size P, std::vector<Size> &start,
                     std::vector<Size> &order) {
    std::vector<Size> at, cams;
    group(ci, m, C, at, cams);
    group(pj, m, P, start, order, cams.data());
}

// The points' part of the reduced camera matrix, on plain memory: S -= sum over points of (W_k Vi) W_l^T for every pair of
// cameras k <= l that see the point, and b += sum of W_k Vi gp. Only blocks with camera k <= camera l are written (block row
// k of S), wherever the caller keeps them: block (i, j) starts at s0 + offset(i, j), its rows lie stride apart. b0 (C c) is
// filled with -gc by the caller. Observations of the same camera and point are summed first. Any number of threads adds the
// same numbers in the same order.
template <class N, class Offset>
void eliminate(N c, Size C, Size m, Size P, const double *vi0, const double *w0, const double *gp0, const int64_t *cam,
               const int64_t *pt, double *s0, Size stride, Offset offset, double *b0, const threads::Team &team) {
    std::vector<Size> start, order;
    by_point(cam, pt, m, C, P, start, order);
    // The cameras of point p, each once, and their W^T, (3, c) each. Returns how many.
    const auto gather = [&](Size p, Size *seen, double *blocks) {
        Size n = 0;
        for (Size q = start[p]; q < start[p + 1]; ++q) {
            const Size k = order[q];
            if (n == 0 || seen[n - 1] != cam[k]) {
                seen[n] = cam[k];
                std::fill_n(&blocks[n * c * 3], c * 3, 0.0);
                ++n;
            }
            double *wt = &blocks[(n - 1) * c * 3];
            for (Size x = 0; x < c; ++x)
                for (Size j = 0; j < 3; ++j) wt[j * c + x] += w0[(k * c + x) * 3 + j];
        }
        return n;
    };
    // What point p adds to the rows of its k-th camera: to the right-hand side, and to S from that camera on. at: room for n.
    const auto rows = [&](Size p, Size k, Size n, const Size *seen, const double *blocks, double *b, Size *at) {
        const double *vi = vi0 + p * 9, *g = gp0 + p * 3, *wk = &blocks[k * c * 3];
        for (Size l = k; l < n; ++l) at[l] = offset(seen[k], seen[l]);
        for (Size x = 0; x < c; ++x) {
            double y[3];                                           // row x of W_k Vi
            for (Size j = 0; j < 3; ++j) y[j] = wk[x] * vi[j] + wk[c + x] * vi[3 + j] + wk[2 * c + x] * vi[6 + j];
            b[x] += y[0] * g[0] + y[1] * g[1] + y[2] * g[2];
            for (Size l = k; l < n; ++l) {
                const double *wl = &blocks[l * c * 3];
                double *s = s0 + at[l] + x * stride;
                for (Size z = 0; z < c; ++z) s[z] -= y[0] * wl[z] + y[1] * wl[c + z] + y[2] * wl[2 * c + z];
            }
        }
    };
    Size widest = 0;
    for (Size p = 0; p < P; ++p) widest = std::max(widest, start[p + 1] - start[p]);
    if (team.size() == 1) {
        std::vector<Size> seen(widest), at(widest);
        std::vector<double> blocks(widest * c * 3);
        for (Size p = 0; p < P; ++p) {
            const Size n = gather(p, seen.data(), blocks.data());
            for (Size k = 0; k < n; ++k) rows(p, k, n, seen.data(), blocks.data(), b0 + seen[k] * c, at.data());
        }
    } else {
        // All points are gathered first. Then each camera adds to its own rows of S, point after point, which is the
        // order of the loop above.
        std::vector<Size> seen(m), count(P);
        std::unique_ptr<double[]> blocks(new double[m * c * 3]);
        team.chunks(P, 256, [&](int64_t, int64_t from, int64_t to) {
            for (Size p = from; p < to; ++p) count[p] = gather(p, seen.data() + start[p], blocks.get() + start[p] * c * 3);
        });
        std::vector<std::vector<std::pair<Size, Size>>> of(C);     // (point, k) of each camera
        for (Size p = 0; p < P; ++p)
            for (Size k = 0; k < count[p]; ++k) of[seen[start[p] + k]].push_back({p, k});
        team.chunks(C, 1, [&](int64_t i, int64_t, int64_t) {
            std::vector<double> b(b0 + i * c, b0 + (i + 1) * c);       // apart: neighbouring cameras share cache lines
            std::vector<Size> at(widest);
            for (const auto &[p, k] : of[i])
                rows(p, k, count[p], seen.data() + start[p], blocks.get() + start[p] * c * 3, b.data(), at.data());
            std::copy_n(b.data(), c, b0 + i * c);
        });
    }
}

// s0 (C cdim square) = u0 - sum over points of (W_k Vi) W_l^T for every pair of cameras k, l that see the point, symmetric, and b0 the
// right-hand side -gc0 + sum of W_k Vi gp0. Only the upper triangle is accumulated, the one that a Cholesky factorisation reads; the lower
// one is its copy.
inline void schur(const threads::Team &team, Size C, Size cdim, Size m, Size P, const double *u0, const double *vi0, const double *w0,
                  const double *gc0, const double *gp0, const int64_t *cam, const int64_t *pt, double *s0, double *b0) {
    const Size N = C * cdim;
    with_camera_size(cdim, [&](auto c) {
        for (Size i = 0; i < C; ++i)
            for (Size x = 0; x < c; ++x) {
                b0[i * c + x] = -gc0[i * c + x];
                for (Size y = 0; y < c; ++y) s0[(i * c + x) * N + i * c + y] = u0[(i * c + x) * c + y];
            }
        eliminate(c, C, m, P, vi0, w0, gp0, cam, pt, s0, N, [&](Size i, Size j) { return i * c * N + j * c; }, b0, team);
    });
    for (Size i = 0; i < N; ++i)
        for (Size j = 0; j < i; ++j) s0[i * N + j] = s0[j * N + i];
}

// The block of camera j in block row i of the pattern (ptr, cols), cols ascending within a row. Raises where there is none.
inline Size block_of(const int64_t *ptr, const int64_t *cols, Size i, Size j) {
    const int64_t *end = cols + ptr[i + 1], *at = std::lower_bound(cols + ptr[i], end, int64_t(j));
    if (at == end || *at != j) throw std::invalid_argument("slamfoundry._native.ba: a block that is needed is not in the pattern");
    return at - cols;
}

// schur with s0 kept as the blocks (K, cdim, cdim) of its upper triangle: block row i holds those of the cameras
// cols[ptr[i] .. ptr[i + 1]], i among them and ascending. A block that is needed and not there throws std::invalid_argument.
inline void schur_blocks(const threads::Team &team, Size C, Size cdim, Size m, Size P, const double *u0, const double *vi0, const double *w0,
                         const double *gc0, const double *gp0, const int64_t *cam, const int64_t *pt, const int64_t *p0, const int64_t *j0,
                         double *s0, double *b0) {
    with_camera_size(cdim, [&](auto c) {
        for (Size i = 0; i < C; ++i) {
            for (Size x = 0; x < c; ++x) b0[i * c + x] = -gc0[i * c + x];
            std::copy_n(u0 + i * c * c, c * c, s0 + block_of(p0, j0, i, i) * c * c);
        }
        eliminate(c, C, m, P, vi0, w0, gp0, cam, pt, s0, c,
                  [&](Size i, Size j) { return block_of(p0, j0, i, j) * c * c; }, b0, team);
    });
}

// The step of each point given the step dc0 (C cdim) of the cameras: out (3 P) = Vi (-gp - sum of W_k^T dc).
inline void back_substitute(Size cdim, Size m, Size P, const double *vi0, const double *w0, const double *gp0, const double *dc0,
                            const int64_t *cam, const int64_t *pt, double *out) {
    for (Size i = 0; i < 3 * P; ++i) out[i] = -gp0[i];
    with_camera_size(cdim, [&](auto c) {
        for (Size k = 0; k < m; ++k)
            for (Size x = 0; x < c; ++x)
                for (Size j = 0; j < 3; ++j) out[pt[k] * 3 + j] -= w0[(k * c + x) * 3 + j] * dc0[cam[k] * c + x];
    });
    for (Size p = 0; p < P; ++p) {
        const double *vi = vi0 + p * 9;
        double *x = out + p * 3;
        const double b[3] = {x[0], x[1], x[2]};
        for (Size i = 0; i < 3; ++i) x[i] = vi[3 * i] * b[0] + vi[3 * i + 1] * b[1] + vi[3 * i + 2] * b[2];
    }
}

// What the two forms of the unformed S, the processor's below and the card's in ba_cuda.cu, do in the same code.

// The Cholesky factor of a point's V^-1 (9): l00, l10, l11, l20, l21, l22. False where it is not positive definite.
inline bool point_cholesky(const double *v, double *l) {
    l[0] = std::sqrt(v[0]), l[1] = v[3] / l[0], l[3] = v[6] / l[0];
    l[2] = std::sqrt(v[4] - l[1] * l[1]), l[4] = (v[7] - l[3] * l[1]) / l[2];
    l[5] = std::sqrt(v[8] - l[3] * l[3] - l[4] * l[4]);
    return std::isfinite(l[0] + l[1] + l[2] + l[3] + l[4] + l[5]) && l[0] > 0 && l[2] > 0 && l[5] > 0;
}

// d (c, c), the lower triangle of a camera's block of S, becomes its Cholesky factor, a held coordinate 1. False where it is not positive
// definite.
inline bool camera_cholesky(Size c, double *d, const bool *free) {
    bool good = true;
    for (Size a = 0; a < c; ++a) {
        for (Size b = 0; b <= a; ++b) {
            double x = free[a] && free[b] ? d[a * c + b] : double(a == b);
            for (Size j = 0; j < b; ++j) x -= d[a * c + j] * d[b * c + j];
            if (a == b && !(x > 0 && std::isfinite(x))) good = false;
            d[a * c + b] = a == b ? std::sqrt(x) : x / d[b * c + b];
        }
    }
    return good;
}

// How conjugate gradients ended: the products with S, the first and last squared residual, and whether S was seen not to be positive definite.
struct Solved { Size products; double first, last; bool indefinite; };

// x (C c) with S x = b by conjugate gradients, to eta times the first residual, both measured with the preconditioner, or after `most`
// products. D (C, c, c) holds the factors of camera_cholesky, product(p, q) sets q = S p. indefinite: x is of no use.
template <class Product>
inline Solved conjugate_gradients(Size C, Size c, const double *D, const bool *free, const double *b, double eta, Size most, double *x,
                                  Product product) {
    const Size n = C * c;
    std::vector<double> r(n), z(n), p(n), q(n);
    const auto precondition = [&] {                                       // z = M^-1 r
        for (Size i = 0; i < C; ++i) {
            const double *d = D + i * c * c;
            const double *u = r.data() + i * c;
            double *y = z.data() + i * c;
            for (Size a = 0; a < c; ++a) {
                y[a] = u[a];
                for (Size b = 0; b < a; ++b) y[a] -= d[a * c + b] * y[b];
                y[a] /= d[a * c + a];
            }
            for (Size a = c; a-- > 0;) {
                for (Size b = a + 1; b < c; ++b) y[a] -= d[b * c + a] * y[b];
                y[a] /= d[a * c + a];
            }
        }
    };
    const auto dot = [](const std::vector<double> &a, const std::vector<double> &b) {
        double s = 0.0;
        for (size_t k = 0; k < a.size(); ++k) s += a[k] * b[k];
        return s;
    };
    for (Size a = 0; a < n; ++a) x[a] = 0.0, r[a] = free[a] ? b[a] : 0.0;
    precondition();
    p = z;
    double rz = dot(r, z);
    Solved end{0, rz, rz, false};
    while (rz > eta * eta * end.first && end.products < most) {
        product(p.data(), q.data());
        const double curve = dot(p, q);
        if (!(curve > 0)) { end.indefinite = true; break; }
        const double step = rz / curve;
        for (Size a = 0; a < n; ++a) x[a] += step * p[a], r[a] -= step * q[a];
        precondition();
        const double old = rz;
        rz = dot(r, z);
        for (Size a = 0; a < n; ++a) p[a] = z[a] + rz / old * p[a];
        ++end.products;
    }
    end.last = rz;
    return end;
}

// The reduced camera matrix S = U - W V^-1 W^T without forming it, for conjugate gradients (Agarwal, Snavely, Seitz, Szeliski, "Bundle
// adjustment in the large", ECCV 2010). With V^-1 = L L^T and F = W L of each observation, S p = U p - F (F^T p). Coordinates of the cameras
// that are not free are held: their rows and columns are zero. The preconditioner is the Cholesky factor of each camera's block U - sum F F^T.
// Made once for the observations (cam, pt), which are grouped here and not read again; factor fills it for one U, V^-1 and W, as often as
// wanted, in the same memory. Kept between the solves: F (m, c, 3), in the order of the cameras. Any number of threads adds the same numbers
// in the same order.
class Unformed {
  public:
    static constexpr const char *module = "slamfoundry._native.ba";

    Unformed(Size C, Size c, Size m, Size P, const int64_t *cam, const int64_t *pt)
        : C(C), c(c), P(P), F(m * c * 3), to(m), D(C * c * c), L(P * 6) {
        group(cam, m, C, first, order);
        for (Size q = 0; q < m; ++q) to[q] = pt[order[q]];
    }

    // False where a block of the points or of the preconditioner is not positive definite: solve is then of no use. U and free are the
    // caller's and have to stay until the next call.
    bool factor(const threads::Team &team, const double *U, const double *Vi, const double *W, const bool *free) {
        this->U = U, this->free = free;
        std::atomic<bool> good{true};
        team.chunks(P, 256, [&](int64_t, int64_t from, int64_t until) {
            for (Size p = from; p < until; ++p) {
                if (!point_cholesky(Vi + 9 * p, &L[6 * p])) good = false;
            }
        });
        team.chunks(C, 1, [&](int64_t i, int64_t, int64_t) {
            double *d = &D[i * c * c];
            std::copy_n(U + i * c * c, c * c, d);
            for (Size q = first[i]; q < first[i + 1]; ++q) {
                const double *w = W + order[q] * c * 3, *l = &L[6 * to[q]];
                double *f = &F[q * c * 3];
                for (Size a = 0; a < c; ++a) {
                    f[3 * a] = w[3 * a] * l[0] + w[3 * a + 1] * l[1] + w[3 * a + 2] * l[3];
                    f[3 * a + 1] = w[3 * a + 1] * l[2] + w[3 * a + 2] * l[4];
                    f[3 * a + 2] = w[3 * a + 2] * l[5];
                    for (Size b = 0; b <= a; ++b) d[a * c + b] -= f[3 * a] * f[3 * b] + f[3 * a + 1] * f[3 * b + 1] + f[3 * a + 2] * f[3 * b + 2];
                }
            }
            if (!camera_cholesky(c, d, free + i * c)) good = false;
        });
        pointwise = team.size() > 1;                                      // one thread adds to the points camera by camera. Several take a
        if (!pointwise) return good;                                      // point each, and read F fast enough only from a copy in the order
        const Size m = to.size();                                         // of the points
        if (by.empty()) {
            std::vector<Size> start, into, cameras(m);
            group(to.data(), m, P, start, into);
            for (Size i = 0; i < C; ++i) std::fill(cameras.begin() + first[i], cameras.begin() + first[i + 1], i);
            std::vector<Size> of(m);
            for (Size q = 0; q < m; ++q) of[q] = cameras[into[q]];
            G.resize(F.size());
            seen = std::move(start), at = std::move(into), by = std::move(of);       // by last: it says that the three are there
        }
        team.chunks(m, 1024, [&](int64_t, int64_t from, int64_t until) {
            for (Size q = from; q < until; ++q) std::copy_n(&F[at[q] * c * 3], c * 3, &G[q * c * 3]);
        });
        return good;
    }

    // b (C c) = -gc + W V^-1 gp, the right-hand side of the reduced system
    void rhs(const threads::Team &team, const double *gc, const double *gp, double *b) const {
        team.chunks(C, 1, [&](int64_t i, int64_t, int64_t) {
            double s[16];
            for (Size a = 0; a < c; ++a) s[a] = -gc[i * c + a];
            for (Size k = first[i]; k < first[i + 1]; ++k) {
                const double *f = &F[k * c * 3], *l = &L[6 * to[k]], *g = gp + 3 * to[k];
                const double y[3] = {l[0] * g[0] + l[1] * g[1] + l[3] * g[2], l[2] * g[1] + l[4] * g[2], l[5] * g[2]};
                for (Size a = 0; a < c; ++a) s[a] += f[3 * a] * y[0] + f[3 * a + 1] * y[1] + f[3 * a + 2] * y[2];
            }
            std::copy_n(s, c, b + i * c);
        });
    }

    // conjugate_gradients on the last factor
    Solved solve(const threads::Team &team, const double *b, double eta, Size most, double *x) const {
        std::vector<double> t(3 * P);
        return conjugate_gradients(C, c, D.data(), free, b, eta, most, x,
                                   [&](const double *p, double *q) { product(team, p, t.data(), q); });
    }

  private:
    Size C, c, P;
    const double *U = nullptr;
    const bool *free = nullptr;
    std::vector<double> F;
    std::vector<int64_t> to;                                              // the point of each observation, in the order of the cameras
    std::vector<double> D;                                                // the Cholesky factor of each camera's block
    std::vector<double> L;                                                // and of each point's V^-1: l00, l10, l11, l20, l21, l22
    std::vector<double> G;                                                // F again, point by point
    std::vector<Size> first, order;                                       // the observations of each camera
    std::vector<Size> seen, at, by;                                       // of each point, as places in F, and the cameras of its blocks
    bool pointwise = false;                                               // G holds the F of the last factor

    template <class N> void product(N c, const threads::Team &team, const double *p, double *t, double *q) const {
        const auto gather = [&](const double *f, const double *y, double *into) {              // F^T y of one observation
            double s[3] = {into[0], into[1], into[2]};
            for (Size a = 0; a < c; ++a)
                for (int j = 0; j < 3; ++j) s[j] += f[3 * a + j] * y[a];
            for (int j = 0; j < 3; ++j) into[j] = s[j];
        };
        if (pointwise)                                                    // the same numbers in the same order as below
            team.chunks(P, 256, [&](int64_t, int64_t from, int64_t until) {
                for (Size l = from; l < until; ++l) {
                    double s[3] = {};
                    for (Size o = seen[l]; o < seen[l + 1]; ++o) gather(&G[o * c * 3], p + by[o] * c, s);
                    for (int j = 0; j < 3; ++j) t[3 * l + j] = s[j];
                }
            });
        else {
            std::fill_n(t, 3 * P, 0.0);
            for (Size i = 0; i < C; ++i)
                for (Size k = first[i]; k < first[i + 1]; ++k) gather(&F[k * c * 3], p + i * c, t + 3 * to[k]);
        }
        team.chunks(C, 1, [&](int64_t i, int64_t, int64_t) {
            double s[16] = {};
            for (Size a = 0; a < c; ++a)
                for (Size b = 0; b < c; ++b) s[a] += U[(i * c + a) * c + b] * p[i * c + b];
            for (Size k = first[i]; k < first[i + 1]; ++k) {
                const double *f = &F[k * c * 3], *y = t + 3 * to[k];
                for (Size a = 0; a < c; ++a) s[a] -= f[3 * a] * y[0] + f[3 * a + 1] * y[1] + f[3 * a + 2] * y[2];
            }
            for (Size a = 0; a < c; ++a) q[i * c + a] = free[i * c + a] ? s[a] : 0.0;
        });
    }

    void product(const threads::Team &team, const double *p, double *t, double *q) const {
        if (c == 6) product(std::integral_constant<Size, 6>(), team, p, t, q);
        else if (c == 9) product(std::integral_constant<Size, 9>(), team, p, t, q);
        else product<Size>(c, team, p, t, q);
    }
};

}  // namespace ba
