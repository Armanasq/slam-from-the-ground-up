// The inner loops of bundle adjustment: the residuals and Jacobians of slamfoundry.ba.bal_blocks and pinhole_blocks, the
// normal equations of normal_blocks, both in one loop for a BAL problem, and the elimination of the points with its
// back-substitution, which reduced_camera_matrix, schur_blocks and schur_solve do with sparse matrices. The reduced camera
// matrix is built either dense (schur) or as the blocks of a pattern (schur_blocks), by the same loop (eliminate).
//
// Notation of slamfoundry.ba: observation k is of point pj[k] by camera ci[k]; H = J^T J has blocks U (C, c, c) per camera,
// V (P, 3, 3) per point and W (m, c, 3) per observation; g = J^T r is gc (C, c) and gp (P, 3).
#include "ba.h"
#include "threads.h"
#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <pybind11/stl.h>

static py::array_t<double> zeros(std::vector<Size> shape) {
    py::array_t<double> a(std::move(shape));
    std::fill_n(a.mutable_data(), a.size(), 0.0);
    return a;
}

// Runs f(c) with c known to the compiler for the two camera sizes in use (6: a pose, 9: a BAL camera), which lets it
// unroll the inner loops. Any other size takes the general path.
template <class F> static void with_camera_size(Size c, F f) {
    if (c == 6) f(std::integral_constant<Size, 6>());
    else if (c == 9) f(std::integral_constant<Size, 9>());
    else f(c);
}

// The twin of slamfoundry.ba.bal_blocks: r (m, 2), Jc (m, 2, 9), Jp (m, 2, 3), or r alone without jac.
static py::object bal_blocks(const Doubles &T, const Doubles &X, const Doubles &c, const Doubles &z, bool jac) {
    const Size m = X.ndim() == 2 ? X.shape(0) : 0;
    need(T, {m, 4, 4}, "T"); need(X, {m, 3}, "X"); need(c, {m, 3}, "c"); need(z, {m, 2}, "z");
    const Size n = jac ? m : 0;
    py::array_t<double> r({m, Size(2)}), Jc({n, Size(2), Size(9)}), Jp({n, Size(2), Size(3)});
    const double *T_ = T.data(), *X_ = X.data(), *c_ = c.data(), *z_ = z.data();
    double *r_ = r.mutable_data(), *Jc_ = Jc.mutable_data(), *Jp_ = Jp.mutable_data();
    {
        py::gil_scoped_release nogil;
        for (Size k = 0; k < m; ++k)
            bal_observation(T_ + 16 * k, X_ + 3 * k, c_ + 3 * k, z_ + 2 * k, r_ + 2 * k, jac ? Jc_ + 18 * k : nullptr,
                            Jp_ + 6 * k);
    }
    if (!jac) return r;
    return py::make_tuple(r, Jc, Jp);
}

// The twin of slamfoundry.ba.pinhole_blocks: r (m, d), Jc (m, d, 6), Jp (m, d, 3), or r alone without jac. d = 2, or 3 with
// the baseline b, where the third row is the right image's u and is zero for a monocular observation (z[2] NaN).
static py::object pinhole_blocks(const Doubles &T, const Doubles &X, const Doubles &K, const Doubles &z,
                                 std::optional<double> b, bool jac) {
    const Size m = X.ndim() == 2 ? X.shape(0) : 0, d = b ? 3 : 2, w = z.ndim() == 2 ? z.shape(1) : 0;
    need(T, {m, 4, 4}, "T"); need(X, {m, 3}, "X"); need(K, {3, 3}, "K"); need(z, {m, w}, "z");
    if (w < d) throw py::value_error("slamfoundry._native.ba: wrong shape of z");
    const Size n = jac ? m : 0;
    py::array_t<double> r({m, d}), Jc({n, d, Size(6)}), Jp({n, d, Size(3)});
    const double *T_ = T.data(), *X_ = X.data(), *z_ = z.data();
    double *r_ = r.mutable_data(), *Jc_ = Jc.mutable_data(), *Jp_ = Jp.mutable_data();
    const double fx = K.data()[0], skew = K.data()[1], cx = K.data()[2], fy = K.data()[4], cy = K.data()[5];
    const double base = b.value_or(0.0);
    {
        py::gil_scoped_release nogil;
        for (Size k = 0; k < m; ++k) {
            const double *t = T_ + 16 * k, *x = X_ + 3 * k, *uv = z_ + w * k;
            double P[3], *e = r_ + d * k;
            to_camera(t, x, P);
            const double y = P[1] / P[2];
            const auto u = [&](double Px) { return fx * (Px / P[2]) + skew * y + cx; };
            // d u / d (camera point), at camera x = Px: the left pixel, and with Px - b the right one
            const auto du = [&](double Px, double *a) {
                a[0] = fx / P[2]; a[1] = skew / P[2]; a[2] = -(fx * (Px / P[2]) + skew * y) / P[2];
            };
            e[0] = u(P[0]) - uv[0];
            e[1] = fy * y + cy - uv[1];
            if (b) e[2] = std::isnan(uv[2]) ? 0.0 : u(P[0] - base) - uv[2];         // NaN: no right pixel
            if (!jac) continue;
            double a[3][3] = {{}, {0.0, fy / P[2], -(fy * y) / P[2]}, {}};
            du(P[0], a[0]);
            if (b && !std::isnan(uv[2])) du(P[0] - base, a[2]);
            for (Size i = 0; i < d; ++i) chain(a[i], t, x, Jc_ + (d * k + i) * 6, Jp_ + (d * k + i) * 3);
        }
    }
    if (!jac) return r;
    return py::make_tuple(r, Jc, Jp);
}

// Adds one observation to the normal equations: residual r (d), Jacobians A (d, c) and B (d, 3), all scaled by sw, the
// square root of its weight. Scaling J first, as the NumPy code does, keeps U and V symmetric to the last bit.
// Cam, Pt, Cross: which of (U, gc), (V, gp) and W; the pointers of the others are not read.
template <bool Cam = true, bool Pt = true, bool Cross = true, class N>
static inline void accumulate(N c, Size d, double sw, const double *r, const double *A, const double *B, double *a,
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

// U, V, W, gc, gp from residuals r (m, d) and Jacobians Jc (m, d, c), Jp (m, d, 3), and the square roots sw (m,) of the
// weights.
static py::tuple normal_blocks(const Doubles &r, const Doubles &Jc, const Doubles &Jp, const Doubles &sw,
                               const Ints &ci, const Ints &pj, Size C, Size P) {
    if (Jc.ndim() != 3 || C < 0 || P < 0) throw py::value_error("slamfoundry._native.ba: wrong shape of Jc, C or P");
    const Size m = Jc.shape(0), d = Jc.shape(1), cdim = Jc.shape(2);
    need(r, {m, d}, "r"); need(Jp, {m, d, 3}, "Jp"); need(sw, {m}, "sw"); need(ci, {m}, "ci"); need(pj, {m}, "pj");
    need_range(ci, C, "ci"); need_range(pj, P, "pj");
    auto U = zeros({C, cdim, cdim}), V = zeros({P, 3, 3}), W = zeros({m, cdim, 3});
    auto gc = zeros({C, cdim}), gp = zeros({P, 3});
    const double *r_ = r.data(), *A = Jc.data(), *B = Jp.data(), *s = sw.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *u0 = U.mutable_data(), *v0 = V.mutable_data(), *w0 = W.mutable_data(), *gc0 = gc.mutable_data(),
           *gp0 = gp.mutable_data();
    std::vector<double> row(cdim);
    double *a = row.data();
    {
        py::gil_scoped_release nogil;
        with_camera_size(cdim, [&](auto c) {
            for (Size k = 0; k < m; ++k)
                accumulate(c, d, s[k], r_ + k * d, A + k * d * c, B + k * d * 3, a, u0 + cam[k] * c * c, v0 + pt[k] * 9,
                           w0 + k * c * 3, gc0 + cam[k] * c, gp0 + pt[k] * 3);
        });
    }
    return py::make_tuple(U, V, W, gc, gp);
}

static void check_state(const Doubles &T, const Doubles &X, const Doubles &c, const Doubles &z, const Doubles &w,
                        const Ints &ci, const Ints &pj) {
    if (T.ndim() != 3 || X.ndim() != 2 || z.ndim() != 2) throw py::value_error("slamfoundry._native.ba: wrong shape of T, X or z");
    const Size C = T.shape(0), P = X.shape(0), m = z.shape(0);
    need(T, {C, 4, 4}, "T"); need(X, {P, 3}, "X"); need(c, {C, 3}, "c"); need(z, {m, 2}, "z"); need(w, {m}, "w or s");
    need(ci, {m}, "ci"); need(pj, {m}, "pj"); need_range(ci, C, "ci"); need_range(pj, P, "pj");
}

// The residuals (m, 2) of a BAL problem, divided by s: BA.residual without an array of poses per observation.
static py::array_t<double> bal_residual(const Doubles &T, const Doubles &X, const Doubles &c, const Doubles &z,
                                        const Doubles &s, const Ints &ci, const Ints &pj) {
    check_state(T, X, c, z, s, ci, pj);
    const Size m = z.shape(0);
    py::array_t<double> r({m, Size(2)});
    const double *T_ = T.data(), *X_ = X.data(), *c_ = c.data(), *z_ = z.data(), *s_ = s.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *r_ = r.mutable_data();
    const threads::Team team;
    py::gil_scoped_release nogil;
    team.chunks(m, 4096, [&](int64_t, int64_t from, int64_t to) {
        for (Size k = from; k < to; ++k) {
            bal_observation(T_ + 16 * cam[k], X_ + 3 * pt[k], c_ + 3 * cam[k], z_ + 2 * k, r_ + 2 * k, nullptr, nullptr);
            for (int i = 0; i < 2; ++i) r_[2 * k + i] /= s_[k];
        }
    });
    return r;
}

// The observations of each of n cameras or points, those of i being order[start[i]] .. order[start[i + 1] - 1], in the order of
// `from`, or ascending.
static void group(const int64_t *of, Size m, Size n, std::vector<Size> &start, std::vector<Size> &order, const Size *from = nullptr) {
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

// bal_blocks and normal_blocks in one loop: U, V, W, gc, gp of a BAL problem at the state (T, X, c), each observation
// scaled by w (m,).
static py::tuple bal_normal(const Doubles &T, const Doubles &X, const Doubles &c, const Doubles &z, const Doubles &w,
                            const Ints &ci, const Ints &pj) {
    check_state(T, X, c, z, w, ci, pj);
    const Size C = T.shape(0), P = X.shape(0), m = z.shape(0), n = 9;
    auto U = zeros({C, n, n}), V = zeros({P, 3, 3}), W = zeros({m, n, 3}), gc = zeros({C, n}), gp = zeros({P, 3});
    const double *T_ = T.data(), *X_ = X.data(), *c_ = c.data(), *z_ = z.data(), *s = w.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *u0 = U.mutable_data(), *v0 = V.mutable_data(), *w0 = W.mutable_data(), *gc0 = gc.mutable_data(),
           *gp0 = gp.mutable_data();
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        const auto nine = std::integral_constant<Size, 9>();
        if (team.size() == 1) {
            for (Size k = 0; k < m; ++k) {
                const Size i = cam[k], p = pt[k];
                double r[2], A[18], B[6], a[9];
                bal_observation(T_ + 16 * i, X_ + 3 * p, c_ + 3 * i, z_ + 2 * k, r, A, B);
                accumulate(nine, 2, s[k], r, A, B, a, u0 + 81 * i, v0 + 9 * p, w0 + 27 * k, gc0 + 9 * i, gp0 + 3 * p);
            }
        } else {
            // First r, A, B and W of each observation; then the sums of each camera and of each point, over its observations in
            // their order, so they add the same numbers in the same order as the loop above.
            struct Obs { double r[2], A[18], B[6]; };
            std::unique_ptr<Obs[]> obs(new Obs[m]);
            team.chunks(m, 1024, [&](int64_t, int64_t from, int64_t to) {
                double a[9];
                for (Size k = from; k < to; ++k) {
                    Obs &o = obs[k];
                    bal_observation(T_ + 16 * cam[k], X_ + 3 * pt[k], c_ + 3 * cam[k], z_ + 2 * k, o.r, o.A, o.B);
                    accumulate<false, false, true>(nine, 2, s[k], o.r, o.A, o.B, a, nullptr, nullptr, w0 + 27 * k, nullptr, nullptr);
                }
            });
            std::vector<Size> cstart, corder, pstart, porder;
            group(cam, m, C, cstart, corder);
            group(pt, m, P, pstart, porder);
            team.chunks(C, 1, [&](int64_t i, int64_t, int64_t) {
                double a[9], u[81] = {}, g[9] = {};           // summed here: neighbouring cameras share cache lines
                for (Size q = cstart[i]; q < cstart[i + 1]; ++q) {
                    const Obs &o = obs[corder[q]];
                    accumulate<true, false, false>(nine, 2, s[corder[q]], o.r, o.A, o.B, a, u, nullptr, nullptr, g, nullptr);
                }
                std::copy_n(u, 81, u0 + 81 * i);
                std::copy_n(g, 9, gc0 + 9 * i);
            });
            team.chunks(P, 256, [&](int64_t, int64_t from, int64_t to) {
                double a[9];
                for (Size p = from; p < to; ++p)
                    for (Size q = pstart[p]; q < pstart[p + 1]; ++q) {
                        const Obs &o = obs[porder[q]];
                        accumulate<false, true, false>(nine, 2, s[porder[q]], o.r, o.A, o.B, a, nullptr, v0 + 9 * p, nullptr, nullptr, gp0 + 3 * p);
                    }
            });
        }
    }
    return py::make_tuple(U, V, W, gc, gp);
}

// np.linalg.inv for the blocks V (P, 3, 3) of the points, which are symmetric and positive definite.
static py::array_t<double> inverse_blocks(const Doubles &V) {
    const Size P = V.ndim() == 3 ? V.shape(0) : 0;
    need(V, {P, 3, 3}, "V");
    py::array_t<double> R({P, Size(3), Size(3)});
    const double *v = V.data();
    double *r = R.mutable_data();
    bool ok = true;
    {
        py::gil_scoped_release nogil;
        for (Size p = 0; p < P; ++p) ok &= inverse(v + 9 * p, r + 9 * p);
    }
    if (!ok) {
        PyErr_SetString(py::module_::import("numpy.linalg").attr("LinAlgError").ptr(),
                        "a point's block is not positive definite");
        throw py::error_already_set();
    }
    return R;
}

// The observations of each point, in order of camera: those of point p are order[start[p]] .. order[start[p + 1] - 1].
// Two counting sorts, by camera and then by point; the second keeps the order of the first.
static void by_point(const int64_t *ci, const int64_t *pj, Size m, Size C, Size P, std::vector<Size> &start,
                     std::vector<Size> &order) {
    std::vector<Size> at, cams;
    group(ci, m, C, at, cams);
    group(pj, m, P, start, order, cams.data());
}

static Size check_schur(const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj, const Doubles &gp, Size C) {
    if (W.ndim() != 3 || Vi.ndim() != 3) throw py::value_error("slamfoundry._native.ba: wrong shape of W or Vi");
    const Size m = W.shape(0), P = Vi.shape(0);
    need(W, {m, W.shape(1), 3}, "W"); need(Vi, {P, 3, 3}, "Vi"); need(ci, {m}, "ci"); need(pj, {m}, "pj");
    need(gp, {P, 3}, "gp"); need_range(ci, C, "ci"); need_range(pj, P, "pj");
    return W.shape(1);
}

// The points' part of the reduced camera matrix, on plain memory: S -= sum over points of (W_k Vi) W_l^T for every pair of
// cameras k <= l that see the point, and b += sum of W_k Vi gp. Only blocks with camera k <= camera l are written (block row
// k of S), wherever the caller keeps them: block (i, j) starts at s0 + offset(i, j), its rows lie stride apart. b0 (C c) is
// filled with -gc by the caller. Observations of the same camera and point are summed first. Any number of threads adds the
// same numbers in the same order.
template <class N, class Offset>
static void eliminate(N c, Size C, Size m, Size P, const double *vi0, const double *w0, const double *gp0, const int64_t *cam,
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

// S = U - sum over points of (W_k Vi) W_l^T for every pair of cameras k, l that see the point (C c square, symmetric),
// and the right-hand side -gc + sum of W_k Vi gp.
// Only the upper triangle is accumulated, the one that scipy's cho_factor reads; the lower one is its copy.
static py::tuple schur(const Doubles &U, const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj,
                       const Doubles &gc, const Doubles &gp) {
    if (U.ndim() != 3) throw py::value_error("slamfoundry._native.ba: wrong shape of U");
    const Size C = U.shape(0), cdim = check_schur(Vi, W, ci, pj, gp, C), m = W.shape(0), P = Vi.shape(0), N = C * cdim;
    need(U, {C, cdim, cdim}, "U"); need(gc, {C, cdim}, "gc");
    auto S = zeros({N, N}), rhs = zeros({N});
    const double *u0 = U.data(), *vi0 = Vi.data(), *w0 = W.data(), *gc0 = gc.data(), *gp0 = gp.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *s0 = S.mutable_data(), *b0 = rhs.mutable_data();
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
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
    return py::make_tuple(S, rhs);
}

// The block of camera j in block row i of the pattern (ptr, cols), cols ascending within a row. Raises where there is none.
static Size block_of(const int64_t *ptr, const int64_t *cols, Size i, Size j) {
    const int64_t *end = cols + ptr[i + 1], *at = std::lower_bound(cols + ptr[i], end, int64_t(j));
    if (at == end || *at != j) throw std::invalid_argument("slamfoundry._native.ba: a block that is needed is not in the pattern");
    return at - cols;
}

// schur with S kept as the blocks of its upper triangle: block row i holds those of the cameras cols[ptr[i] .. ptr[i + 1]],
// i among them and ascending. Returns the blocks (K, c, c) and the right-hand side.
static py::tuple schur_blocks(const Doubles &U, const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj,
                              const Doubles &gc, const Doubles &gp, const Ints &ptr, const Ints &cols) {
    if (U.ndim() != 3) throw py::value_error("slamfoundry._native.ba: wrong shape of U");
    const Size C = U.shape(0), cdim = check_schur(Vi, W, ci, pj, gp, C), m = W.shape(0), P = Vi.shape(0);
    need(U, {C, cdim, cdim}, "U"); need(gc, {C, cdim}, "gc"); need(ptr, {C + 1}, "ptr");
    const Size K = cols.ndim() == 1 ? cols.shape(0) : -1;
    const int64_t *p0 = ptr.data(), *j0 = cols.data();
    if (K < 0 || p0[0] != 0 || p0[C] != K || !std::is_sorted(p0, p0 + C + 1))
        throw py::value_error("slamfoundry._native.ba: ptr does not fit cols");
    auto S = zeros({K, cdim, cdim});
    auto rhs = zeros({C * cdim});
    const double *u0 = U.data(), *vi0 = Vi.data(), *w0 = W.data(), *gc0 = gc.data(), *gp0 = gp.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *s0 = S.mutable_data(), *b0 = rhs.mutable_data();
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        with_camera_size(cdim, [&](auto c) {
            for (Size i = 0; i < C; ++i) {
                for (Size x = 0; x < c; ++x) b0[i * c + x] = -gc0[i * c + x];
                std::copy_n(u0 + i * c * c, c * c, s0 + block_of(p0, j0, i, i) * c * c);
            }
            eliminate(c, C, m, P, vi0, w0, gp0, cam, pt, s0, c,
                      [&](Size i, Size j) { return block_of(p0, j0, i, j) * c * c; }, b0, team);
        });
    }
    return py::make_tuple(S, rhs);
}

// The step of each point given the step dc of the cameras: dp = Vi (-gp - sum of W_k^T dc), stacked (3 P,).
static py::array_t<double> back_substitute(const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj,
                                           const Doubles &gp, const Doubles &dc) {
    if (dc.ndim() != 1 || W.ndim() != 3 || W.shape(1) == 0 || dc.shape(0) % W.shape(1))
        throw py::value_error("slamfoundry._native.ba: wrong shape of dc or W");
    const Size cdim = check_schur(Vi, W, ci, pj, gp, dc.shape(0) / W.shape(1)), m = W.shape(0), P = Vi.shape(0);
    auto dp = zeros({3 * P});
    const double *vi0 = Vi.data(), *w0 = W.data(), *gp0 = gp.data(), *dc0 = dc.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *out = dp.mutable_data();
    {
        py::gil_scoped_release nogil;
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
    return dp;
}

PYBIND11_MODULE(ba, mod) {
    mod.def("bal_blocks", &bal_blocks, py::arg("T"), py::arg("X"), py::arg("c"), py::arg("z"), py::arg("jac"));
    mod.def("pinhole_blocks", &pinhole_blocks, py::arg("T"), py::arg("X"), py::arg("K"), py::arg("z"), py::arg("b"),
            py::arg("jac"));
    mod.def("normal_blocks", &normal_blocks, py::arg("r"), py::arg("Jc"), py::arg("Jp"), py::arg("sw"), py::arg("ci"),
            py::arg("pj"), py::arg("C"), py::arg("P"));
    mod.def("bal_residual", &bal_residual, py::arg("T"), py::arg("X"), py::arg("c"), py::arg("z"), py::arg("s"),
            py::arg("ci"), py::arg("pj"));
    mod.def("bal_normal", &bal_normal, py::arg("T"), py::arg("X"), py::arg("c"), py::arg("z"), py::arg("w"),
            py::arg("ci"), py::arg("pj"));
    mod.def("inverse", &inverse_blocks, py::arg("V"));
    mod.def("schur", &schur, py::arg("U"), py::arg("Vi"), py::arg("W"), py::arg("ci"), py::arg("pj"), py::arg("gc"),
            py::arg("gp"));
    mod.def("schur_blocks", &schur_blocks, py::arg("U"), py::arg("Vi"), py::arg("W"), py::arg("ci"), py::arg("pj"),
            py::arg("gc"), py::arg("gp"), py::arg("ptr"), py::arg("cols"));
    mod.def("back_substitute", &back_substitute, py::arg("Vi"), py::arg("W"), py::arg("ci"), py::arg("pj"),
            py::arg("gp"), py::arg("dc"));
}
