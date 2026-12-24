// The inner loops of bundle adjustment: the normal equations of slamkit.ba.normal_blocks, and the elimination of the
// points with its back-substitution, which slamkit.ba.reduced_camera_matrix and schur_solve do with sparse matrices.
//
// Notation of slamkit.ba: observation k is of point pj[k] by camera ci[k]; H = J^T J has blocks U (C, c, c) per camera,
// V (P, 3, 3) per point and W (m, c, 3) per observation; g = J^T r is gc (C, c) and gp (P, 3).
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Size = py::ssize_t;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Ints = py::array_t<int64_t, py::array::c_style>;       // no forcecast: a float index is refused, not cut

static void need(const py::array &a, std::initializer_list<Size> shape, const char *name) {
    if (a.ndim() != Size(shape.size()) || !std::equal(shape.begin(), shape.end(), a.shape()))
        throw py::value_error(std::string("slamkit._native.ba: wrong shape of ") + name);
}

static void need_range(const Ints &a, Size n, const char *name) {
    const int64_t *p = a.data();
    for (Size k = 0; k < a.shape(0); ++k)
        if (p[k] < 0 || p[k] >= n)
            throw py::value_error(std::string("slamkit._native.ba: index out of range in ") + name);
}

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

// U, V, W, gc, gp from residuals r (m, d) and Jacobians Jc (m, d, c), Jp (m, d, 3), all scaled by sw (m,), the square
// root of each observation's weight. Scaling J first, as the NumPy code does, keeps U and V symmetric to the last bit.
static py::tuple normal_blocks(const Doubles &r, const Doubles &Jc, const Doubles &Jp, const Doubles &sw,
                               const Ints &ci, const Ints &pj, Size C, Size P) {
    if (Jc.ndim() != 3 || C < 0 || P < 0) throw py::value_error("slamkit._native.ba: wrong shape of Jc, C or P");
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
            for (Size k = 0; k < m; ++k) {
                double *u = u0 + cam[k] * c * c, *v = v0 + pt[k] * 9, *w = w0 + k * c * 3;
                double *gu = gc0 + cam[k] * c, *gv = gp0 + pt[k] * 3;
                for (Size i = 0; i < d; ++i) {                         // one row of the residual at a time
                    const double e = s[k] * r_[k * d + i];
                    double b[3];
                    for (Size x = 0; x < c; ++x) a[x] = s[k] * A[(k * d + i) * c + x];
                    for (Size x = 0; x < 3; ++x) b[x] = s[k] * B[(k * d + i) * 3 + x];
                    for (Size x = 0; x < c; ++x) {
                        for (Size y = 0; y < c; ++y) u[x * c + y] += a[x] * a[y];
                        for (Size y = 0; y < 3; ++y) w[x * 3 + y] += a[x] * b[y];
                        gu[x] += a[x] * e;
                    }
                    for (Size x = 0; x < 3; ++x) {
                        for (Size y = 0; y < 3; ++y) v[x * 3 + y] += b[x] * b[y];
                        gv[x] += b[x] * e;
                    }
                }
            }
        });
    }
    return py::make_tuple(U, V, W, gc, gp);
}

// The observations of each point, in order of camera: those of point p are order[start[p]] .. order[start[p + 1] - 1].
// Two counting sorts, by camera and then by point; the second keeps the order of the first.
static void by_point(const int64_t *ci, const int64_t *pj, Size m, Size C, Size P, std::vector<Size> &start,
                     std::vector<Size> &order) {
    std::vector<Size> at(C + 1, 0), cams(m);
    for (Size k = 0; k < m; ++k) ++at[ci[k] + 1];
    for (Size i = 0; i < C; ++i) at[i + 1] += at[i];
    for (Size k = 0; k < m; ++k) cams[at[ci[k]]++] = k;
    start.assign(P + 1, 0);
    order.resize(m);
    for (Size k = 0; k < m; ++k) ++start[pj[k] + 1];
    for (Size p = 0; p < P; ++p) start[p + 1] += start[p];
    at.assign(start.begin(), start.end());
    for (Size k : cams) order[at[pj[k]]++] = k;
}

static Size check_schur(const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj, const Doubles &gp, Size C) {
    if (W.ndim() != 3 || Vi.ndim() != 3) throw py::value_error("slamkit._native.ba: wrong shape of W or Vi");
    const Size m = W.shape(0), P = Vi.shape(0);
    need(W, {m, W.shape(1), 3}, "W"); need(Vi, {P, 3, 3}, "Vi"); need(ci, {m}, "ci"); need(pj, {m}, "pj");
    need(gp, {P, 3}, "gp"); need_range(ci, C, "ci"); need_range(pj, P, "pj");
    return W.shape(1);
}

// S = U - sum over points of (W_k Vi) W_l^T for every pair of cameras k, l that see the point (C c square, symmetric),
// and the right-hand side -gc + sum of W_k Vi gp. Observations of the same camera and point are summed first.
// Only the upper triangle is accumulated, the one that scipy's cho_factor reads; the lower one is its copy.
static py::tuple schur(const Doubles &U, const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj,
                       const Doubles &gc, const Doubles &gp) {
    if (U.ndim() != 3) throw py::value_error("slamkit._native.ba: wrong shape of U");
    const Size C = U.shape(0), cdim = check_schur(Vi, W, ci, pj, gp, C), m = W.shape(0), P = Vi.shape(0), N = C * cdim;
    need(U, {C, cdim, cdim}, "U"); need(gc, {C, cdim}, "gc");
    auto S = zeros({N, N}), rhs = zeros({N});
    const double *u0 = U.data(), *vi0 = Vi.data(), *w0 = W.data(), *gc0 = gc.data(), *gp0 = gp.data();
    const int64_t *cam = ci.data(), *pt = pj.data();
    double *s0 = S.mutable_data(), *b0 = rhs.mutable_data();
    {
        py::gil_scoped_release nogil;
        std::vector<Size> start, order;
        by_point(cam, pt, m, C, P, start, order);
        Size widest = 0;
        for (Size p = 0; p < P; ++p) widest = std::max(widest, start[p + 1] - start[p]);
        std::vector<Size> seen(widest);                                    // the cameras of one point, each once
        std::vector<double> blocks(widest * cdim * 3);                     // their W^T, (3, c) each
        with_camera_size(cdim, [&](auto c) {
            for (Size i = 0; i < C; ++i)
                for (Size x = 0; x < c; ++x) {
                    b0[i * c + x] = -gc0[i * c + x];
                    for (Size y = 0; y < c; ++y) s0[(i * c + x) * N + i * c + y] = u0[(i * c + x) * c + y];
                }
            for (Size p = 0; p < P; ++p) {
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
                const double *vi = vi0 + p * 9, *g = gp0 + p * 3;
                for (Size k = 0; k < n; ++k) {
                    const double *wk = &blocks[k * c * 3];
                    for (Size x = 0; x < c; ++x) {
                        double y[3];                                       // row x of W_k Vi
                        for (Size j = 0; j < 3; ++j)
                            y[j] = wk[x] * vi[j] + wk[c + x] * vi[3 + j] + wk[2 * c + x] * vi[6 + j];
                        b0[seen[k] * c + x] += y[0] * g[0] + y[1] * g[1] + y[2] * g[2];
                        double *row = s0 + (seen[k] * c + x) * N;
                        for (Size l = k; l < n; ++l) {
                            const double *wl = &blocks[l * c * 3];
                            double *s = row + seen[l] * c;
                            for (Size z = 0; z < c; ++z)
                                s[z] -= y[0] * wl[z] + y[1] * wl[c + z] + y[2] * wl[2 * c + z];
                        }
                    }
                }
            }
        });
        for (Size i = 0; i < N; ++i)
            for (Size j = 0; j < i; ++j) s0[i * N + j] = s0[j * N + i];
    }
    return py::make_tuple(S, rhs);
}

// The step of each point given the step dc of the cameras: dp = Vi (-gp - sum of W_k^T dc), stacked (3 P,).
static py::array_t<double> back_substitute(const Doubles &Vi, const Doubles &W, const Ints &ci, const Ints &pj,
                                           const Doubles &gp, const Doubles &dc) {
    if (dc.ndim() != 1 || W.ndim() != 3 || W.shape(1) == 0 || dc.shape(0) % W.shape(1))
        throw py::value_error("slamkit._native.ba: wrong shape of dc or W");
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
    mod.def("normal_blocks", &normal_blocks, py::arg("r"), py::arg("Jc"), py::arg("Jp"), py::arg("sw"), py::arg("ci"),
            py::arg("pj"), py::arg("C"), py::arg("P"));
    mod.def("schur", &schur, py::arg("U"), py::arg("Vi"), py::arg("W"), py::arg("ci"), py::arg("pj"), py::arg("gc"),
            py::arg("gp"));
    mod.def("back_substitute", &back_substitute, py::arg("Vi"), py::arg("W"), py::arg("ci"), py::arg("pj"),
            py::arg("gp"), py::arg("dc"));
}
