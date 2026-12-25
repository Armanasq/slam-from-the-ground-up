// What the C++ kernels (ba.cpp) and the CUDA kernel (ba_cuda.cu) of bundle adjustment share: the checks of their input,
// and the arithmetic of one BAL observation and of one point block.
#pragma once
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Size = py::ssize_t;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Ints = py::array_t<int64_t, py::array::c_style>;       // no forcecast: a float index is refused, not cut

inline void need(const py::array &a, std::initializer_list<Size> shape, const char *name) {
    if (a.ndim() != Size(shape.size()) || !std::equal(shape.begin(), shape.end(), a.shape()))
        throw py::value_error(std::string("slamfoundry._native.ba: wrong shape of ") + name);
}

inline void need_range(const Ints &a, Size n, const char *name) {
    const int64_t *p = a.data();
    for (Size k = 0; k < a.shape(0); ++k)
        if (p[k] < 0 || p[k] >= n)
            throw py::value_error(std::string("slamfoundry._native.ba: index out of range in ") + name);
}

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

// The camera point R x + t. The order of the sum is the one of NumPy's einsum, so that residuals agree to the last bit.
HD inline void to_camera(const double *T, const double *x, double *p) {
    for (int i = 0; i < 3; ++i) p[i] = T[4 * i] * x[0] + T[4 * i + 2] * x[2] + T[4 * i + 1] * x[1] + T[4 * i + 3];
}

// One row of the Jacobians from a, the derivative of that residual by the camera point (eq-pnp-jac): b = a R for the
// point and for rho, and -b x^ = x cross b for theta.
HD inline void chain(const double *a, const double *T, const double *x, double *Jc, double *Jp) {
    double b[3];
    for (int j = 0; j < 3; ++j) b[j] = a[0] * T[j] + a[1] * T[4 + j] + a[2] * T[8 + j];
    for (int j = 0; j < 3; ++j) Jc[j] = Jp[j] = b[j];
    Jc[3] = b[2] * x[1] - b[1] * x[2];
    Jc[4] = b[0] * x[2] - b[2] * x[0];
    Jc[5] = b[1] * x[0] - b[0] * x[1];
}

// One observation z of point x by the BAL camera (T, c): r (2), and unless Jc is null the Jacobians Jc (2, 9), Jp (2, 3).
HD inline void bal_observation(const double *T, const double *x, const double *c, const double *z, double *r, double *Jc,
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
HD inline bool inverse(const double *V, double *R) {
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
