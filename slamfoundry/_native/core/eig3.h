// Eigenvalues and eigenvectors of symmetric 3 x 3 matrices by cyclic Jacobi rotations (Golub and Van Loan, Matrix Computations,
// 8.5), LANES matrices at a time in GCC vector types; one at a time where the compiler has none. Only +, -, *, / and sqrt, each
// rounded correctly, and no fused multiply-add: the bits are the same with and without AVX2.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#if defined(__GNUC__) && defined(__SSE2__)
#include <emmintrin.h>
#endif

#if defined(__GNUC__)
#define EIG3_INLINE inline __attribute__((always_inline))
#else
#define EIG3_INLINE __forceinline
#endif
#if defined(__x86_64__) && defined(__gnu_linux__)          // the clone is chosen when the library is loaded, which needs glibc
#define EIG3_CLONES __attribute__((target_clones("avx2", "default")))
#else
#define EIG3_CLONES
#endif

namespace eig3 {

#if defined(__GNUC__)
typedef double Lanes __attribute__((vector_size(32)));
constexpr int LANES = 4;
#else
typedef double Lanes;
constexpr int LANES = 1;
#endif
constexpr int SWEEPS = 16;                                 // cyclic Jacobi needs 4 to 6 for a 3 x 3 matrix

EIG3_INLINE double &lane(Lanes &x, int k) { return reinterpret_cast<double *>(&x)[k]; }

// Not std::sqrt, which the compiler cannot put into a vector while errno has to be set.
EIG3_INLINE void take_root(Lanes &x) {
#if defined(__GNUC__) && defined(__SSE2__)
    __m128d *half = reinterpret_cast<__m128d *>(&x);
    half[0] = _mm_sqrt_pd(half[0]), half[1] = _mm_sqrt_pd(half[1]);
#else
    for (int k = 0; k < LANES; ++k) lane(x, k) = std::sqrt(lane(x, k));
#endif
}

// One rotation in the plane (p, q) that makes a_pq zero; r is the third axis. An a_pq of at most `small` is dropped: it moves no
// eigenvalue by more than a rounding of the largest entry.
EIG3_INLINE void rotate(Lanes &app, Lanes &aqq, Lanes &apq, Lanes &arp, Lanes &arq, Lanes *vp, Lanes *vq, const Lanes &small) {
    const Lanes zero = Lanes{}, one = zero + 1.0;
    const auto turn = (apq > small) | (apq < -small);
    const Lanes theta = (aqq - app) / (2.0 * (turn ? apq : one));
    Lanes root = theta * theta + 1.0;                       // inf where theta^2 overflows: then t is 0, as it should be
    take_root(root);
    Lanes t = one / ((theta < zero ? -theta : theta) + root);
    t = turn ? (theta < zero ? -t : t) : zero;
    Lanes c = t * t + 1.0;
    take_root(c);
    c = one / c;
    const Lanes s = t * c;
    app -= t * apq, aqq += t * apq, apq = zero;
    const Lanes rp = c * arp - s * arq;
    arq = s * arp + c * arq, arp = rp;
    for (int i = 0; i < 3; ++i) {
        const Lanes x = c * vp[i] - s * vq[i];
        vq[i] = s * vp[i] + c * vq[i], vp[i] = x;
    }
}

// The matrices S (n, 3, 3), n <= LANES, of which the lower triangle is read, as by numpy.linalg.eigh: values w (n, 3) from the
// smallest, unit vectors in the columns of V (n, 3, 3). False if a matrix does not converge, as one with an inf does not.
EIG3_CLONES inline bool solve(const double *S, int n, double *w, double *V) {
    const Lanes zero = Lanes{};
    Lanes a00 = zero, a11 = zero, a22 = zero, a01 = zero, a02 = zero, a12 = zero, v[3][3] = {}, small = zero;
    for (int k = 0; k < LANES; ++k) {
        const double *m = k < n ? S + 9 * k : nullptr;
        if (m) {
            lane(a00, k) = m[0], lane(a11, k) = m[4], lane(a22, k) = m[8];
            lane(a01, k) = m[3], lane(a02, k) = m[6], lane(a12, k) = m[7];
            double top = 0;
            for (int i : {0, 3, 4, 6, 7, 8}) top = std::max(top, std::fabs(m[i]));
            lane(small, k) = top * 0x1p-56;                 // an eighth of the rounding of the largest entry
        }
        for (int i = 0; i < 3; ++i) lane(v[i][i], k) = 1.0;
    }
    bool done = false;
    for (int sweep = 0; sweep < SWEEPS && !done; ++sweep) {
        rotate(a00, a11, a01, a02, a12, v[0], v[1], small);      // v[j] is the j-th column
        rotate(a00, a22, a02, a01, a12, v[0], v[2], small);
        rotate(a11, a22, a12, a01, a02, v[1], v[2], small);
        done = true;
        for (int k = 0; k < n; ++k)
            done &= std::fabs(lane(a01, k)) <= lane(small, k) && std::fabs(lane(a02, k)) <= lane(small, k) && std::fabs(lane(a12, k)) <= lane(small, k);
    }
    for (int k = 0; k < n; ++k) {
        const double d[3] = {lane(a00, k), lane(a11, k), lane(a22, k)};
        int o[3] = {0, 1, 2};
        if (d[o[1]] < d[o[0]]) std::swap(o[0], o[1]);
        if (d[o[2]] < d[o[1]]) std::swap(o[1], o[2]);
        if (d[o[1]] < d[o[0]]) std::swap(o[0], o[1]);
        for (int j = 0; j < 3; ++j) {
            w[3 * k + j] = d[o[j]];
            for (int i = 0; i < 3; ++i) V[9 * k + 3 * i + j] = lane(v[o[j]][i], k);
        }
    }
    return done;
}

}  // namespace eig3
