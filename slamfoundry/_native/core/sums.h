// The sums of one Gauss-Newton step of NDT or GICP over pairs of points, without Python: registration.cpp binds them for
// slamfoundry.frontend.registration. The terms of one pair are in registration.h. ../registration.rs repeats the loop, and
// setup.py links it in place of the C++ one for Python where rustc is found (RUST_LOOP); the bits are the same, but for the sign and payload of a NaN.
// Arrays are dense and row by row. A bad index throws std::invalid_argument. A team (../threads.h) is made by one thread at a time
// and gives the same bits with any number of threads. Build with -ffp-contract=off for the bits of Python.
#pragma once
#include "../threads.h"
#include "registration.h"
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace registration {

// Pairs (i, j): residual p_i - mu_j with information M. ndt: M = A_j, weighted by exp(-m/2). Otherwise GICP: M = (A_j + R C_i R^T)^-1.
// H (6 x 6) and g (6) in the order (translation, rotation), with the Jacobian [I, -hat(p)]. Returns 1 if a matrix has no inverse.
#ifdef RUST_LOOP                    // registration.rs: its symbol has no namespace, this declaration names it from inside one
extern "C" int registration_sums(int ndt, int64_t n, const double *P, const double *Mu, const double *A, const double *C, const double *R,
                                 const int64_t *I, const int64_t *J, double *H, double *g, int64_t n_p, int64_t n_mu);
#else
inline int registration_sums(int ndt, int64_t n, const double *P, const double *Mu, const double *A, const double *C, const double *R,
                             const int64_t *I, const int64_t *J, double *H, double *g, int64_t, int64_t) {
  double h[21] = {0}, b[6] = {0};
  for (int64_t k = 0; k < n; k++)
    if (!add_pair(ndt, P + 3 * I[k], Mu + 3 * J[k], A + 9 * J[k], ndt ? nullptr : C + 9 * I[k], R, h, b)) return 1;
  unpack(h, b, H, g);
  return 0;
}
#endif

inline void check_indices(const int64_t *p, int64_t n, int64_t bound, const char *what) {
    for (int64_t k = 0; k < n; ++k)
        if (p[k] < 0 || p[k] >= bound) throw std::invalid_argument(what);
}

// H (6, 6) and g (6) of the pairs (I[k], J[k]), k < n. P (n_p, 3): the moved scan. Mu (n_mu, 3): the means or points of the target,
// A (n_mu, 3, 3): their information (ndt) or covariances (GICP). C (n_p, 3, 3): the covariances of the scan in its own frame, R (3, 3):
// the rotation of the pose; neither is read for ndt. False if a matrix of a pair has no inverse: H and g are then of no use.
inline bool sums(const threads::Team &team, bool ndt, const double *P, int64_t n_p, const double *Mu, int64_t n_mu, const double *A,
                 const double *C, const double *R, const int64_t *I, const int64_t *J, int64_t n, double *H, double *g) {
    check_indices(I, n, n_p, "i: an index outside P");
    check_indices(J, n, n_mu, "j: an index outside Mu");
    std::fill_n(H, 36, 0.0), std::fill_n(g, 6, 0.0);
    constexpr int64_t CHUNK = 1024;
    struct Part { double H[36], g[6]; int bad; };
    std::vector<Part> parts((n + CHUNK - 1) / CHUNK);
    team.chunks(n, CHUNK, [&](int64_t k, int64_t from, int64_t to) {
        Part &s = parts[k];
        s.bad = registration_sums(ndt, to - from, P, Mu, A, C, R, I + from, J + from, s.H, s.g, n_p, n_mu);
    });
    for (const Part &s : parts) {                       // in the order of the pairs
        if (s.bad) return false;
        for (int k = 0; k < 36; ++k) H[k] += s.H[k];
        for (int k = 0; k < 6; ++k) g[k] += s.g[k];
    }
    return true;
}

}  // namespace registration
