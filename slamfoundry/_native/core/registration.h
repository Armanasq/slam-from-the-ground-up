// The terms of one pair in a Gauss-Newton step of NDT or GICP, for sums.h and registration_cuda.cu. ../registration.rs repeats them.
#pragma once
#include <math.h>
#ifdef __CUDACC__
#define PAIR_HD __host__ __device__
#else
#define PAIR_HD
#endif

namespace registration {

// Adds the pair of point p and mean u to h, the upper triangle of H, and b, the gradient. ndt: a is the information of the mean, weighted by
// exp(-m/2). Otherwise GICP: a and c are covariances, and the information is (a + R c R^T)^-1; false if that has no inverse.
PAIR_HD inline bool add_pair(bool ndt, const double *p, const double *u, const double *a, const double *c, const double *R, double *h, double *b) {
  double q0 = p[0] - u[0], q1 = p[1] - u[1], q2 = p[2] - u[2], m[9], w = 1;
  if (ndt) { for (int r = 0; r < 9; r++) m[r] = a[r]; }
  else {
    double t[9], s[9];
    for (int r = 0; r < 3; r++) for (int d = 0; d < 3; d++) t[3*r+d] = R[3*r]*c[d] + R[3*r+1]*c[3+d] + R[3*r+2]*c[6+d];
    for (int r = 0; r < 3; r++) for (int d = 0; d < 3; d++) s[3*r+d] = a[3*r+d] + (t[3*r]*R[3*d] + t[3*r+1]*R[3*d+1] + t[3*r+2]*R[3*d+2]);
    double c0 = s[4]*s[8] - s[5]*s[7], c1 = s[5]*s[6] - s[3]*s[8], c2 = s[3]*s[7] - s[4]*s[6], det = s[0]*c0 + s[1]*c1 + s[2]*c2;
    if (!(det > 0)) return false;
    double v = 1 / det;
    m[0] = c0*v; m[1] = (s[2]*s[7] - s[1]*s[8])*v; m[2] = (s[1]*s[5] - s[2]*s[4])*v;
    m[3] = c1*v; m[4] = (s[0]*s[8] - s[2]*s[6])*v; m[5] = (s[2]*s[3] - s[0]*s[5])*v;
    m[6] = c2*v; m[7] = (s[1]*s[6] - s[0]*s[7])*v; m[8] = (s[0]*s[4] - s[1]*s[3])*v;
  }
  double e0 = m[0]*q0 + m[1]*q1 + m[2]*q2, e1 = m[3]*q0 + m[4]*q1 + m[5]*q2, e2 = m[6]*q0 + m[7]*q1 + m[8]*q2;
  if (ndt) { w = exp(-0.5 * (q0*e0 + q1*e1 + q2*e2)); for (int r = 0; r < 9; r++) m[r] *= w; e0 *= w; e1 *= w; e2 *= w; }
  double x = p[0], y = p[1], z = p[2];
  // N = M [-hat(p)], columns: M (0,-z,y), M (z,0,-x), M (-y,x,0)
  double n00 = m[2]*y - m[1]*z, n01 = m[0]*z - m[2]*x, n02 = m[1]*x - m[0]*y;
  double n10 = m[5]*y - m[4]*z, n11 = m[3]*z - m[5]*x, n12 = m[4]*x - m[3]*y;
  double n20 = m[8]*y - m[7]*z, n21 = m[6]*z - m[8]*x, n22 = m[7]*x - m[6]*y;
  h[0] += m[0]; h[1] += m[1]; h[2] += m[2]; h[3] += n00; h[4] += n01; h[5] += n02;
  h[6] += m[4]; h[7] += m[5]; h[8] += n10; h[9] += n11; h[10] += n12;
  h[11] += m[8]; h[12] += n20; h[13] += n21; h[14] += n22;
  h[15] += y*n20 - z*n10; h[16] += y*n21 - z*n11; h[17] += y*n22 - z*n12;
  h[18] += z*n01 - x*n21; h[19] += z*n02 - x*n22; h[20] += x*n12 - y*n02;
  b[0] += e0; b[1] += e1; b[2] += e2; b[3] += y*e2 - z*e1; b[4] += z*e0 - x*e2; b[5] += x*e1 - y*e0;
  return true;
}

// H (6 x 6) and g (6) from h and b
inline void unpack(const double *h, const double *b, double *H, double *g) {
  for (int r = 0, k = 0; r < 6; r++) for (int d = r; d < 6; d++, k++) H[6*r+d] = H[6*d+r] = h[k];
  for (int r = 0; r < 6; r++) g[r] = b[r];
}

}  // namespace registration
