// The inner loop of registration.cpp in Rust, line by line the same arithmetic; that file says what it computes and checks the input.
#![allow(non_snake_case)]
use std::slice::from_raw_parts as sl;
#[no_mangle] pub unsafe extern "C" fn registration_sums(ndt: i32, n: i64, P: *const f64, Mu: *const f64, A: *const f64, C: *const f64, R: *const f64,
    I: *const i64, J: *const i64, H: *mut f64, g: *mut f64, np: i64, nm: i64) -> i32 {
  let (n, np, nm) = (n as usize, np as usize, nm as usize);
  let (P, Mu, A, I, J) = (sl(P, 3*np), sl(Mu, 3*nm), sl(A, 9*nm), sl(I, n), sl(J, n));
  let (C, R): (&[f64], &[f64]) = if ndt != 0 { (&[], &[]) } else { (sl(C, 9*np), sl(R, 9)) };
  let (mut h, mut b) = ([0f64; 21], [0f64; 6]);
  for k in 0..n {
    let (i, j) = (I[k] as usize, J[k] as usize);
    let (p, u, a) = (&P[3*i..3*i+3], &Mu[3*j..3*j+3], &A[9*j..9*j+9]);
    let (q0, q1, q2) = (p[0] - u[0], p[1] - u[1], p[2] - u[2]);
    let mut m = [0f64; 9];
    if ndt != 0 { m.copy_from_slice(&a[..9]); } else {
      let c = &C[9 * i..9 * i + 9]; let (mut t, mut s) = ([0f64; 9], [0f64; 9]);
      for r in 0..3 { for d in 0..3 { t[3*r+d] = R[3*r]*c[d] + R[3*r+1]*c[3+d] + R[3*r+2]*c[6+d]; } }
      for r in 0..3 { for d in 0..3 { s[3*r+d] = a[3*r+d] + (t[3*r]*R[3*d] + t[3*r+1]*R[3*d+1] + t[3*r+2]*R[3*d+2]); } }
      let c0 = s[4]*s[8] - s[5]*s[7]; let c1 = s[5]*s[6] - s[3]*s[8]; let c2 = s[3]*s[7] - s[4]*s[6]; let det = s[0]*c0 + s[1]*c1 + s[2]*c2;
      if !(det > 0.0) { return 1; }
      let v = 1.0 / det;
      m[0] = c0*v; m[1] = (s[2]*s[7] - s[1]*s[8])*v; m[2] = (s[1]*s[5] - s[2]*s[4])*v;
      m[3] = c1*v; m[4] = (s[0]*s[8] - s[2]*s[6])*v; m[5] = (s[2]*s[3] - s[0]*s[5])*v;
      m[6] = c2*v; m[7] = (s[1]*s[6] - s[0]*s[7])*v; m[8] = (s[0]*s[4] - s[1]*s[3])*v;
    }
    let (mut e0, mut e1, mut e2) = (m[0]*q0 + m[1]*q1 + m[2]*q2, m[3]*q0 + m[4]*q1 + m[5]*q2, m[6]*q0 + m[7]*q1 + m[8]*q2);
    if ndt != 0 { let w = (-0.5 * (q0*e0 + q1*e1 + q2*e2)).exp(); for r in 0..9 { m[r] *= w; } e0 *= w; e1 *= w; e2 *= w; }
    let (x, y, z) = (p[0], p[1], p[2]);
    let (n00, n01, n02) = (m[2]*y - m[1]*z, m[0]*z - m[2]*x, m[1]*x - m[0]*y);
    let (n10, n11, n12) = (m[5]*y - m[4]*z, m[3]*z - m[5]*x, m[4]*x - m[3]*y);
    let (n20, n21, n22) = (m[8]*y - m[7]*z, m[6]*z - m[8]*x, m[7]*x - m[6]*y);
    h[0] += m[0]; h[1] += m[1]; h[2] += m[2]; h[3] += n00; h[4] += n01; h[5] += n02;
    h[6] += m[4]; h[7] += m[5]; h[8] += n10; h[9] += n11; h[10] += n12;
    h[11] += m[8]; h[12] += n20; h[13] += n21; h[14] += n22;
    h[15] += y*n20 - z*n10; h[16] += y*n21 - z*n11; h[17] += y*n22 - z*n12;
    h[18] += z*n01 - x*n21; h[19] += z*n02 - x*n22; h[20] += x*n12 - y*n02;
    b[0] += e0; b[1] += e1; b[2] += e2; b[3] += y*e2 - z*e1; b[4] += z*e0 - x*e2; b[5] += x*e1 - y*e0;
  }
  let mut k = 0;
  for r in 0..6 { for d in r..6 { *H.add(6*r+d) = h[k]; *H.add(6*d+r) = h[k]; k += 1; } }
  for r in 0..6 { *g.add(r) = b[r]; }
  0
}
