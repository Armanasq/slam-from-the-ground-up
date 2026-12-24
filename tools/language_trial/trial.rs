// bal_blocks and Hamming distances in Rust. The algorithm, step for step, is the one in trial.c, trial.cpp and trial.go.
// The only unsafe code is at the C interface, where a pointer and a length become a slice of fixed-size rows: an index
// into a row is checked by the compiler, so the loops carry no bounds checks.
use std::slice::{from_raw_parts, from_raw_parts_mut};

#[no_mangle]
pub extern "C" fn nothing(_m: i64, _t: *const f64, _x: *const f64, _c: *const f64, _z: *const f64, _r: *mut f64,
                          _jc: *mut f64, _jp: *mut f64) {}

fn blocks(t: &[[[f64; 4]; 4]], x: &[[f64; 3]], c: &[[f64; 3]], z: &[[f64; 2]], r: &mut [[f64; 2]],
          jc: &mut [[[f64; 9]; 2]], jp: &mut [[[f64; 3]; 2]]) {
    let inputs = t.iter().zip(x).zip(c).zip(z);
    let outputs = r.iter_mut().zip(jc).zip(jp);
    for ((((t, x), c), z), ((r, jc), jp)) in inputs.zip(outputs) {
        let ([x, y, w], [f, k1, k2]) = (*x, *c);
        let q = |i: usize| t[i][0] * x + t[i][1] * y + t[i][2] * w + t[i][3];
        let iz = 1.0 / q(2);
        let p = [-q(0) * iz, -q(1) * iz];
        let r2 = p[0] * p[0] + p[1] * p[1];
        let (rad, g) = (1.0 + k1 * r2 + k2 * r2 * r2, 2.0 * (k1 + 2.0 * k2 * r2));
        let off = f * (g * p[0] * p[1]);
        let d = [[f * (rad + g * p[0] * p[0]), off], [off, f * (rad + g * p[1] * p[1])]];
        for i in 0..2 {
            let a = [-d[i][0] * iz, -d[i][1] * iz, -(d[i][0] * p[0] + d[i][1] * p[1]) * iz];
            let b = |j: usize| a[0] * t[0][j] + a[1] * t[1][j] + a[2] * t[2][j];
            let (b0, b1, b2) = (b(0), b(1), b(2));
            r[i] = f * rad * p[i] - z[i];
            jp[i] = [b0, b1, b2];
            jc[i] = [b0, b1, b2, b2 * y - b1 * w, b0 * w - b2 * x, b1 * x - b0 * y, rad * p[i], f * r2 * p[i],
                     f * r2 * r2 * p[i]];
        }
    }
}

/// T (m, 4, 4), X (m, 3), c (m, 3), z (m, 2) -> r (m, 2), Jc (m, 2, 9), Jp (m, 2, 3)
#[no_mangle]
pub unsafe extern "C" fn bal_blocks(m: i64, t: *const f64, x: *const f64, c: *const f64, z: *const f64, r: *mut f64,
                                    jc: *mut f64, jp: *mut f64) {
    let m = m as usize;
    blocks(from_raw_parts(t.cast(), m), from_raw_parts(x.cast(), m), from_raw_parts(c.cast(), m),
           from_raw_parts(z.cast(), m), from_raw_parts_mut(r.cast(), m), from_raw_parts_mut(jc.cast(), m),
           from_raw_parts_mut(jp.cast(), m));
}

#[inline(always)]
fn distances(a: &[[u8; 32]], b: &[[u8; 32]], out: &mut [i32]) {
    let words = |d: &[u8; 32]| -> [u64; 4] {
        std::array::from_fn(|k| u64::from_ne_bytes(d[8 * k..8 * k + 8].try_into().unwrap()))
    };
    for (a, row) in a.iter().zip(out.chunks_exact_mut(b.len())) {
        let x = words(a);
        for (b, o) in b.iter().zip(row) {
            let y = words(b);
            *o = (0..4).map(|k| (x[k] ^ y[k]).count_ones() as i32).sum();
        }
    }
}

#[target_feature(enable = "popcnt")]
fn distances_popcnt(a: &[[u8; 32]], b: &[[u8; 32]], out: &mut [i32]) {
    distances(a, b, out)
}

/// a (n, 32), b (m, 32) -> out (n, m)
#[no_mangle]
pub unsafe extern "C" fn hamming(n: i64, m: i64, a: *const u8, b: *const u8, out: *mut i32) {
    let (n, m) = (n as usize, m as usize);
    if m == 0 { return; }
    let (a, b, out) = (from_raw_parts(a.cast(), n), from_raw_parts(b.cast(), m), from_raw_parts_mut(out, n * m));
    if is_x86_feature_detected!("popcnt") { distances_popcnt(a, b, out) } else { distances(a, b, out) }
}
