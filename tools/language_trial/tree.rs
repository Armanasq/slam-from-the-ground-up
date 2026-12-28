// The same as tree.cpp, line by line.
use std::slice::{from_raw_parts as sl, from_raw_parts_mut as slm};
const LEAF: usize = 16; const EXTRA: usize = 2;
#[derive(Clone, Copy)] struct Point { x: [f64; 3], id: i64 }
#[derive(Clone, Copy)] struct Near { d2: f64, p: Point }
#[derive(Clone, Copy)] struct Node { low: f64, high: f64, dim: i32, right: i32, from: i32, to: i32 }
#[derive(Clone, Copy)] struct Anchor { q: [f64; 3], reach: f64, n: usize }
const P0: Point = Point { x: [0.0; 3], id: 0 };
#[inline(always)] fn dist2(a: &[f64; 3], b: &[f64; 3]) -> f64 { let (x, y, z) = (a[0]-b[0], a[1]-b[1], a[2]-b[2]); x*x + y*y + z*z }
struct Best<'a> { near: &'a mut [Near], k: usize, found: usize, r2: f64 }
impl<'a> Best<'a> {
    #[inline(always)] fn offer(&mut self, p: &Point, q: &[f64; 3]) {
        let d2 = dist2(&p.x, q); let k = self.k;
        if !(d2 < self.r2 || (self.found == k && d2 == self.r2 && p.id < self.near[k-1].p.id)) { return; }
        let mut a = if self.found < k { self.found += 1; self.found - 1 } else { k - 1 };
        while a > 0 && (self.near[a-1].d2 > d2 || (self.near[a-1].d2 == d2 && self.near[a-1].p.id > p.id)) { self.near[a] = self.near[a-1]; a -= 1; }
        self.near[a] = Near { d2, p: *p };
        if self.found == k { self.r2 = self.near[k-1].d2; }
    }
}
pub struct Tree { nodes: Vec<Node>, pts: Vec<Point>, lo: [f64; 3], hi: [f64; 3], anchors: Vec<Anchor>, kept: Vec<Point>, m: i64, k: usize, ub: f64 }
fn bounds(pts: &[Point]) -> ([f64; 3], [f64; 3]) {
    let (mut l, mut h) = (pts[0].x, pts[0].x);
    for p in pts { for d in 0..3 { if p.x[d] < l[d] { l[d] = p.x[d]; } if p.x[d] > h[d] { h[d] = p.x[d]; } } }
    (l, h)
}
impl Tree {
    fn make(&mut self, a: usize, b: usize) -> i32 {
        let me = self.nodes.len(); self.nodes.push(Node { low: 0.0, high: 0.0, dim: -1, right: 0, from: a as i32, to: b as i32 });
        if b - a <= LEAF { return me as i32; }
        let (l, h) = bounds(&self.pts[a..b]); let mut d = 0;
        for e in 1..3 { if h[e] - l[e] > h[d] - l[d] { d = e; } }
        if !(h[d] > l[d]) { return me as i32; }
        let half = (b - a) / 2;
        self.pts[a..b].select_nth_unstable_by(half, |p, q| p.x[d].partial_cmp(&q.x[d]).unwrap());
        let m = a + half; let mut low = self.pts[a].x[d]; for p in &self.pts[a..m] { if p.x[d] > low { low = p.x[d]; } }
        self.nodes[me].dim = d as i32; self.nodes[me].low = low; self.nodes[me].high = self.pts[m].x[d];
        self.make(a, m); let r = self.make(m, b); self.nodes[me].right = r;
        me as i32
    }
    fn down(&self, v: usize, s: &mut [f64; 3], q: &[f64; 3], best: &mut Best) {
        let c = self.nodes[v];
        if c.dim < 0 { for p in &self.pts[c.from as usize..c.to as usize] { best.offer(p, q); } return; }
        let d = c.dim as usize; let x = q[d]; let left = x - c.low < c.high - x;
        let g = if left { c.high - x } else { x - c.low }; let g = if g > 0.0 { g * g } else { 0.0 };
        let (near, far) = if left { (v + 1, c.right as usize) } else { (c.right as usize, v + 1) };
        self.down(near, s, q, best);
        let was = s[d]; s[d] = if was > g { was } else { g };
        if s[0] + s[1] + s[2] <= best.r2 { self.down(far, s, q, best); }
        s[d] = was;
    }
    fn nearest(&self, q: &[f64; 3], k: usize, ub: f64, near: &mut [Near]) -> usize {
        let mut best = Best { near, k, found: 0, r2: ub * ub }; if self.pts.is_empty() { return 0; }
        let mut s = [0.0; 3];
        for d in 0..3 { let (g, h) = (self.lo[d] - q[d], q[d] - self.hi[d]); let g = if g > h { g } else { h }; s[d] = if g > 0.0 { g * g } else { 0.0 }; }
        if s[0] + s[1] + s[2] <= best.r2 { self.down(0, &mut s, q, &mut best); }
        best.found
    }
    fn nearest_kept(&mut self, i: usize, q: &[f64; 3], k: usize, ub: f64, near: &mut [Near], wide: &mut [Near]) -> usize {
        let kk = k + EXTRA; let mut a = self.anchors[i]; let moved = dist2(q, &a.q).sqrt(); let mut fresh = false;
        loop {
            let mut best = Best { near: &mut *near, k, found: 0, r2: ub * ub };
            for p in &self.kept[i*kk..i*kk + a.n] { best.offer(p, q); }
            if fresh || best.r2.sqrt() + moved < a.reach * (1.0 - 1e-12) { return best.found; }
            let w = 1.1 * ub;
            a.n = self.nearest(q, kk, w, wide); a.reach = if a.n == kk { wide[kk-1].d2.sqrt() } else { w }; a.q = *q;
            self.anchors[i] = a;
            for j in 0..a.n { self.kept[i*kk + j] = wide[j].p; }
            fresh = true;
        }
    }
}
#[no_mangle] pub unsafe extern "C" fn tree_make(x: *const f64, n: i64) -> *mut Tree {
    let n = n as usize; let x = sl(x, 3 * n);
    let mut t = Tree { nodes: Vec::with_capacity(4 * n / LEAF + 1), pts: (0..n).map(|i| Point { x: [x[3*i], x[3*i+1], x[3*i+2]], id: i as i64 }).collect(),
        lo: [0.0; 3], hi: [0.0; 3], anchors: vec![], kept: vec![], m: -1, k: 0, ub: 0.0 };
    if n > 0 { let (l, h) = bounds(&t.pts); t.lo = l; t.hi = h; t.make(0, n); }
    Box::into_raw(Box::new(t))
}
#[no_mangle] pub unsafe extern "C" fn tree_query(t: *mut Tree, q: *const f64, m: i64, k: i32, ub: f64, d: *mut f64, j: *mut i64) {
    let t = &mut *t; let (mu, k) = (m as usize, k as usize); let kk = k + EXTRA;
    let zero = Near { d2: 0.0, p: P0 }; let (mut near, mut wide) = (vec![zero; k], vec![zero; kk]);
    let same = t.m == m && t.k == k && t.ub == ub && mu * kk <= 1 << 20;
    if !same { t.m = m; t.k = k; t.ub = ub; t.anchors.clear(); }
    else if t.anchors.is_empty() { t.anchors = vec![Anchor { q: [0.0; 3], reach: -1.0, n: 0 }; mu]; t.kept = vec![P0; mu * kk]; }
    let (q, d, j) = (sl(q, 3 * mu), slm(d, mu * k), slm(j, mu * k)); let n = t.pts.len() as i64;
    for i in 0..mu {
        let p = [q[3*i], q[3*i+1], q[3*i+2]];
        let f = if same { t.nearest_kept(i, &p, k, ub, &mut near, &mut wide) } else { t.nearest(&p, k, ub, &mut near) };
        for c in 0..k { let has = c < f; d[i*k + c] = if has { near[c].d2.sqrt() } else { f64::INFINITY }; j[i*k + c] = if has { near[c].p.id } else { n }; }
    }
}
#[no_mangle] pub unsafe extern "C" fn tree_free(t: *mut Tree) { drop(Box::from_raw(t)); }
