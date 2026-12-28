// Exact k nearest neighbours in a k-d tree, with candidates kept between calls: slamfoundry/_native/tree.cpp with a C interface, written so that tree.rs and
// tree.go can follow it line by line.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
constexpr int LEAF = 16, EXTRA = 2;
struct Point { double x[3]; int64_t id; };
struct Near { double d2; Point p; };
static inline double dist2(const double *a, const double *b) { double x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2]; return x*x + y*y + z*z; }
struct Best {
  Near *near; int k, found; double r2;
  inline void offer(const Point &p, const double *q) {
    double d2 = dist2(p.x, q);
    if (!(d2 < r2 || (found == k && d2 == r2 && p.id < near[k-1].p.id))) return;
    int a = found < k ? found++ : k - 1;
    for (; a > 0 && (near[a-1].d2 > d2 || (near[a-1].d2 == d2 && near[a-1].p.id > p.id)); --a) near[a] = near[a-1];
    near[a] = {d2, p};
    if (found == k) r2 = near[k-1].d2;
  }
};
struct Node { double low, high; int32_t dim, right, from, to; };
struct Anchor { double q[3], reach; int64_t n; };
struct Tree {
  std::vector<Node> nodes; std::vector<Point> pts; double lo[3], hi[3];
  std::vector<Anchor> anchors; std::vector<Point> kept; int64_t m_ = -1; int k_ = 0; double ub_ = 0;
  void box(int32_t a, int32_t b, double *l, double *h) const {
    for (int d = 0; d < 3; d++) l[d] = h[d] = pts[a].x[d];
    for (int32_t i = a + 1; i < b; i++) for (int d = 0; d < 3; d++) { l[d] = std::min(l[d], pts[i].x[d]); h[d] = std::max(h[d], pts[i].x[d]); }
  }
  int32_t make(int32_t a, int32_t b) {
    int32_t me = nodes.size(); nodes.push_back({0, 0, -1, 0, a, b});
    if (b - a <= LEAF) return me;
    double l[3], h[3]; box(a, b, l, h); int d = 0;
    for (int e = 1; e < 3; e++) if (h[e] - l[e] > h[d] - l[d]) d = e;
    if (!(h[d] > l[d])) return me;
    int32_t m = a + (b - a) / 2;
    std::nth_element(pts.begin() + a, pts.begin() + m, pts.begin() + b, [d](const Point &p, const Point &q) { return p.x[d] < q.x[d]; });
    double low = pts[a].x[d]; for (int32_t i = a; i < m; i++) low = std::max(low, pts[i].x[d]);
    nodes[me].dim = d; nodes[me].low = low; nodes[me].high = pts[m].x[d];
    make(a, m); int32_t r = make(m, b); nodes[me].right = r;
    return me;
  }
  void down(int32_t v, double *s, const double *q, Best &best) const {
    const Node c = nodes[v];
    if (c.dim < 0) { for (int32_t i = c.from; i < c.to; i++) best.offer(pts[i], q); return; }
    int d = c.dim; double x = q[d]; bool left = x - c.low < c.high - x;
    double g = left ? c.high - x : x - c.low; g = g > 0 ? g * g : 0;
    down(left ? v + 1 : c.right, s, q, best);
    double was = s[d]; s[d] = was > g ? was : g;
    if (s[0] + s[1] + s[2] <= best.r2) down(left ? c.right : v + 1, s, q, best);
    s[d] = was;
  }
  int nearest(const double *q, int k, double ub, Near *near) const {
    Best best{near, k, 0, ub * ub}; if (pts.empty()) return 0;
    double s[3]; for (int d = 0; d < 3; d++) { double g = lo[d] - q[d], h = q[d] - hi[d]; g = g > h ? g : h; s[d] = g > 0 ? g * g : 0; }
    if (s[0] + s[1] + s[2] <= best.r2) down(0, s, q, best);
    return best.found;
  }
  int nearest_kept(int64_t i, const double *q, int k, double ub, Near *near, Near *wide) {
    int K = k + EXTRA; Point *c = &kept[i * K]; Anchor &a = anchors[i]; double moved = std::sqrt(dist2(q, a.q));
    for (bool fresh = false;; fresh = true) {
      Best best{near, k, 0, ub * ub};
      for (int j = 0; j < a.n; j++) best.offer(c[j], q);
      if (fresh || std::sqrt(best.r2) + moved < a.reach * (1 - 1e-12)) return best.found;
      double w = 1.1 * ub;
      a.n = nearest(q, K, w, wide); a.reach = a.n == K ? std::sqrt(wide[K-1].d2) : w;
      for (int d = 0; d < 3; d++) a.q[d] = q[d];
      for (int j = 0; j < a.n; j++) c[j] = wide[j].p;
    }
  }
};
extern "C" {
void *tree_make(const double *X, int64_t n) {
  Tree *t = new Tree; t->pts.resize(n);
  for (int64_t i = 0; i < n; i++) t->pts[i] = {{X[3*i], X[3*i+1], X[3*i+2]}, i};
  if (n) { t->box(0, n, t->lo, t->hi); t->nodes.reserve(4 * n / LEAF + 1); t->make(0, n); }
  return t;
}
void tree_query(void *p, const double *Q, int64_t m, int k, double ub, double *D, int64_t *J) {
  Tree &t = *(Tree *)p; int K = k + EXTRA; std::vector<Near> near(k), wide(K);
  bool same = t.m_ == m && t.k_ == k && t.ub_ == ub && m * K <= 1 << 20;
  if (!same) { t.m_ = m; t.k_ = k; t.ub_ = ub; t.anchors.clear(); }
  else if (t.anchors.empty()) { t.anchors.assign(m, Anchor{{0, 0, 0}, -1, 0}); t.kept.resize(m * K); }
  double none = std::numeric_limits<double>::infinity(); int64_t n = t.pts.size();
  for (int64_t i = 0; i < m; i++) {
    int f = same ? t.nearest_kept(i, Q + 3*i, k, ub, near.data(), wide.data()) : t.nearest(Q + 3*i, k, ub, near.data());
    for (int j = 0; j < k; j++) { D[i*k+j] = j < f ? std::sqrt(near[j].d2) : none; J[i*k+j] = j < f ? near[j].p.id : n; }
  }
}
void tree_free(void *p) { delete (Tree *)p; }
}
