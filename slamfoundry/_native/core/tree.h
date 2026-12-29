// The search of kdtree.h and registration_cuda.cu: the k nearest points of a k-d tree, exactly, in doubles. The processor and the
// graphics card run the same lines, so they give the same neighbours.
#pragma once
#include <cstdint>
#ifdef __CUDACC__
#define TREE_HD __host__ __device__
#else
#define TREE_HD
#endif

namespace kdtree {

struct Point { double x[3]; int64_t id; };
struct Near { double d2; Point p; };
// A node holds the points from .. to - 1. dim < 0: a leaf. Otherwise the left child is the next node, `right` the other one; along dim
// the left one ends at `low` and the right one starts at `high`.
struct Node { double low, high; int32_t dim, right, from, to; };
struct View { const Node *nodes; const Point *pts; int32_t size, n; double lo[3], hi[3]; };    // nodes, points; the box around them
constexpr const char *VIEW = "slamfoundry._native.tree.View";                                  // the name under which Python hands it on

TREE_HD inline double dist2(const double *a, const double *b) {                                // in SciPy's order: the same last bit
    const double x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
    return x * x + y * y + z * z;
}

// The k nearest found so far, by distance; of equal squared distances the lower index first. Only distances under the bound count.
struct Best {
    Near *near;
    int k, found;
    double r2;                                                 // squared distance that a point must beat

    TREE_HD inline void offer(const Point &p, const double *q) {
        const double d2 = dist2(p.x, q);
        if (!(d2 < r2 || (found == k && d2 == r2 && p.id < near[k - 1].p.id))) return;
        int a = found < k ? found++ : k - 1;
        for (; a > 0 && (near[a - 1].d2 > d2 || (near[a - 1].d2 == d2 && near[a - 1].p.id > p.id)); --a) near[a] = near[a - 1];
        near[a].d2 = d2, near[a].p = p;
        if (found == k) r2 = near[k - 1].d2;
    }
};

// The k nearest points closer than ub, into near; returns how many there are. s holds the squared distance to a node's box axis by
// axis and is summed as dist2 sums, so rounding cannot put it above the distance of a point inside, and no slack is needed. A box as
// far as the k-th point is still opened, for an equal distance with a lower index.
TREE_HD inline int nearest(const View &t, const double *q, int k, double ub, Near *near) {
    struct Later { double s[3]; int32_t node; } later[32];     // halving 2^31 points down to a leaf takes fewer steps
    Best best{near, k, 0, ub * ub};
    if (t.n == 0) return 0;
    int waiting = 1;
    later[0].node = 0;
    for (int d = 0; d < 3; ++d) {
        const double below = t.lo[d] - q[d], above = q[d] - t.hi[d], g = below > above ? below : above;
        later[0].s[d] = g > 0 ? g * g : 0;
    }
    while (waiting) {
        const Later &top = later[--waiting];
        double s[3] = {top.s[0], top.s[1], top.s[2]};
        int32_t v = top.node;
        if (s[0] + s[1] + s[2] > best.r2) continue;
        while (t.nodes[v].dim >= 0) {                          // down to a leaf on the query's side; the other sides wait
            const Node &c = t.nodes[v];
            const double x = q[c.dim];
            const bool left = x - c.low < c.high - x;
            const double gap = left ? c.high - x : x - c.low, g = gap > 0 ? gap * gap : 0;
            Later &other = later[waiting++];
            for (int d = 0; d < 3; ++d) other.s[d] = s[d];
            if (g > s[c.dim]) other.s[c.dim] = g;
            other.node = left ? c.right : v + 1;
            v = left ? v + 1 : c.right;
        }
        for (int32_t i = t.nodes[v].from; i < t.nodes[v].to; ++i) best.offer(t.pts[i], q);
    }
    return best.found;
}

}  // namespace kdtree
