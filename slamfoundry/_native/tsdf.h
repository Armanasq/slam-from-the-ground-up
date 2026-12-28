// What tsdf.cpp and tsdf_cuda.cu share: the cells that a segment passes through.
#pragma once
#include "tiles.h"
#include <cmath>

constexpr int N = 8;                                                      // voxels along the edge of a block

ON_BOTH inline int64_t pack(const int64_t *c) { return (c[0] + OFF) << 42 | (c[1] + OFF) << 21 | (c[2] + OFF); }

// Calls visit(cell) for every cell from the one of o to the one of e, both included, in the steps of maps.traverse. o and e are in
// units of a cell. False, before any call: a number is not finite or out of range.
template <class F> ON_BOTH bool walk(const double *o, const double *e, F visit) {
    double t[3], dt[3];                                                   // ray parameter of the next boundary, and between boundaries
    int64_t c[3], left[3], step[3], crossings = 0;
    for (int a = 0; a < 3; ++a) {
        if (!(fabs(o[a]) < OFF && fabs(e[a]) < OFF)) return false;
        const double d = e[a] - o[a];
        c[a] = int64_t(floor(o[a]));
        left[a] = int64_t(floor(e[a])) - c[a];
        if (left[a] < 0) left[a] = -left[a];
        step[a] = d > 0 ? 1 : -1;
        t[a] = left[a] ? (double(c[a] + (d > 0)) - o[a]) / d : INFINITY;
        dt[a] = 1.0 / fabs(d);
        crossings += left[a];
    }
    visit(c);
    for (; crossings > 0; --crossings) {
        const int a = t[0] <= t[1] ? (t[0] <= t[2] ? 0 : 2) : (t[1] <= t[2] ? 1 : 2);
        c[a] += step[a];
        t[a] = --left[a] ? t[a] + dt[a] : INFINITY;                       // never past the end
        visit(c);
    }
    return true;
}
