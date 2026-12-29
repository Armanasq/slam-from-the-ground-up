// The twins of slamfoundry.tsdf.tangent_planes, _touched, _fuse, _beams and _surface. The work is in core/tsdf.h; here the shapes
// are checked and the arrays made. The work of _fuse is here too: from a header it ran 3 % longer.
#include "arrays.h"
#include "core/tsdf.h"
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
using Dense = arrays::Cast<double>;
using Any = arrays::Strided<double>;                    // any strides
using Mask = arrays::Cast<bool>;
using Index = arrays::Cast<int64_t>;
using Store = arrays::InPlace<float>;                     // changed in place, so never converted
using Floats = arrays::Cast<float>;

static void need(bool ok, const char *what) {
    if (!ok) throw py::value_error(what);
}

static py::tuple tangent_planes(const Dense &depth, double fx, double fy, double cx, double cy, int r) {
    need(depth.ndim() == 2, "a depth image (H, W) is needed");
    const int64_t H = depth.shape(0), W = depth.shape(1);
    Dense normal({H, W, int64_t(3)}), cosine({H, W});
    const double *z = depth.data();
    double *M = normal.mutable_data(), *C = cosine.mutable_data();
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        tsdf::tangent_planes(team, z, H, W, fx, fy, cx, cy, r, M, C);
    }
    return py::make_tuple(normal, cosine);
}

static const double *pose(const Dense &T) {
    need(T.ndim() == 2 && T.shape(0) == 4 && T.shape(1) == 4, "a pose (4, 4) is needed");
    return T.data();
}

static Index touched(const Dense &depth, const Mask &used, const Dense &T_WC, double fx, double fy, double cx, double cy, double trunc,
                     double size) {
    need(depth.ndim() == 2 && used.ndim() == 2 && used.shape(0) == depth.shape(0) && used.shape(1) == depth.shape(1),
         "a depth image (H, W) and a mask of its size are needed");
    const double *T = pose(T_WC), *Z = depth.data();
    const bool *use = used.data();
    const int64_t H = depth.shape(0), W = depth.shape(1);
    std::vector<int64_t> keys;
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        keys = tsdf::touched(team, Z, use, H, W, T, fx, fy, cx, cy, trunc, size);
    }
    return Index(keys.size(), keys.data());
}

static void fuse(Store &D, Store &G, const Index &at, const Index &blocks, double v, double trunc, const Dense &T_WC, double fx, double fy,
                 double cx, double cy, const Dense &depth, const Any &normal, const Dense &offset, const Dense &weight) {
    need(D.ndim() == 4 && G.ndim() == 4 && G.shape(0) == D.shape(0), "distances and weights (n, 8, 8, 8) are needed");
    need(arrays::aligned(D) && arrays::aligned(G), "distances and weights are changed in place, so they have to be aligned");
    for (int a = 1; a < 4; ++a) need(D.shape(a) == tsdf::N && G.shape(a) == tsdf::N, "distances and weights (n, 8, 8, 8) are needed");
    need(at.ndim() == 1 && blocks.ndim() == 2 && blocks.shape(0) == at.shape(0) && blocks.shape(1) == 3, "a place and an index (3,) per block are needed");
    need(depth.ndim() == 2 && normal.ndim() == 3 && normal.shape(2) == 3 && offset.ndim() == 2 && weight.ndim() == 2, "images of one size are needed");
    const int64_t H = depth.shape(0), W = depth.shape(1), n = at.shape(0);
    need(normal.shape(0) == H && normal.shape(1) == W && offset.shape(0) == H && offset.shape(1) == W && weight.shape(0) == H && weight.shape(1) == W,
         "images of one size are needed");
    for (int64_t b = 0; b < n; ++b) need(at.data()[b] >= 0 && at.data()[b] < D.shape(0), "a place is outside the map");
    const double *T = pose(T_WC), *Z = depth.data(), *Q = offset.data(), *w = weight.data();
    const auto m = normal.unchecked<3>();
    float *dist = D.mutable_data(), *total = G.mutable_data();
    std::vector<char> taken(D.shape(0), 0);
    bool distinct = true;                                              // two blocks in one place could not run at the same time
    for (int64_t b = 0; b < n; ++b) distinct &= !taken[at.data()[b]], taken[at.data()[b]] = 1;
    const threads::Team team;
    py::gil_scoped_release nogil;
    const auto part = [&](int64_t, int64_t from, int64_t to) {
    for (int64_t b = from; b < to; ++b) {
        double A[3][3][tsdf::N];                                                // axis of the block, camera axis, voxel
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < tsdf::N; ++i) {
                const double x = (double(blocks.data()[3 * b + a]) * tsdf::N + i + 0.5) * v - T[4 * a + 3];
                for (int c = 0; c < 3; ++c) A[a][c][i] = x * T[4 * a + c];
            }
        float *d = dist + at.data()[b] * tsdf::N * tsdf::N * tsdf::N, *g = total + at.data()[b] * tsdf::N * tsdf::N * tsdf::N;
        for (int i = 0; i < tsdf::N; ++i)
            for (int j = 0; j < tsdf::N; ++j) {
                const double x0 = A[0][0][i] + A[1][0][j], y0 = A[0][1][i] + A[1][1][j], z0 = A[0][2][i] + A[1][2][j];
                for (int k = 0; k < tsdf::N; ++k, ++d, ++g) {
                    const double x = x0 + A[2][0][k], y = y0 + A[2][1][k], z = z0 + A[2][2][k];
                    if (!(z > 0)) continue;
                    const double col = fx * x / z + cx + 0.5, row = fy * y / z + cy + 0.5;
                    if (!(col >= 0 && col < W && row >= 0 && row < H)) continue;
                    const int64_t u = int64_t(col), s = int64_t(row), p = s * W + u;
                    if (!(w[p] > 0) || !(Z[p] - z >= -trunc)) continue;
                    const double e = Q[p] - (x * m(s, u, 0) + y * m(s, u, 1) + z * m(s, u, 2));
                    if (!(e >= -trunc)) continue;
                    const double sum = double(*g) + w[p];
                    *d = float((double(*d) * double(*g) + std::min(e, trunc) * w[p]) / sum);
                    *g = float(sum);
                }
            }
    }
    };
    if (distinct) team.chunks(n, 64, part);
    else part(0, 0, n);
}

// Per voxel the weighted mean distance to the planes through the points P with direction m, over the beams that pass through it
// between start and end, and the sum of the weights. Keys sorted.
static py::tuple beams(const Dense &start, const Dense &end, const Dense &points, const Dense &beam, const Dense &normal,
                       const Dense &weight, double v, double trunc) {
    const int64_t n = weight.size();
    need(weight.ndim() == 1, "a weight per point is needed");
    for (const Dense *a : {&start, &end, &points, &beam, &normal})
        need(a->ndim() == 2 && a->shape(0) == n && a->shape(1) == 3, "arrays (n, 3) are needed");
    const tsdf::Beams in{start.data(), end.data(), points.data(), beam.data(), normal.data(), weight.data(), n, v, trunc};
    std::array<tsdf::Sums, tsdf::SHARDS> shard;                           // with one thread only the first
    const threads::Team team;
    {
        py::gil_scoped_release nogil;
        tsdf::beams(team, in, shard);
    }
    size_t count = 0, k = 0;
    for (const tsdf::Sums &s : shard) count += s.all.size();
    Index keys(count);
    Dense mean(count), total(count);
    for (const tsdf::Sums &s : shard)
        for (const tsdf::Sum &x : s.all)
            keys.mutable_data()[k] = x.key, mean.mutable_data()[k] = x.d / x.w, total.mutable_data()[k] = x.w, ++k;
    return py::make_tuple(keys, mean, total);
}

// Marching cubes. count (256,) and table (256, 5, 3, 2) are those of tsdf._triangles.
static py::tuple surface(const Floats &D, const Floats &G, const Index &at, const Index &blocks, double v, float min_weight, const Index &count,
                         const Index &table) {
    need(D.ndim() == 4 && G.ndim() == 4 && G.shape(0) == D.shape(0), "distances and weights (n, 8, 8, 8) are needed");
    for (int a = 1; a < 4; ++a) need(D.shape(a) == tsdf::N && G.shape(a) == tsdf::N, "distances and weights (n, 8, 8, 8) are needed");
    need(at.ndim() == 1 && blocks.ndim() == 1 && blocks.shape(0) == at.shape(0), "a place and a key per block are needed");
    need(count.ndim() == 1 && count.shape(0) == 256 && table.ndim() == 4 && table.shape(0) == 256 && table.shape(1) == 5 && table.shape(2) == 3
         && table.shape(3) == 2, "the tables of marching cubes are needed");
    const int64_t n = at.shape(0), *key = blocks.data();
    tsdf::Mesh mesh;
    {
        py::gil_scoped_release nogil;
        mesh = tsdf::surface(D.data(), G.data(), D.shape(0), at.data(), key, n, min_weight, count.data(), table.data());
    }
    Dense vertices({int64_t(mesh.found.size()), int64_t(3)});
    Index triangles({int64_t(mesh.corners.size() / 3), int64_t(3)});
    double *V = vertices.mutable_data();
    int64_t *F = triangles.mutable_data();
    {
        py::gil_scoped_release nogil;
        mesh.write(key, v, V, F);
    }
    return py::make_tuple(vertices, triangles);
}

PYBIND11_MODULE(tsdf, mod) {
    mod.def("surface", &surface);
    mod.def("tangent_planes", &tangent_planes);
    mod.def("touched", &touched);
    mod.def("beams", &beams);
    mod.def("fuse", &fuse, py::arg("D").noconvert(), py::arg("G").noconvert(), py::arg("at"), py::arg("blocks"), py::arg("v"), py::arg("trunc"),
            py::arg("T_WC"), py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"), py::arg("depth"), py::arg("normal"),
            py::arg("offset"), py::arg("weight"));
}
