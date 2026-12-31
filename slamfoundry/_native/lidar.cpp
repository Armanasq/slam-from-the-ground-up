// The binding of core/lidar.h, where the work is: the voxel filters of slamfoundry.lio and slamfoundry.registration, and the local
// map of lio. Here the shapes and values are checked and the arrays made.
#include "arrays.h"
#include "core/lidar.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Array = arrays::Cast<double>;
using lidar::Grid;
using lidar::Near;
using lidar::Normal;
using lidar::Plane;
using lidar::Sum;

static py::ssize_t rows_of(const Array &a, const std::string &what) {
    if (a.ndim() != 2 || a.shape(1) != 3) throw py::value_error(what + ": an (N, 3) array is needed");
    if (a.shape(0) >= std::numeric_limits<int32_t>::max()) throw py::value_error(what + ": too many points");
    return a.shape(0);
}

static void need_finite(const Array &a, const std::string &what) {               // as SciPy's k-d tree does
    for (py::ssize_t i = 0; i < a.size(); ++i)
        if (!std::isfinite(a.data()[i])) throw py::value_error(what + ": every coordinate must be finite");
}

PYBIND11_MODULE(lidar, mod) {
    py::class_<Grid> made(mod, "Grid");

    // keep_first_per_voxel(P, cell), or None where it gives up
    mod.def("keep_first", [](const Array &P, double cell) -> py::object {
        const py::ssize_t n = rows_of(P, "keep_first");
        const double *p = P.data();
        py::array_t<int64_t> rows(n);
        int64_t *r = rows.mutable_data();
        int64_t kept;
        {
            py::gil_scoped_release nogil;
            kept = lidar::keep_first(p, n, cell, r);
        }
        if (kept < 0) return py::none();
        rows.resize({kept});
        return rows;
    }, py::arg("P"), py::arg("cell"));

    // keep_central_per_voxel(P, cell), or None where it gives up
    mod.def("keep_central", [](const Array &P, double cell) -> py::object {
        const py::ssize_t n = rows_of(P, "keep_central");
        const double *p = P.data();
        py::array_t<int64_t> rows(n);
        int64_t *r = rows.mutable_data();
        int64_t kept;
        {
            py::gil_scoped_release nogil;
            kept = lidar::keep_central(p, n, cell, r);
        }
        if (kept < 0) return py::none();
        rows.resize({kept});
        return rows;
    }, py::arg("P"), py::arg("cell"));

    // voxel_downsample(P, cell), or None where it gives up
    mod.def("voxel_means", [](const Array &P, double cell) -> py::object {
        const py::ssize_t n = rows_of(P, "voxel_means");
        const double *p = P.data();
        std::vector<Sum> mean;
        bool done;
        {
            py::gil_scoped_release nogil;
            done = lidar::voxel_means(p, n, cell, mean);
        }
        if (!done) return py::none();
        py::array_t<double> out({static_cast<py::ssize_t>(mean.size()), static_cast<py::ssize_t>(3)});
        double *w = out.mutable_data();
        for (const Sum &s : mean) *w++ = s.x, *w++ = s.y, *w++ = s.z;
        return out;
    }, py::arg("P"), py::arg("cell"));

    // LocalMap.add for the rows of A followed by those of B: the new map and its grid, or None where `fill` gives up. before: the
    // grid of A, if there is one
    mod.def("update", [](const Array &A, const Array &B, double cell, double n, const Array &o, double max_range, const Grid *before) -> py::object {
        const py::ssize_t na = rows_of(A, "update"), nb = rows_of(B, "update");
        if (o.ndim() != 1 || o.shape(0) != 3) throw py::value_error("update: the origin must have 3 numbers");
        if (!(cell > 0) || !std::isfinite(cell)) throw py::value_error("update: the voxel must be positive");
        if (na + nb >= std::numeric_limits<int32_t>::max()) throw py::value_error("update: too many points");
        const double *a = A.data(), *b = B.data(), *c = o.data();
        auto grid = std::make_unique<Grid>();
        py::array_t<double> P({na + nb, static_cast<py::ssize_t>(3)});
        double *w = P.mutable_data();
        py::ssize_t kept = -2;
        {
            py::gil_scoped_release nogil;
            if (before) kept = grid->grow(*before, a, na, b, nb, cell, n, c, max_range, w);
            if (kept == -2) kept = (grid = std::make_unique<Grid>())->fill(a, na, b, nb, cell, n, c, max_range, w);
        }
        if (kept < 0) return py::none();
        P.resize({kept, static_cast<py::ssize_t>(3)});
        return py::make_tuple(P, std::move(grid));
    }, py::arg("A"), py::arg("B"), py::arg("cell"), py::arg("n"), py::arg("o"), py::arg("max_range"),
       py::arg("before") = nullptr);

    made
        // cKDTree.query: distances and indices, (inf, number of points) where there are fewer than k
        .def("query", [](Grid &grid, const Array &Q, int k, double ub) {
            const py::ssize_t n = rows_of(Q, "query");
            if (k < 1) throw py::value_error("query: k must be at least 1");
            need_finite(Q, "query");
            py::array_t<double> D({n, static_cast<py::ssize_t>(k)});
            py::array_t<int64_t> J({n, static_cast<py::ssize_t>(k)});
            double *d = D.mutable_data();
            int64_t *j = J.mutable_data();
            const double *q = Q.data();
            const threads::Team team;
            {
                py::gil_scoped_release nogil;
                grid.search(team, q, n, k, ub, [&](py::ssize_t i, const Near *near, int found) {
                    for (int a = 0; a < k; ++a) {
                        d[i * k + a] = a < found ? std::sqrt(near[a].d2) : std::numeric_limits<double>::infinity();
                        j[i * k + a] = a < found ? near[a].p->id : grid.size();
                    }
                });
            }
            return py::make_tuple(D, J);
        }, py::arg("Q"), py::arg("k"), py::arg("distance_upper_bound"))
        // The query and lio._p2pl_normal_equations over the points that have k neighbours. Returns the number of those
        // points, then H, g and the number of planes.
        .def("normal_equations", [](Grid &grid, const Array &Q, int k, double ub, double c, const Array &o,
                                    double planar_gate, double line_gate) {
            const py::ssize_t n = rows_of(Q, "normal_equations");
            if (k < 1) throw py::value_error("normal_equations: k must be at least 1");
            if (o.ndim() != 1 || o.shape(0) != 3) throw py::value_error("normal_equations: the centre must have 3 numbers");
            need_finite(Q, "normal_equations");
            const double *q = Q.data();
            Normal eq{c, o.data()};
            int64_t full = 0;
            const threads::Team team;
            {
                py::gil_scoped_release nogil;
                grid.planes(team, q, n, k, ub, planar_gate, line_gate, [&](py::ssize_t i, const Plane &plane) {
                    ++full;
                    eq.add(q + 3 * i, plane);
                });
            }
            return py::make_tuple(full, py::array_t<double>({6, 6}, eq.H), py::array_t<double>(6, eq.g), eq.used);
        }, py::arg("Q"), py::arg("k"), py::arg("distance_upper_bound"), py::arg("c"), py::arg("o"), py::arg("planar_gate"),
             py::arg("line_gate"));
}
