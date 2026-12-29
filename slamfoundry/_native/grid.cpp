// The binding of core/grid.h, where the work is: the twin of slamfoundry.grid._two_level. Here the shapes are checked.
#include "arrays.h"
#include "core/grid.h"
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Table = arrays::Exact<float>;             // no forcecast: a table of doubles is refused, not cut
using Cells = arrays::Exact<int64_t>;

PYBIND11_MODULE(grid, mod) {
    // None: a table that is not finite, or with a positive value, or nothing to search; use the NumPy code
    mod.def("search", [](const Table &L, const Cells &cells, int64_t w, int64_t f) -> py::object {
        if (L.ndim() != 2 || cells.ndim() != 3 || cells.shape(2) != 2)
            throw py::value_error("search: a table (n0, n1) and cells (angles, points, 2) are needed");
        grid::Search z{L.data(), cells.data(), L.shape(0), L.shape(1), cells.shape(0), cells.shape(1), w, f};
        bool found;
        {
            py::gil_scoped_release nogil;
            found = grid::search(z);
        }
        if (!found) return py::none();
        return py::make_tuple(py::make_tuple(z.at[0], z.at[1], z.at[2]), z.best, z.scored, z.broken);
    }, py::arg("table"), py::arg("cells"), py::arg("w"), py::arg("f"));
}
