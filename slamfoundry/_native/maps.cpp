// The bindings of core/maps.h, where the work is: the twins of slamfoundry.maps.scan_update and of maps._Rows. Here the shapes are
// checked and the arrays made.
#include "arrays.h"
#include "core/maps.h"
#include "tiles.h"
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Points = arrays::Cast<double>;
using Keys = arrays::Cast<int64_t>;
using Values = arrays::Cast<float>;

static void need_scan(const Points &origin, const Points &points) {
    if (origin.ndim() != 1 || origin.shape(0) != 3 || points.ndim() != 2 || points.shape(1) != 3)
        throw py::value_error("an origin (3,) and points (N, 3) are needed");
}

static void need_keys(const Keys &keys) {
    if (keys.ndim() != 1) throw py::value_error("an array of keys is needed");
}

PYBIND11_MODULE(maps, mod) {
    // None: the scan does not fit; use the NumPy code
    mod.def("scan_update", [](const Points &origin, const Points &points, double v) -> py::object {
        need_scan(origin, points);
        const double *o = origin.data(), *P = points.data();
        const py::ssize_t n = points.shape(0);
        maps::Box box;
        size_t n_hit = 0, n_free = 0;
        bool fits;
        const threads::Team team;
        {
            py::gil_scoped_release nogil;
            fits = maps::cast(box, team, o, P, n, v);
            if (fits) n_hit = maps::count(box.hit), n_free = maps::count(box.crossed);
        }
        if (!fits) return py::none();
        py::array_t<int64_t> hit(n_hit), crossed(n_free);
        int64_t *h = hit.mutable_data(), *f = crossed.mutable_data();
        {
            py::gil_scoped_release nogil;
            box.keys(box.hit, h);
            box.keys(box.crossed, f);
        }
        return py::make_tuple(hit, crossed);
    }, py::arg("origin"), py::arg("points"), py::arg("v"));

    py::class_<maps::Tiles>(mod, "Tiles")
        .def(py::init<double, float, float, float, float>())
        .def("add", [](maps::Tiles &m, const Points &origin, const Points &points) {             // false, and the map as it was: the scan does not fit
            need_scan(origin, points);
            const double *o = origin.data(), *P = points.data();
            const py::ssize_t n = points.shape(0);
            const threads::Team team;
            py::gil_scoped_release nogil;
            return m.add(team, o, P, n); })
        .def("integrate", [](maps::Tiles &m, const Keys &hit, const Keys &crossed) {
            need_keys(hit);
            if (crossed.ndim() != 1) maps::Tiles::check_keys(hit.data(), hit.size());           // a bad key of hit is named first
            need_keys(crossed);
            m.integrate(hit.data(), hit.size(), crossed.data(), crossed.size()); })
        .def("put", [](maps::Tiles &m, const Keys &keys, const Values &values) {
            need_keys(keys);
            if (values.ndim() != 1 || values.size() != keys.size()) {
                maps::Tiles::check_keys(keys.data(), keys.size());                              // a bad key is named first
                throw py::value_error("one value per key is needed");
            }
            m.put(keys.data(), values.data(), keys.size()); })
        .def("arrays", [](maps::Tiles &m) { return m.read([](std::vector<maps::Tile> &tiles) { return maps::sorted_voxels(tiles); }); });
}
