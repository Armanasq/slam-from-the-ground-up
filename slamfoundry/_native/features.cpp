// The twins of slamfoundry.features.hamming and nearest. The work is in core/features.h; here the shapes are checked and the arrays made.
#include "arrays.h"
#include "core/features.h"
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <vector>
namespace py = pybind11;
using Bytes = arrays::Exact<uint8_t>;      // no forcecast: a wider integer type is refused, not cut

PYBIND11_MODULE(features, mod) {
    mod.def("hamming", [](const Bytes &d1, const Bytes &d2) {
        if (d1.ndim() != 2 || d2.ndim() != 2 || d1.shape(1) != d2.shape(1))
            throw py::value_error("hamming: two (N, bytes) arrays with the same number of bytes are needed");
        py::array_t<int32_t> out({d1.shape(0), d2.shape(0)});
        const uint8_t *a = d1.data(), *b = d2.data();
        int32_t *o = out.mutable_data();
        py::ssize_t n = d1.shape(0), m = d2.shape(0), w = d1.shape(1);
        {
            py::gil_scoped_release nogil;
            features::distances(a, b, o, n, m, w);
        }
        return out;
    }, py::arg("d1"), py::arg("d2"));
    mod.def("nearest", [](const Bytes &d1, const Bytes &d2) {
        if (d1.ndim() != 2 || d2.ndim() != 2 || d1.shape(1) != d2.shape(1) || d2.shape(0) < 2)
            throw py::value_error("nearest: two (N, bytes) arrays with the same number of bytes, the second with at least 2 rows");
        py::array_t<int64_t> idx({d1.shape(0), py::ssize_t(2)});
        py::array_t<int32_t> dist({d1.shape(0), py::ssize_t(2)});
        const uint8_t *a = d1.data(), *b = d2.data();
        int64_t *I = idx.mutable_data();
        int32_t *D = dist.mutable_data();
        py::ssize_t n = d1.shape(0), m = d2.shape(0), w = d1.shape(1);
        {
            py::gil_scoped_release nogil;
            std::vector<int32_t> row(m);
            features::nearest_two(a, b, row.data(), I, D, n, m, w);
        }
        return py::make_tuple(idx, dist);
    }, py::arg("d1"), py::arg("d2"));
}
