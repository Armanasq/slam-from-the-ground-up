// The binding of core/place.h, where the work is: the twin of slamfoundry.place.similarity_matrix. Here the shape is checked and the
// array made.
#include "arrays.h"
#include "core/place.h"
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Floats = arrays::Exact<float>;

PYBIND11_MODULE(place, mod) {
    mod.def("similarity", [](const Floats &V) {
        if (V.ndim() != 2 || V.shape(0) > INT32_MAX) throw py::value_error("V: (N, W), one row for each image, is needed");
        const float *v = V.data();
        Floats S({V.shape(0), V.shape(0)});
        float *s = S.mutable_data();
        { py::gil_scoped_release nogil; place::similarity(v, V.shape(0), V.shape(1), s); }
        return S; }, py::arg("V").noconvert());
}
