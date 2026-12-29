// What the C++ kernels (ba.cpp) and the CUDA kernel (ba_cuda.cu) of bundle adjustment share in their bindings: the checks of
// their input. The arithmetic is in core/ba.h.
#pragma once
#include "arrays.h"
#include "core/ba.h"
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Size = py::ssize_t;
using Doubles = arrays::Cast<double>;
using Ints = arrays::Exact<int64_t>;       // no forcecast: a float index is refused, not cut

inline void need(const py::array &a, std::initializer_list<Size> shape, const char *name) {
    if (a.ndim() != Size(shape.size()) || !std::equal(shape.begin(), shape.end(), a.shape()))
        throw py::value_error(std::string("slamfoundry._native.ba: wrong shape of ") + name);
}

inline void need_range(const Ints &a, Size n, const char *name) {
    const int64_t *p = a.data();
    for (Size k = 0; k < a.shape(0); ++k)
        if (p[k] < 0 || p[k] >= n)
            throw py::value_error(std::string("slamfoundry._native.ba: index out of range in ") + name);
}
