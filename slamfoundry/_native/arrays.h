// The array types of the arguments of every kernel, C++ and CUDA. pybind11 asks NumPy for a type and an order, never for an
// alignment, and NumPy hands out arrays that start anywhere: a field of a packed record, np.frombuffer behind a header. Reading a
// double through a pointer that is not a multiple of 8 is undefined in C++, and the compiler may use instructions that fault on it.
// Every type here asks for alignment as well (NumPy's NPY_ARRAY_ALIGNED), so such an array is copied before the kernel sees it.
#pragma once
#include <pybind11/numpy.h>

namespace arrays {
namespace py = pybind11;
constexpr int ALIGNED = 0x0100;                   // NPY_ARRAY_ALIGNED, part of NumPy's ABI

// in C order, converted from any type
template <class T> using Cast = py::array_t<T, py::array::c_style | py::array::forcecast | ALIGNED>;
// in C order; a type that would lose something is refused, not cut
template <class T> using Exact = py::array_t<T, py::array::c_style | ALIGNED>;
// with any strides, converted from any type
template <class T> using Strided = py::array_t<T, py::array::forcecast | ALIGNED>;
// Changed in place, so never converted and never copied: a copy would take the changes with it. ALIGNED is therefore not asked
// for, and the kernel has to refuse what aligned() turns down.
template <class T> using InPlace = py::array_t<T, py::array::c_style>;

inline bool aligned(const py::array &a) { return a.flags() & ALIGNED; }
}  // namespace arrays
