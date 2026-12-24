// Hamming distances between binary descriptors: the twin of slamkit.features.hamming.
#include <cstdint>
#include <cstring>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Bytes = py::array_t<uint8_t, py::array::c_style>;      // no forcecast: a wider integer type is refused, not cut

// Eight bytes at a time. On x86 the loop is compiled twice, with and without the POPCNT instruction, and the loader picks.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("popcnt", "default")))
#endif
static void distances(const uint8_t *a, const uint8_t *b, int32_t *out, py::ssize_t n, py::ssize_t m, py::ssize_t w) {
    for (py::ssize_t i = 0; i < n; ++i)
        for (py::ssize_t j = 0; j < m; ++j) {
            const uint8_t *p = a + i * w, *q = b + j * w;
            int32_t s = 0;
            py::ssize_t k = 0;
            for (; k + 8 <= w; k += 8) {
                uint64_t x, y;                       // memcpy: a descriptor row need not be aligned to 8 bytes
                std::memcpy(&x, p + k, 8);
                std::memcpy(&y, q + k, 8);
                s += __builtin_popcountll(x ^ y);
            }
            for (; k < w; ++k) s += __builtin_popcount(p[k] ^ q[k]);
            out[i * m + j] = s;
        }
}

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
            distances(a, b, o, n, m, w);
        }
        return out;
    }, py::arg("d1"), py::arg("d2"));
}
