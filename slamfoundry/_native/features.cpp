// Hamming distances between binary descriptors, and the two nearest of each: the twins of slamfoundry.features.hamming and nearest.
// Above the binding section there is no Python: pointers, sizes and no pybind11 type.
#include "arrays.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Bytes = arrays::Exact<uint8_t>;      // no forcecast: a wider integer type is refused, not cut

static inline uint64_t word(const uint8_t *p) {
    uint64_t x;                                              // memcpy: a descriptor row need not be aligned to 8 bytes
    std::memcpy(&x, p, 8);
    return x;
}

#if defined(__GNUC__)
#define INLINE inline __attribute__((always_inline))         // into each of the clones below, with their instructions
#else
#define INLINE inline
#endif

// Eight bytes at a time.
static INLINE void rows(const uint8_t *a, const uint8_t *b, int32_t *out, std::ptrdiff_t n, std::ptrdiff_t m, std::ptrdiff_t w) {
    for (std::ptrdiff_t i = 0; i < n; ++i)
        for (std::ptrdiff_t j = 0; j < m; ++j) {
            const uint8_t *p = a + i * w, *q = b + j * w;
            int32_t s = 0;
            std::ptrdiff_t k = 0;
            for (; k + 8 <= w; k += 8) s += __builtin_popcountll(word(p + k) ^ word(q + k));
            for (; k < w; ++k) s += __builtin_popcount(p[k] ^ q[k]);
            out[i * m + j] = s;
        }
}

// On x86 this is compiled twice, with and without the POPCNT instruction, and the loader picks. ORB's 32 bytes get a
// loop of their own, unrolled because the width is known: 1.7 times faster. A cloned function is inline and never static:
// GNU ld 2.38 with -s leaves the pointer of a static one unfilled, and the first call crashes.
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("popcnt", "default")))
#endif
inline void distances(const uint8_t *a, const uint8_t *b, int32_t *out, std::ptrdiff_t n, std::ptrdiff_t m, std::ptrdiff_t w) {
    if (w == 32) rows(a, b, out, n, m, 32);
    else rows(a, b, out, n, m, w);
}

// The two nearest rows of b (m >= 2) for every row of a, without the n x m matrix: the distances of one row of a, in d (m
// numbers), then one pass over them. Only a smaller distance replaces one, so of equal distances the lower column comes first.
static INLINE void two(const uint8_t *a, const uint8_t *b, int32_t *d, int64_t *idx, int32_t *dist, std::ptrdiff_t n,
                       std::ptrdiff_t m, std::ptrdiff_t w) {
    for (std::ptrdiff_t i = 0; i < n; ++i) {
        rows(a + i * w, b, d, 1, m, w);
        int32_t first = INT32_MAX, second = INT32_MAX;
        std::ptrdiff_t at = 0, then = 0;
        for (std::ptrdiff_t j = 0; j < m; ++j) {
            if (d[j] >= second) continue;
            if (d[j] < first) second = first, then = at, first = d[j], at = j;
            else second = d[j], then = j;
        }
        idx[2 * i] = at, idx[2 * i + 1] = then;
        dist[2 * i] = first, dist[2 * i + 1] = second;
    }
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target_clones("popcnt", "default")))
#endif
inline void nearest_two(const uint8_t *a, const uint8_t *b, int32_t *d, int64_t *idx, int32_t *dist, std::ptrdiff_t n,
                        std::ptrdiff_t m, std::ptrdiff_t w) {
    if (w == 32) two(a, b, d, idx, dist, n, m, 32);
    else two(a, b, d, idx, dist, n, m, w);
}

// ---------------------------------------------------------------- binding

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
            nearest_two(a, b, row.data(), I, D, n, m, w);
        }
        return py::make_tuple(idx, dist);
    }, py::arg("d1"), py::arg("d2"));
}
