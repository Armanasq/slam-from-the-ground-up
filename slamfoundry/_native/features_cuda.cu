// The nearest two of many binary descriptors, on the GPU: the twin of slamfoundry.features.nearest.
#include "arrays.h"
#include "cuda.h"
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Bytes = arrays::Exact<uint8_t>;      // no forcecast: a wider integer type is refused, not cut

constexpr int WORDS = 4;                                     // 64-bit words of an ORB descriptor

// One thread per row of a. It goes through all rows of b and keeps the two smallest keys (distance, column), so that of
// equal distances the lower column comes first, as in a stable sort.
__global__ void nearest(const uint64_t *a, const uint64_t *b, int n, int m,
                        int64_t *out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t *p = a + WORDS * i;
    const uint64_t a0 = p[0], a1 = p[1], a2 = p[2], a3 = p[3];
    int64_t best = INT64_MAX, second = INT64_MAX;
    for (int j = 0; j < m; ++j) {
        const uint64_t *q = b + WORDS * j;
        const int d = __popcll(a0 ^ q[0]) + __popcll(a1 ^ q[1])
                    + __popcll(a2 ^ q[2]) + __popcll(a3 ^ q[3]);
        const int64_t key = (int64_t(d) << 32) | j;
        if (key < best) second = best, best = key;
        else if (key < second) second = key;
    }
    out[2 * i] = best;
    out[2 * i + 1] = second;
}

PYBIND11_MODULE(features_cuda, mod) {
    mod.def("nearest", [](const Bytes &d1, const Bytes &d2) {
        if (d1.ndim() != 2 || d2.ndim() != 2 || d1.shape(1) != 8 * WORDS || d2.shape(1) != 8 * WORDS)
            throw py::value_error("nearest: two (N, 32) uint8 arrays are needed");
        const py::ssize_t n = d1.shape(0), m = d2.shape(0);
        if (m < 2 || n > (1 << 30) || m > (1 << 30)) throw py::value_error("nearest: at least 2 rows to choose from, at most 2^30");
        py::array_t<int64_t> idx({n, py::ssize_t(2)});
        py::array_t<int32_t> dist({n, py::ssize_t(2)});
        int64_t *I = idx.mutable_data();
        int32_t *D = dist.mutable_data();
        const uint8_t *a = d1.data(), *b = d2.data();
        if (n) {
            py::gil_scoped_release nogil;
            static std::mutex one;                           // the device arrays below serve one call at a time
            std::lock_guard<std::mutex> lock(one);
            static Device<uint64_t> A, B;
            static Device<int64_t> out;
            A.room(n * WORDS), B.room(m * WORDS), out.room(2 * n);
            check(cudaMemcpy(A.p, a, n * 8 * WORDS, cudaMemcpyHostToDevice), "copy to the device");      // as bytes: a row
            check(cudaMemcpy(B.p, b, m * 8 * WORDS, cudaMemcpyHostToDevice), "copy to the device");      // may be unaligned
            nearest<<<(n + 127) / 128, 128>>>(A.p, B.p, int(n), int(m), out.p);
            check(cudaGetLastError(), "start");
            out.get(I, 2 * n);
            for (py::ssize_t k = 0; k < 2 * n; ++k) D[k] = int32_t(I[k] >> 32), I[k] &= 0xffffffff;
        }
        return py::make_tuple(idx, dist);
    }, py::arg("d1"), py::arg("d2"));
}
