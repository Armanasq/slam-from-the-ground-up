// The scores of slamfoundry.place.similarity_matrix, sum over the words of min(a, b), row by row through the inverted index. Every score is
// added up in the order of the words in single precision, as the NumPy code does, so the two are equal bit for bit.
#include "arrays.h"
#include <algorithm>
#include <cstdint>
#include <vector>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
namespace py = pybind11;
using Floats = arrays::Exact<float>;

static void similarity(const float *V, int64_t n, int64_t W, float *S) {
    std::vector<int64_t> start(W + 1);                              // word w: the images that have it, start[w] to end[w], and their weights
    for (int64_t i = 0; i < n; i++) for (int64_t w = 0; w < W; w++) start[w + 1] += V[i * W + w] != 0;
    for (int64_t w = 0; w < W; w++) start[w + 1] += start[w];
    std::vector<int64_t> end(start.begin(), start.end() - 1);
    std::vector<int32_t> image(start[W]);
    std::vector<float> weight(start[W]);
    std::fill(S, S + n * n, 0.0f);
    for (int64_t i = 0; i < n; i++) {
        float *row = S + i * n;
        for (int64_t w = 0; w < W; w++) {
            const float x = V[i * W + w];
            if (x == 0) continue;
            image[end[w]] = (int32_t)i; weight[end[w]++] = x;
            for (int64_t p = start[w]; p < end[w]; p++) row[image[p]] += x < weight[p] ? x : weight[p];
        }
    }
    for (int64_t i = 0; i < n; i += 64) for (int64_t j = 0; j <= i; j += 64)          // the other half, in blocks that fit the cache
        for (int64_t a = i; a < std::min(i + 64, n); a++) for (int64_t b = j; b < std::min(j + 64, a); b++) S[b * n + a] = S[a * n + b];
}

PYBIND11_MODULE(place, mod) {
    mod.def("similarity", [](const Floats &V) {
        if (V.ndim() != 2 || V.shape(0) > INT32_MAX) throw py::value_error("V: (N, W), one row for each image, is needed");
        const float *v = V.data();
        for (py::ssize_t i = 0; i < V.size(); i++) if (v[i] != v[i]) throw py::value_error("V: a weight is not a number");
        Floats S({V.shape(0), V.shape(0)});
        float *s = S.mutable_data();
        { py::gil_scoped_release nogil; similarity(v, V.shape(0), V.shape(1), s); }
        return S; }, py::arg("V").noconvert());
}
