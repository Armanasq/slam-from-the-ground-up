// What maps.cpp and maps_cuda.cu hand to Python: the voxels of a map in tiles (core/tiles.h) as two arrays.
#pragma once
#include "core/tiles.h"
#include <pybind11/numpy.h>

namespace maps {

// The keys, sorted, and log-odds of the voxels seen.
inline pybind11::tuple sorted_voxels(std::vector<Tile> &tiles) {
    size_t n;
    {
        pybind11::gil_scoped_release nogil;
        n = sort_tiles(tiles);
    }
    pybind11::array_t<int64_t> keys(n);
    pybind11::array_t<float> values(n);
    int64_t *K = keys.mutable_data();
    float *L = values.mutable_data();
    {
        pybind11::gil_scoped_release nogil;
        write_voxels(tiles, K, L);
    }
    return pybind11::make_tuple(keys, values);
}

}  // namespace maps
