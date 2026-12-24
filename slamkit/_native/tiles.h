// What maps.cpp and maps_cuda.cu share: the map while maps.build adds scans to it, in tiles of 4 x 4 x 4 voxels. Most tiles
// that a map touches are more than half full. id of a tile: the key of its first voxel. Inside a tile x takes bits 4 and 5
// of a voxel's place, y bits 2 and 3, z bits 0 and 1. NaN: never seen.
#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <pybind11/numpy.h>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef __CUDACC__
#define ON_BOTH __host__ __device__
#else
#define ON_BOTH
#endif

constexpr int64_t OFF = 1 << 20;                                          // maps.pack: 21 bits per axis
constexpr int64_t LOW = (int64_t(3) << 42) | (3 << 21) | 3;               // the bits of a key inside a tile
constexpr double MAX_WORDS = 1 << 25;                                     // of 64 voxels, in the box that holds a scan: 256 MB

struct Odds {
    float occ, free, lowest, highest;                                     // maps.L_OCC and the other three

    // l <- clamp(l + dl), in float32 as OccupancyMap.integrate does it
    ON_BOTH void step(float &l, float dl) const {
        const float y = (l == l ? l : 0.0f) + dl;
        l = y < lowest ? lowest : y > highest ? highest : y;
    }
};

// A map is changed with the interpreter lock released, so two threads could meet in it. The second one gets an error.
struct Use {
    std::atomic_flag &busy;
    explicit Use(std::atomic_flag &busy) : busy(busy) {
        if (busy.test_and_set()) throw std::runtime_error("this map is in use by another thread");
    }
    ~Use() { busy.clear(); }
};

using Tile = std::pair<int64_t, const float *>;                           // id, 64 values

// The keys, sorted, and log-odds of the voxels seen.
inline pybind11::tuple sorted_voxels(std::vector<Tile> &tiles) {
    size_t n = 0;
    {
        pybind11::gil_scoped_release nogil;
        std::sort(tiles.begin(), tiles.end());
        for (const Tile &t : tiles)
            for (int k = 0; k < 64; ++k) n += t.second[k] == t.second[k];
    }
    pybind11::array_t<int64_t> keys(n);
    pybind11::array_t<float> values(n);
    int64_t *K = keys.mutable_data();
    float *L = values.mutable_data();
    {
        pybind11::gil_scoped_release nogil;
        // the end of the tiles from i on that agree in the bits above these
        auto same = [&](size_t i, int bits) {
            size_t j = i;
            while (j < tiles.size() && tiles[j].first >> bits == tiles[i].first >> bits) ++j;
            return j;
        };
        // every x through all tiles of that x, then every y through all tiles of that x and y, then z
        for (size_t i = 0, slab; i < tiles.size(); i = slab) {
            slab = same(i, 42);
            for (int64_t x = 0; x < 4; ++x)
                for (size_t j = i, column; j < slab; j = column) {
                    column = same(j, 21);
                    for (int64_t y = 0; y < 4; ++y)
                        for (size_t t = j; t < column; ++t)
                            for (int64_t z = 0; z < 4; ++z)
                                if (const float l = tiles[t].second[x << 4 | y << 2 | z]; l == l)
                                    *K++ = tiles[t].first | x << 42 | y << 21 | z, *L++ = l;
                }
        }
    }
    return pybind11::make_tuple(keys, values);
}
