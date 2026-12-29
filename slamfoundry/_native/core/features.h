// Hamming distances between binary descriptors, and the two nearest of each, without Python: features.cpp binds them for
// slamfoundry.features.hamming and nearest. Descriptors are rows of w bytes, row by row and without gaps, at any alignment. distances
// writes n x m numbers to out. nearest_two writes the columns and the distances of the two nearest rows of b for every row of a, n x 2
// numbers each, the lower column first where two are equal; b needs at least 2 rows, and d is m numbers of work. Sizes and pointers
// are the caller's: nothing is checked. Needs GCC or Clang.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace features {

inline uint64_t word(const uint8_t *p) {
    uint64_t x;                                              // memcpy: a descriptor row need not be aligned to 8 bytes
    std::memcpy(&x, p, 8);
    return x;
}

#if defined(__GNUC__)
#define FEATURES_INLINE inline __attribute__((always_inline))   // into each of the clones below, with their instructions
#else
#define FEATURES_INLINE inline
#endif

// Eight bytes at a time.
FEATURES_INLINE void rows(const uint8_t *a, const uint8_t *b, int32_t *out, std::ptrdiff_t n, std::ptrdiff_t m, std::ptrdiff_t w) {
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
FEATURES_INLINE void two(const uint8_t *a, const uint8_t *b, int32_t *d, int64_t *idx, int32_t *dist, std::ptrdiff_t n,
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

}  // namespace features
