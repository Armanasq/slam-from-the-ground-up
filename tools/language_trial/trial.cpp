// bal_blocks and Hamming distances in C++17. The algorithm, step for step, is the one in trial.c, trial.rs and trial.go.
#include <cstdint>
#include <cstring>
#include <type_traits>

extern "C" void nothing(int64_t, const double *, const double *, const double *, const double *, double *, double *,
                        double *) {}

// Two doubles that are worked on at once (GCC and Clang; SSE2, which every x86-64 has). GCC 11 does not find by itself
// that two observations can share one instruction, LLVM does, so here it is written out.
using Pair = double __attribute__((vector_size(16)));

// One number of this observation (V = double), or of this one and the next, `step` numbers on (V = Pair).
template <class V> static inline V get(const double *p, int step) {
    if constexpr (std::is_same_v<V, Pair>) return Pair{p[0], p[step]};
    else return p[0];
}
static inline void put(double *p, int, double v) { *p = v; }
static inline void put(double *p, int step, Pair v) { p[0] = v[0]; p[step] = v[1]; }

template <class V> static inline __attribute__((always_inline))
void block(const double *__restrict__ T_, const double *__restrict__ X, const double *__restrict__ c,
           const double *__restrict__ z, double *__restrict__ r, double *__restrict__ Jc, double *__restrict__ Jp) {
    V T[12];
    for (int i = 0; i < 12; ++i) T[i] = get<V>(T_ + i, 16);
    const V x = get<V>(X, 3), y = get<V>(X + 1, 3), w = get<V>(X + 2, 3);
    const V f = get<V>(c, 3), k1 = get<V>(c + 1, 3), k2 = get<V>(c + 2, 3);
    const auto row = [&](int i) { return T[4 * i] * x + T[4 * i + 1] * y + T[4 * i + 2] * w + T[4 * i + 3]; };
    const V iz = 1.0 / row(2), p[2] = {-row(0) * iz, -row(1) * iz};
    const V r2 = p[0] * p[0] + p[1] * p[1], rad = 1.0 + k1 * r2 + k2 * r2 * r2, g = 2.0 * (k1 + 2.0 * k2 * r2);
    const V off = f * (g * p[0] * p[1]);
    const V D[2][2] = {{f * (rad + g * p[0] * p[0]), off}, {off, f * (rad + g * p[1] * p[1])}};
    for (int i = 0; i < 2; ++i) {
        const V a0 = -D[i][0] * iz, a1 = -D[i][1] * iz, a2 = -(D[i][0] * p[0] + D[i][1] * p[1]) * iz;
        const auto col = [&](int j) { return a0 * T[j] + a1 * T[4 + j] + a2 * T[8 + j]; };
        const V b0 = col(0), b1 = col(1), b2 = col(2);
        const V J[9] = {b0, b1, b2, b2 * y - b1 * w, b0 * w - b2 * x, b1 * x - b0 * y,
                        rad * p[i], f * r2 * p[i], f * r2 * r2 * p[i]};
        put(r + i, 2, f * rad * p[i] - get<V>(z + i, 2));
        for (int j = 0; j < 9; ++j) put(Jc + 9 * i + j, 18, J[j]);
        for (int j = 0; j < 3; ++j) put(Jp + 3 * i + j, 6, J[j]);
    }
}

// T (m, 4, 4), X (m, 3), c (m, 3), z (m, 2) -> r (m, 2), Jc (m, 2, 9), Jp (m, 2, 3)
extern "C" void bal_blocks_plain(int64_t m, const double *T, const double *X, const double *c, const double *z,
                                 double *r, double *Jc, double *Jp) {
    for (int64_t k = 0; k < m; ++k)
        block<double>(T + 16 * k, X + 3 * k, c + 3 * k, z + 2 * k, r + 2 * k, Jc + 18 * k, Jp + 6 * k);
}

extern "C" void bal_blocks(int64_t m, const double *T, const double *X, const double *c, const double *z, double *r,
                           double *Jc, double *Jp) {
    int64_t k = 0;
    for (; k + 2 <= m; k += 2)
        block<Pair>(T + 16 * k, X + 3 * k, c + 3 * k, z + 2 * k, r + 2 * k, Jc + 18 * k, Jp + 6 * k);
    if (k < m) bal_blocks_plain(1, T + 16 * k, X + 3 * k, c + 3 * k, z + 2 * k, r + 2 * k, Jc + 18 * k, Jp + 6 * k);
}

static inline uint64_t word(const uint8_t *p) {
    uint64_t x;
    std::memcpy(&x, p, 8);                               // a descriptor need not be aligned to 8 bytes
    return x;
}

// a (n, 32), b (m, 32) -> out (n, m)
extern "C" __attribute__((target_clones("popcnt", "default")))
void hamming(int64_t n, int64_t m, const uint8_t *__restrict__ a, const uint8_t *__restrict__ b,
             int32_t *__restrict__ out) {
    for (int64_t i = 0; i < n; ++i, a += 32) {
        const uint64_t x[4] = {word(a), word(a + 8), word(a + 16), word(a + 24)};
        for (int64_t j = 0; j < m; ++j) {
            const uint8_t *q = b + 32 * j;
            *out++ = __builtin_popcountll(x[0] ^ word(q)) + __builtin_popcountll(x[1] ^ word(q + 8)) +
                     __builtin_popcountll(x[2] ^ word(q + 16)) + __builtin_popcountll(x[3] ^ word(q + 24));
        }
    }
}
