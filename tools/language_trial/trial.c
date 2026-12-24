/* bal_blocks and Hamming distances in C. The algorithm, step for step, is the one in trial.cpp, trial.rs and trial.go. */
#include <stdint.h>
#include <string.h>

void nothing(int64_t m, const double *T, const double *X, const double *c, const double *z, double *r, double *Jc,
             double *Jp) {
    (void)m; (void)T; (void)X; (void)c; (void)z; (void)r; (void)Jc; (void)Jp;
}

/* Two doubles that are worked on at once (GCC and Clang; SSE2, which every x86-64 has): see trial.cpp. */
typedef double Pair __attribute__((vector_size(16)));

static inline Pair get(const double *p, int step) { return (Pair){p[0], p[step]}; }
static inline void put(double *p, int step, Pair v) { p[0] = v[0]; p[step] = v[1]; }

/* This observation and the next (s = 1), or this one twice (s = 0). */
static inline __attribute__((always_inline))
void block(int s, const double *restrict T_, const double *restrict X, const double *restrict c, const double *restrict z,
           double *restrict r, double *restrict Jc, double *restrict Jp) {
    Pair T[12];
    for (int i = 0; i < 12; ++i) T[i] = get(T_ + i, 16 * s);
    const Pair x = get(X, 3 * s), y = get(X + 1, 3 * s), w = get(X + 2, 3 * s);
    const Pair f = get(c, 3 * s), k1 = get(c + 1, 3 * s), k2 = get(c + 2, 3 * s);
    const Pair Px = T[0] * x + T[1] * y + T[2] * w + T[3], Py = T[4] * x + T[5] * y + T[6] * w + T[7],
               Pz = T[8] * x + T[9] * y + T[10] * w + T[11];
    const Pair iz = 1.0 / Pz, p[2] = {-Px * iz, -Py * iz};
    const Pair r2 = p[0] * p[0] + p[1] * p[1], rad = 1.0 + k1 * r2 + k2 * r2 * r2, g = 2.0 * (k1 + 2.0 * k2 * r2);
    const Pair off = f * (g * p[0] * p[1]);
    const Pair D[2][2] = {{f * (rad + g * p[0] * p[0]), off}, {off, f * (rad + g * p[1] * p[1])}};
    for (int i = 0; i < 2; ++i) {
        const Pair a0 = -D[i][0] * iz, a1 = -D[i][1] * iz, a2 = -(D[i][0] * p[0] + D[i][1] * p[1]) * iz;
        const Pair b0 = a0 * T[0] + a1 * T[4] + a2 * T[8], b1 = a0 * T[1] + a1 * T[5] + a2 * T[9],
                   b2 = a0 * T[2] + a1 * T[6] + a2 * T[10];
        const Pair J[9] = {b0, b1, b2, b2 * y - b1 * w, b0 * w - b2 * x, b1 * x - b0 * y,
                           rad * p[i], f * r2 * p[i], f * r2 * r2 * p[i]};
        put(r + i, 2 * s, f * rad * p[i] - get(z + i, 2 * s));
        for (int j = 0; j < 9; ++j) put(Jc + 9 * i + j, 18 * s, J[j]);
        for (int j = 0; j < 3; ++j) put(Jp + 3 * i + j, 6 * s, J[j]);
    }
}

/* T (m, 4, 4), X (m, 3), c (m, 3), z (m, 2) -> r (m, 2), Jc (m, 2, 9), Jp (m, 2, 3) */
void bal_blocks(int64_t m, const double *T, const double *X, const double *c, const double *z, double *r, double *Jc,
                double *Jp) {
    int64_t k = 0;
    for (; k + 2 <= m; k += 2)
        block(1, T + 16 * k, X + 3 * k, c + 3 * k, z + 2 * k, r + 2 * k, Jc + 18 * k, Jp + 6 * k);
    if (k < m) block(0, T + 16 * k, X + 3 * k, c + 3 * k, z + 2 * k, r + 2 * k, Jc + 18 * k, Jp + 6 * k);
}

static inline uint64_t word(const uint8_t *p) {
    uint64_t x;
    memcpy(&x, p, 8);                                    /* a descriptor need not be aligned to 8 bytes */
    return x;
}

/* a (n, 32), b (m, 32) -> out (n, m) */
__attribute__((target_clones("popcnt", "default")))
void hamming(int64_t n, int64_t m, const uint8_t *restrict a, const uint8_t *restrict b, int32_t *restrict out) {
    for (int64_t i = 0; i < n; ++i, a += 32) {
        const uint64_t x[4] = {word(a), word(a + 8), word(a + 16), word(a + 24)};
        for (int64_t j = 0; j < m; ++j) {
            const uint8_t *q = b + 32 * j;
            *out++ = __builtin_popcountll(x[0] ^ word(q)) + __builtin_popcountll(x[1] ^ word(q + 8)) +
                     __builtin_popcountll(x[2] ^ word(q + 16)) + __builtin_popcountll(x[3] ^ word(q + 24));
        }
    }
}
