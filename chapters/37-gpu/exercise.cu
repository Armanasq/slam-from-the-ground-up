// Chapter 37, the reader's lab: the part that runs on the card. Write the two kernels where #error stands; the functions
// that copy the data and launch them are done. exercise.py builds this file.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

using u64 = unsigned long long;

void check(cudaError_t e) {
    if (e == cudaSuccess) return;
    fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e));
    exit(1);
}

// a: n descriptors, b: m descriptors, each 4 words of 64 bits, one after the other. Thread i writes the index of the row of b
// nearest to row i of a to out[2 i], and the distance to out[2 i + 1]. Of equal distances the lower index wins.
__global__ void nearest_kernel(const u64 *a, const u64 *b,
                               int n, int m, int *out) {
#error "nearest_kernel: number the thread from blockIdx, blockDim and threadIdx, return if it is >= n, then loop over b"
}

double now() {
    using namespace std::chrono;
    auto t = steady_clock::now().time_since_epoch();
    return duration<double, std::milli>(t).count();
}

// ms: copy in, launch alone, launch until finished, copy out
extern "C" void nearest(const u64 *a, const u64 *b, int n, int m,
                        int *out, double *ms) {
    u64 *da, *db;
    int *dout;
    size_t na = 32L * n, nb = 32L * m, no = 8L * n;
    check(cudaMalloc(&da, na));
    check(cudaMalloc(&db, nb));
    check(cudaMalloc(&dout, no));
    double t0 = now();
    check(cudaMemcpy(da, a, na, cudaMemcpyHostToDevice));
    check(cudaMemcpy(db, b, nb, cudaMemcpyHostToDevice));
    check(cudaDeviceSynchronize());
    double t1 = now();
    nearest_kernel<<<(n + 127) / 128, 128>>>(da, db, n, m, dout);
    double t2 = now();
    check(cudaDeviceSynchronize());
    double t3 = now();
    check(cudaMemcpy(out, dout, no, cudaMemcpyDeviceToHost));
    double t4 = now();
    ms[0] = t1 - t0, ms[1] = t2 - t1, ms[2] = t3 - t1, ms[3] = t4 - t3;
    check(cudaFree(da));
    check(cudaFree(db));
    check(cudaFree(dout));
}

// Adds x[0..n-1] to *s in units of 2^-32, one term per thread (eq-gpu-fixed).
__global__ void sum_fixed_kernel(const float *x, int n, u64 *s) {
#error "sum_fixed_kernel: turn x[i] into units with llrint(double(x[i]) * 4294967296.0), then atomicAdd"
}

extern "C" void sum_fixed(const float *x, int n, long long *out) {
    float *d;
    u64 *s;
    check(cudaMalloc(&d, 4L * n));
    check(cudaMalloc(&s, 8));
    check(cudaMemset(s, 0, 8));
    check(cudaMemcpy(d, x, 4L * n, cudaMemcpyHostToDevice));
    sum_fixed_kernel<<<(n + 127) / 128, 128>>>(d, n, s);
    check(cudaMemcpy(out, s, 8, cudaMemcpyDeviceToHost));
    check(cudaFree(d));
    check(cudaFree(s));
}
