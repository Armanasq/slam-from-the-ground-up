// Chapter 37 from scratch: the part that runs on the card.
// scratch.py builds this file and calls the extern "C" functions.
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

__global__ void who_kernel(int n, int *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 100 * blockIdx.x + threadIdx.x;
}

extern "C" void who(int n, int per_block, int *out) {
    int *d;
    check(cudaMalloc(&d, n * sizeof(int)));
    int blocks = (n + per_block - 1) / per_block;
    who_kernel<<<blocks, per_block>>>(n, d);
    check(cudaMemcpy(out, d, n * sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaFree(d));
}

__global__ void nearest_kernel(const u64 *a, const u64 *b,
                               int n, int m, int *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int best = 1 << 30, at = -1;
    for (int j = 0; j < m; ++j) {
        int d = 0;
        for (int w = 0; w < 4; ++w)
            d += __popcll(a[4 * i + w] ^ b[4 * j + w]);
        if (d < best) best = d, at = j;
    }
    out[2 * i] = at;
    out[2 * i + 1] = best;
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

template <class T>
__global__ void spin_kernel(int n, int steps, T *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T x = T(i) / n;
    for (int k = 0; k < steps; ++k) x = x * T(0.999) + T(0.001);
    out[i] = x;
}

template <class T>
double spin(int n, int steps) {
    T *d;
    check(cudaMalloc(&d, n * sizeof(T)));
    double t = now();
    spin_kernel<T><<<(n + 127) / 128, 128>>>(n, steps, d);
    check(cudaDeviceSynchronize());
    t = now() - t;
    check(cudaFree(d));
    return t;
}

extern "C" double spin_float(int n, int k) { return spin<float>(n, k); }

extern "C" double spin_double(int n, int k) { return spin<double>(n, k); }

__global__ void sum_float_kernel(const float *x, int n, float *s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(s, x[i]);
}

__global__ void sum_fixed_kernel(const float *x, int n, u64 *s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(s, u64(llrint(double(x[i]) * 4294967296.0)));
}

extern "C" void sum_float(const float *x, int n, float *out) {
    float *d, *s;
    check(cudaMalloc(&d, 4L * n));
    check(cudaMalloc(&s, 4));
    check(cudaMemset(s, 0, 4));
    check(cudaMemcpy(d, x, 4L * n, cudaMemcpyHostToDevice));
    sum_float_kernel<<<(n + 127) / 128, 128>>>(d, n, s);
    check(cudaMemcpy(out, s, 4, cudaMemcpyDeviceToHost));
    check(cudaFree(d));
    check(cudaFree(s));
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
