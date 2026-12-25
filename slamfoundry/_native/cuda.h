// What every CUDA kernel here shares: errors that raise, and device memory that is kept between calls.
#pragma once
#include <cuda_runtime.h>
#include <mutex>
#include <stdexcept>
#include <string>

inline void check(cudaError_t e, const char *what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA, ") + what + ": " + cudaGetErrorString(e));
}

// An array on the device. It grows and is not freed between calls: an allocation costs more than a small kernel.
// Never freed at exit either, when the driver may be gone already; the process gives the memory back.
template <class T>
struct Device {
    T *p = nullptr;
    size_t size = 0;

    T *room(size_t n) {
        if (n > size) {
            if (p) check(cudaFree(p), "free");
            p = nullptr, size = 0;
            check(cudaMalloc(&p, n * sizeof(T)), "allocate");
            size = n;
        }
        return p;
    }
    T *put(const T *host, size_t n) {
        room(n);
        check(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice), "copy to the device");
        return p;
    }
    void get(T *host, size_t n) const {                      // waits for the kernels before it, and sees their errors
        check(cudaMemcpy(host, p, n * sizeof(T), cudaMemcpyDeviceToHost), "copy from the device");
    }
};
