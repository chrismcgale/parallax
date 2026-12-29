// Shared types of the front end. Each kernel repeats the arithmetic of the CPU code in
// src/stereotrail, in single precision. Positions stay in double precision.
#pragma once

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace stereotrail {

constexpr int kMaxLevels = 8;

// Row-major float image without padding.
struct Image {
    float* data;
    int width;
    int height;

    __device__ float at(int x, int y) const { return data[y * width + x]; }
};

struct Pyramid {
    Image level[kMaxLevels];
    int levels;
};

// Grows and never shrinks, so that a steady sequence allocates one time.
struct Buffer {
    void* data = nullptr;
    size_t bytes = 0;

    void* reserve(size_t wanted);
    ~Buffer();
};

struct Context {
    Buffer upload, products, rows, score, points, guess, position, error;
};

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Launch errors and execution errors of the last kernel.
inline void finish() {
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}

// Value at column x + fx and row y + fy, with 0 <= fx, fy < 1.
__device__ inline float bilinear(const Image& image, int x, int y, float fx, float fy) {
    const float* p = image.data + y * image.width + x;
    const float top = p[0] * (1.0f - fx) + p[1] * fx;
    const float bottom = p[image.width] * (1.0f - fx) + p[image.width + 1] * fx;
    return top * (1.0f - fy) + bottom * fy;
}

// Sum over the 32 lanes of a warp. Each lane gets the result.
__device__ inline float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

}  // namespace stereotrail
