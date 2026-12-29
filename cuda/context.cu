// Memory, errors and the Gaussian pyramid ([1 4 6 4 1] / 16, then each second pixel).
#include <algorithm>
#include <memory>

#include "api.h"

namespace stereotrail {

thread_local std::string last_error;

void* Buffer::reserve(size_t wanted) {
    if (wanted > bytes) {
        cudaFree(data);
        data = nullptr;
        bytes = 0;
        check(cudaMalloc(&data, wanted));
        bytes = wanted;
    }
    return data;
}

Buffer::~Buffer() { cudaFree(data); }

namespace {

__global__ void widen(const unsigned char* in, Image out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < out.width * out.height) out.data[i] = static_cast<float>(in[i]);
}

__global__ void halve_rows(Image in, Image out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out.width || y >= out.height) return;
    const int c = 2 * x;
    const int last = in.width - 1;
    out.data[y * out.width + x] =
        (in.at(max(c - 2, 0), y) + 4.0f * in.at(max(c - 1, 0), y) + 6.0f * in.at(c, y) +
         4.0f * in.at(min(c + 1, last), y) + in.at(min(c + 2, last), y)) /
        16.0f;
}

__global__ void halve_columns(Image in, Image out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out.width || y >= out.height) return;
    const int r = 2 * y;
    const int last = in.height - 1;
    out.data[y * out.width + x] =
        (in.at(x, max(r - 2, 0)) + 4.0f * in.at(x, max(r - 1, 0)) + 6.0f * in.at(x, r) +
         4.0f * in.at(x, min(r + 1, last)) + in.at(x, min(r + 2, last))) /
        16.0f;
}

dim3 tiles(int width, int height) { return dim3((width + 31) / 32, (height + 7) / 8); }

void build_levels(Context& context, Pyramid& pyramid) {
    for (int l = 1; l < pyramid.levels; ++l) {
        const Image in = pyramid.level[l - 1];
        const Image out = pyramid.level[l];
        const Image rows{static_cast<float*>(context.rows.reserve(
                             sizeof(float) * out.width * in.height)),
                         out.width, in.height};
        halve_rows<<<tiles(rows.width, rows.height), dim3(32, 8)>>>(in, rows);
        halve_columns<<<tiles(out.width, out.height), dim3(32, 8)>>>(rows, out);
    }
}

}  // namespace
}  // namespace stereotrail

using namespace stereotrail;

const char* st_error() { return last_error.c_str(); }

Context* st_context_create() {
    int devices = 0;
    const cudaError_t status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess || devices == 0) {
        last_error = "no CUDA device";
        return nullptr;
    }
    return new Context;
}

void st_context_destroy(Context* context) { delete context; }

Pyramid* st_pyramid_create(int width, int height, int levels) {
    if (levels < 1 || levels > kMaxLevels) {
        last_error = "bad number of pyramid levels";
        return nullptr;
    }
    auto pyramid = std::make_unique<Pyramid>();
    pyramid->levels = levels;
    for (int l = 0; l < levels; ++l) {
        Image& image = pyramid->level[l];
        image = {nullptr, width, height};
        const cudaError_t status = cudaMalloc(&image.data, sizeof(float) * width * height);
        if (status != cudaSuccess) {
            last_error = cudaGetErrorString(status);
            pyramid->levels = l;
            st_pyramid_destroy(pyramid.release());
            return nullptr;
        }
        width = (width + 1) / 2;
        height = (height + 1) / 2;
    }
    return pyramid.release();
}

void st_pyramid_destroy(Pyramid* pyramid) {
    if (!pyramid) return;
    for (int l = 0; l < pyramid->levels; ++l) cudaFree(pyramid->level[l].data);
    delete pyramid;
}

int st_pyramid_build_u8(Context* context, Pyramid* pyramid, const std::uint8_t* image) {
    return guarded([&] {
        const Image base = pyramid->level[0];
        const int count = base.width * base.height;
        auto* bytes = static_cast<unsigned char*>(context->upload.reserve(count));
        check(cudaMemcpy(bytes, image, count, cudaMemcpyHostToDevice));
        widen<<<(count + 255) / 256, 256>>>(bytes, base);
        build_levels(*context, *pyramid);
        finish();
    });
}

int st_pyramid_build_f32(Context* context, Pyramid* pyramid, const float* image) {
    return guarded([&] {
        const Image base = pyramid->level[0];
        check(cudaMemcpy(base.data, image, sizeof(float) * base.width * base.height,
                         cudaMemcpyHostToDevice));
        build_levels(*context, *pyramid);
        finish();
    });
}

int st_pyramid_download(const Pyramid* pyramid, int level, float* out) {
    return guarded([&] {
        if (level < 0 || level >= pyramid->levels) throw std::runtime_error("no such level");
        const Image image = pyramid->level[level];
        check(cudaMemcpy(out, image.data, sizeof(float) * image.width * image.height,
                         cudaMemcpyDeviceToHost));
    });
}
