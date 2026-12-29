// Corner score of Shi and Tomasi, as features.corner_score. The selection of the corners is
// sequential and stays on the CPU (features._select).
#include "api.h"

namespace stereotrail {
namespace {

struct Products {
    float* xx;
    float* xy;
    float* yy;
};

__global__ void gradient_products(Image in, Products out) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= in.width || y >= in.height) return;
    float gx = 0.0f;
    float gy = 0.0f;
    if (x >= 1 && x < in.width - 1 && y >= 1 && y < in.height - 1) {
        gx = 0.5f * (in.at(x + 1, y) - in.at(x - 1, y));
        gy = 0.5f * (in.at(x, y + 1) - in.at(x, y - 1));
    }
    const int i = y * in.width + x;
    out.xx[i] = gx * gx;
    out.xy[i] = gx * gy;
    out.yy[i] = gy * gy;
}

__global__ void box_rows(Products in, Products out, int width, int height, int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float a = 0.0f, b = 0.0f, d = 0.0f;
    if (x >= radius && x < width - radius) {
        for (int k = -radius; k <= radius; ++k) {
            const int i = y * width + x + k;
            a += in.xx[i];
            b += in.xy[i];
            d += in.yy[i];
        }
    }
    const int i = y * width + x;
    out.xx[i] = a;
    out.xy[i] = b;
    out.yy[i] = d;
}

__global__ void box_columns_score(Products rows, float* score, int width, int height,
                                  int radius) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    float value = 0.0f;
    const int margin = 2 * radius;
    if (x >= margin && x < width - margin && y >= margin && y < height - margin) {
        float a = 0.0f, b = 0.0f, d = 0.0f;
        for (int k = -radius; k <= radius; ++k) {
            const int i = (y + k) * width + x;
            a += rows.xx[i];
            b += rows.xy[i];
            d += rows.yy[i];
        }
        const float area = static_cast<float>((2 * radius + 1) * (2 * radius + 1));
        a /= area;
        b /= area;
        d /= area;
        value = 0.5f * (a + d) - sqrtf(0.25f * (a - d) * (a - d) + b * b);
    }
    score[y * width + x] = value;
}

Products products_in(Buffer& buffer, size_t count) {
    auto* data = static_cast<float*>(buffer.reserve(3 * count * sizeof(float)));
    return {data, data + count, data + 2 * count};
}

}  // namespace
}  // namespace stereotrail

using namespace stereotrail;

int st_corner_score(Context* context, const Pyramid* pyramid, int radius, float* out) {
    return guarded([&] {
        const Image image = pyramid->level[0];
        const size_t count = static_cast<size_t>(image.width) * image.height;
        const Products products = products_in(context->products, count);
        const Products rows = products_in(context->rows, count);
        auto* score = static_cast<float*>(context->score.reserve(count * sizeof(float)));
        const dim3 block(32, 8);
        const dim3 grid((image.width + 31) / 32, (image.height + 7) / 8);
        gradient_products<<<grid, block>>>(image, products);
        box_rows<<<grid, block>>>(products, rows, image.width, image.height, radius);
        box_columns_score<<<grid, block>>>(rows, score, image.width, image.height, radius);
        finish();
        check(cudaMemcpy(out, score, count * sizeof(float), cudaMemcpyDeviceToHost));
    });
}
