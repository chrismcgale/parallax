// Disparity along the row, as stereo._match. One block matches one point: each thread takes
// one disparity of the search. The first warp then does the Gauss-Newton steps.
#include "api.h"

namespace stereotrail {
namespace {

constexpr int kMaxRadius = 10;
constexpr int kMaxPatch = (2 * kMaxRadius + 1) * (2 * kMaxRadius + 1);
constexpr int kMaxDisparity = 255;
constexpr int kThreads = 160;
constexpr int kLanes = 32;
constexpr int kPerLane = (kMaxPatch + kLanes - 1) / kLanes;

struct Point {
    double x, y;
};

// A patch position with one integer corner and one fraction for all its pixels.
struct Patch {
    int left, top;
    float fx, fy;

    __device__ Patch(double x, double y, int radius)
        : left(static_cast<int>(floor(x)) - radius),
          top(static_cast<int>(floor(y)) - radius),
          fx(static_cast<float>(x - floor(x))),
          fy(static_cast<float>(y - floor(y))) {}

    __device__ float pixel(const Image& image, int k, int size) const {
        return bilinear(image, left + k % size, top + k / size, fx, fy);
    }
};

// The patch at (x, y) with its mean removed, in shared memory. All threads call this.
__device__ void load_patch(const Image& image, double x, double y, int radius, float* out) {
    const int size = 2 * radius + 1;
    const int n = size * size;
    const Patch patch(x, y, radius);
    for (int k = threadIdx.x; k < n; k += blockDim.x) out[k] = patch.pixel(image, k, size);
    __syncthreads();
    float mean = 0.0f;
    for (int k = 0; k < n; ++k) mean += out[k];
    mean /= n;
    __syncthreads();  // all threads have read the raw values
    for (int k = threadIdx.x; k < n; k += blockDim.x) out[k] -= mean;
    __syncthreads();
}

// Zero-mean sum of absolute differences for each disparity, then the first smallest one.
// All threads call this and each thread gets the result.
__device__ int search(const float* reference, const Image& image, double x, double y, int radius,
                      int direction, int max_disparity, float* costs, int* best) {
    const int size = 2 * radius + 1;
    const int n = size * size;
    for (int d = threadIdx.x; d <= max_disparity; d += blockDim.x) {
        const double xx = x + direction * d;
        if (!(radius + 1 <= xx && xx < image.width - radius - 2)) {
            costs[d] = INFINITY;
            continue;
        }
        const Patch patch(xx, y, radius);
        float mean = 0.0f;
        for (int k = 0; k < n; ++k) mean += patch.pixel(image, k, size);
        mean /= n;
        float cost = 0.0f;
        for (int k = 0; k < n; ++k) {
            cost += fabsf(patch.pixel(image, k, size) - mean - reference[k]);
        }
        costs[d] = cost / n;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float lowest = INFINITY;
        *best = -1;
        for (int d = 0; d <= max_disparity; ++d) {
            if (costs[d] < lowest) {
                lowest = costs[d];
                *best = d;
            }
        }
    }
    __syncthreads();
    const int found = *best;
    __syncthreads();  // all threads have read it before the next search writes it
    return found;
}

__global__ void match_points(Image left, Image right, const Point* points, int radius,
                             int max_disparity, double max_cost, double uniqueness,
                             double* disparity) {
    __shared__ float reference[kMaxPatch];
    __shared__ float other[kMaxPatch];
    __shared__ float costs[kMaxDisparity + 1];
    __shared__ int best;
    __shared__ bool unique;

    const int point = blockIdx.x;
    const double x = points[point].x;
    const double y = points[point].y;
    if (threadIdx.x == 0) disparity[point] = NAN;
    if (!(radius + 2 <= x && x < left.width - radius - 2 && radius + 2 <= y &&
          y < left.height - radius - 2)) {
        return;
    }
    load_patch(left, x, y, radius, reference);
    const int d = search(reference, right, x, y, radius, -1, max_disparity, costs, &best);
    if (d < 0) return;
    if (threadIdx.x == 0) {
        float second = INFINITY;
        for (int k = 0; k <= max_disparity; ++k) {
            if (abs(k - d) > 1) second = fminf(second, costs[k]);
        }
        unique = costs[d] <= static_cast<float>(max_cost) &&
                 costs[d] <= static_cast<float>(uniqueness) * second;
    }
    __syncthreads();
    if (!unique) return;

    // Right-to-left check from the matched patch.
    load_patch(right, x - d, y, radius, other);
    const int back = search(other, left, x - d, y, radius, 1, max_disparity, costs, &best);
    if (back < 0 || abs(back - d) > 1) return;

    // Gauss-Newton on the shift along the row, with the gradient of the left patch.
    if (threadIdx.x >= kLanes) return;
    const int size = 2 * radius + 1;
    const int n = size * size;
    const int lane = threadIdx.x;
    const Patch ahead(x + 1, y, radius);
    const Patch behind(x - 1, y, radius);
    float gradient[kPerLane];
    float sum = 0.0f;
    for (int k = lane, m = 0; k < n; k += kLanes, ++m) {
        gradient[m] = 0.5f * (ahead.pixel(left, k, size) - behind.pixel(left, k, size));
        sum += gradient[m];
    }
    const float mean = warp_sum(sum) / n;
    float hessian = 0.0f;
    for (int k = lane, m = 0; k < n; k += kLanes, ++m) {
        gradient[m] -= mean;
        hessian += gradient[m] * gradient[m];
    }
    hessian = warp_sum(hessian);
    if (hessian < 1e-3f) return;

    double xr = x - d;
    bool converged = false;
    for (int iteration = 0; iteration < 10; ++iteration) {
        if (!(radius + 1 <= xr && xr < right.width - radius - 2)) break;
        const Patch patch(xr, y, radius);
        float window[kPerLane];
        float total = 0.0f;
        for (int k = lane, m = 0; k < n; k += kLanes, ++m) {
            window[m] = patch.pixel(right, k, size);
            total += window[m];
        }
        const float window_mean = warp_sum(total) / n;
        float step = 0.0f;
        for (int k = lane, m = 0; k < n; k += kLanes, ++m) {
            step += gradient[m] * (window[m] - window_mean - reference[k]);
        }
        step = warp_sum(step) / hessian;
        xr -= step;
        if (fabsf(step) < 5e-3f) {
            converged = true;
            break;
        }
    }
    if (lane == 0 && converged && fabs((x - xr) - d) < 1.0 && x - xr > 0.3) {
        disparity[point] = x - xr;
    }
}

}  // namespace
}  // namespace stereotrail

using namespace stereotrail;

int st_match(Context* context, const Pyramid* left, const Pyramid* right, int count,
             const double* points, int radius, int max_disparity, double max_cost,
             double uniqueness, double* disparity) {
    return guarded([&] {
        if (radius < 1 || radius > kMaxRadius) throw std::runtime_error("bad patch radius");
        if (max_disparity < 0 || max_disparity > kMaxDisparity) {
            throw std::runtime_error("bad disparity range");
        }
        if (count <= 0) return;
        auto* from = static_cast<Point*>(context->points.reserve(sizeof(Point) * count));
        auto* out = static_cast<double*>(context->error.reserve(sizeof(double) * count));
        check(cudaMemcpy(from, points, sizeof(Point) * count, cudaMemcpyHostToDevice));
        match_points<<<count, kThreads>>>(left->level[0], right->level[0], from, radius,
                                          max_disparity, max_cost, uniqueness, out);
        finish();
        check(cudaMemcpy(disparity, out, sizeof(double) * count, cudaMemcpyDeviceToHost));
    });
}
