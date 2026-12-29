// Pyramidal Lucas-Kanade tracker, as klt._track. One warp tracks one point: the lanes share
// the pixels of the patch and add their sums with shuffles.
#include "api.h"

namespace stereotrail {
namespace {

constexpr int kMaxRadius = 10;
constexpr int kLanes = 32;
constexpr int kPerLane = ((2 * kMaxRadius + 1) * (2 * kMaxRadius + 1) + kLanes - 1) / kLanes;

struct Point {
    double x, y;
};

// An image coordinate as an integer part and a fraction.
struct Split {
    int whole;
    float part;

    __device__ explicit Split(double value)
        : whole(static_cast<int>(floor(value))), part(static_cast<float>(value - floor(value))) {}
};

// Sample at (x.whole + dx + x.part, ...) that repeats the edge pixels outside the image.
__device__ float sample(const Image& image, const Split& x, int dx, const Split& y, int dy) {
    int i = x.whole + dx;
    int j = y.whole + dy;
    float fx = x.part;
    float fy = y.part;
    if (i < 0) {
        i = 0;
        fx = 0.0f;
    } else if (i >= image.width - 2 && (i > image.width - 2 || fx > 0.999f)) {
        i = image.width - 2;
        fx = 0.999f;
    }
    if (j < 0) {
        j = 0;
        fy = 0.0f;
    } else if (j >= image.height - 2 && (j > image.height - 2 || fy > 0.999f)) {
        j = image.height - 2;
        fy = 0.999f;
    }
    return bilinear(image, i, j, fx, fy);
}

__device__ bool centre_inside(const Image& image, double x, double y) {
    return x >= 1 && x < image.width - 1 && y >= 1 && y < image.height - 1;
}

// Improve `guess`, the position in `second` of the patch at (px, py) in `first`.
// Returns the mean absolute difference of the patches, or -1 on failure.
__device__ float track_level(const Image& first, const Image& second, double px, double py,
                             Point& guess, int radius, int iterations) {
    if (!centre_inside(first, px, py)) return -1.0f;
    const int size = 2 * radius + 1;
    const int n = size * size;
    const int lane = threadIdx.x;
    float tmpl[kPerLane], gradient_x[kPerLane], gradient_y[kPerLane];
    const Split sx(px), sy(py);
    float sum = 0.0f, sum_x = 0.0f, sum_y = 0.0f;
    for (int k = lane, m = 0; k < n; k += kLanes, ++m) {
        const int dx = k % size - radius;
        const int dy = k / size - radius;
        tmpl[m] = sample(first, sx, dx, sy, dy);
        gradient_x[m] = 0.5f * (sample(first, sx, dx + 1, sy, dy) -
                                sample(first, sx, dx - 1, sy, dy));
        gradient_y[m] = 0.5f * (sample(first, sx, dx, sy, dy + 1) -
                                sample(first, sx, dx, sy, dy - 1));
        sum += tmpl[m];
        sum_x += gradient_x[m];
        sum_y += gradient_y[m];
    }
    const float mean = warp_sum(sum) / n;
    const float mean_x = warp_sum(sum_x) / n;
    const float mean_y = warp_sum(sum_y) / n;
    float hxx = 0.0f, hxy = 0.0f, hyy = 0.0f;
    for (int k = lane, m = 0; k < n; k += kLanes, ++m) {
        tmpl[m] -= mean;
        gradient_x[m] -= mean_x;
        gradient_y[m] -= mean_y;
        hxx += gradient_x[m] * gradient_x[m];
        hxy += gradient_x[m] * gradient_y[m];
        hyy += gradient_y[m] * gradient_y[m];
    }
    hxx = warp_sum(hxx);
    hxy = warp_sum(hxy);
    hyy = warp_sum(hyy);
    const float det = hxx * hyy - hxy * hxy;
    if (det < 1e-3f) return -1.0f;

    float window[kPerLane];
    float error = -1.0f;
    for (int iteration = 0; iteration < iterations; ++iteration) {
        if (!centre_inside(second, guess.x, guess.y)) return -1.0f;
        const Split gx(guess.x), gy(guess.y);
        float total = 0.0f;
        for (int k = lane, m = 0; k < n; k += kLanes, ++m) {
            window[m] = sample(second, gx, k % size - radius, gy, k / size - radius);
            total += window[m];
        }
        const float window_mean = warp_sum(total) / n;
        float bx = 0.0f, by = 0.0f, absolute = 0.0f;
        for (int k = lane, m = 0; k < n; k += kLanes, ++m) {
            const float difference = window[m] - window_mean - tmpl[m];
            bx += gradient_x[m] * difference;
            by += gradient_y[m] * difference;
            absolute += fabsf(difference);
        }
        bx = warp_sum(bx);
        by = warp_sum(by);
        error = warp_sum(absolute) / n;
        const float dx = (hyy * bx - hxy * by) / det;
        const float dy = (hxx * by - hxy * bx) / det;
        guess.x -= dx;
        guess.y -= dy;
        if (dx * dx + dy * dy < 1e-4f) break;
    }
    return error;
}

__global__ void track_points(Pyramid first, Pyramid second, const Point* points,
                             const Point* guesses, int radius, int iterations, Point* position,
                             double* error) {
    const int k = blockIdx.x;
    const int top = first.levels - 1;
    const double top_scale = 1.0 / (1 << top);
    Point guess{guesses[k].x * top_scale, guesses[k].y * top_scale};
    float e = -1.0f;
    for (int level = top; level >= 0; --level) {
        const double scale = 1.0 / (1 << level);
        Point next = guess;
        e = track_level(first.level[level], second.level[level], points[k].x * scale,
                        points[k].y * scale, next, radius, iterations);
        if (e >= 0.0f) guess = next;  // keep the guess if a coarse level fails near the border
        if (level > 0) {
            guess.x *= 2;
            guess.y *= 2;
        }
    }
    if (threadIdx.x == 0) {
        position[k] = guess;
        error[k] = e;
    }
}

}  // namespace
}  // namespace stereotrail

using namespace stereotrail;

int st_track(Context* context, const Pyramid* first, const Pyramid* second, int count,
             const double* points, const double* guess, int radius, int iterations,
             double* position, double* error) {
    return guarded([&] {
        if (radius < 1 || radius > kMaxRadius) throw std::runtime_error("bad patch radius");
        if (count <= 0) return;
        if (first->levels != second->levels) throw std::runtime_error("levels do not agree");
        const size_t bytes = sizeof(Point) * count;
        auto* from = static_cast<Point*>(context->points.reserve(bytes));
        auto* start = static_cast<Point*>(context->guess.reserve(bytes));
        auto* to = static_cast<Point*>(context->position.reserve(bytes));
        auto* residual = static_cast<double*>(context->error.reserve(sizeof(double) * count));
        check(cudaMemcpy(from, points, bytes, cudaMemcpyHostToDevice));
        check(cudaMemcpy(start, guess, bytes, cudaMemcpyHostToDevice));
        track_points<<<count, kLanes>>>(*first, *second, from, start, radius, iterations, to,
                                        residual);
        finish();
        check(cudaMemcpy(position, to, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(error, residual, sizeof(double) * count, cudaMemcpyDeviceToHost));
    });
}
