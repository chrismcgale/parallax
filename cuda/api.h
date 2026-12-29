// C interface for ctypes (src/parallax/cuda.py). A function that can fail returns 0 on
// success. st_error() then gives the reason of the last failure.
#pragma once

#include <cstdint>

#include "common.cuh"

extern "C" {

const char* st_error();
parallax::Context* st_context_create();
void st_context_destroy(parallax::Context* context);

parallax::Pyramid* st_pyramid_create(int width, int height, int levels);
void st_pyramid_destroy(parallax::Pyramid* pyramid);
int st_pyramid_build_u8(parallax::Context* context, parallax::Pyramid* pyramid,
                        const std::uint8_t* image);
int st_pyramid_build_f32(parallax::Context* context, parallax::Pyramid* pyramid,
                         const float* image);
int st_pyramid_download(const parallax::Pyramid* pyramid, int level, float* out);

int st_corner_score(parallax::Context* context, const parallax::Pyramid* pyramid,
                    int radius, float* out);

// points, guess and position are count pairs (x, y). error is below 0 for a failed track.
int st_track(parallax::Context* context, const parallax::Pyramid* first,
             const parallax::Pyramid* second, int count, const double* points,
             const double* guess, int radius, int iterations, double* position, double* error);

// disparity is NaN where no reliable match exists.
int st_match(parallax::Context* context, const parallax::Pyramid* left,
             const parallax::Pyramid* right, int count, const double* points, int radius,
             int max_disparity, double max_cost, double uniqueness, double* disparity);

}  // extern "C"

namespace parallax {

extern thread_local std::string last_error;

template <typename F>
int guarded(F&& body) {
    try {
        body();
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
        return 1;
    }
}

}  // namespace parallax
