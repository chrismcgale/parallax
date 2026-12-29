// C interface for ctypes (src/stereotrail/cuda.py). A function that can fail returns 0 on
// success. st_error() then gives the reason of the last failure.
#pragma once

#include <cstdint>

#include "common.cuh"

extern "C" {

const char* st_error();
stereotrail::Context* st_context_create();
void st_context_destroy(stereotrail::Context* context);

stereotrail::Pyramid* st_pyramid_create(int width, int height, int levels);
void st_pyramid_destroy(stereotrail::Pyramid* pyramid);
int st_pyramid_build_u8(stereotrail::Context* context, stereotrail::Pyramid* pyramid,
                        const std::uint8_t* image);
int st_pyramid_build_f32(stereotrail::Context* context, stereotrail::Pyramid* pyramid,
                         const float* image);
int st_pyramid_download(const stereotrail::Pyramid* pyramid, int level, float* out);

int st_corner_score(stereotrail::Context* context, const stereotrail::Pyramid* pyramid,
                    int radius, float* out);

// points, guess and position are count pairs (x, y). error is below 0 for a failed track.
int st_track(stereotrail::Context* context, const stereotrail::Pyramid* first,
             const stereotrail::Pyramid* second, int count, const double* points,
             const double* guess, int radius, int iterations, double* position, double* error);

// disparity is NaN where no reliable match exists.
int st_match(stereotrail::Context* context, const stereotrail::Pyramid* left,
             const stereotrail::Pyramid* right, int count, const double* points, int radius,
             int max_disparity, double max_cost, double uniqueness, double* disparity);

}  // extern "C"

namespace stereotrail {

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

}  // namespace stereotrail
