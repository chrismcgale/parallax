# The CUDA front end. The Python package loads build/libparallax_cuda.so with ctypes.
cmake_minimum_required(VERSION 3.25)
project(parallax_cuda LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
# The build machine's GPU by default. Jetson Orin is 87.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()
enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

add_library(parallax_cuda SHARED cuda/context.cu cuda/corners.cu cuda/track.cu cuda/stereo.cu)
set_target_properties(parallax_cuda PROPERTIES
    CXX_STANDARD 20 CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
target_compile_options(parallax_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
target_link_libraries(parallax_cuda PRIVATE CUDA::cudart)
