# parallax

Stereo visual odometry: it calculates the path of a camera from the images of a stereo pair. The
corner detection, the tracking and the stereo matching run on the CPU or with CUDA.

![A drive through a rendered town. Top: the left camera with the feature tracks. Bottom left: a map
of points. Bottom right: the true path and the estimated path.](docs/images/drive.webp)

*The odometry on the rendered drive (640 frames, 487 m, 8 times real speed). The images and the
black path come from the renderer. The orange path, the tracks and the map are estimates. This run
uses the CUDA front end and bundle adjustment. The map uses the CPU stereo matcher.*

## Features

- Corners of Shi and Tomasi on a grid, a pyramidal Lucas-Kanade tracker, and disparity along the
  image row with a right-to-left check.
- CUDA kernels for these three steps, with the CPU code as the reference.
- Motion from RANSAC on three-point alignments, then Gauss-Newton on the reprojection error.
- Bundle adjustment on a window of the last 8 poses. The pose solver and the bundle adjustment
  are compiled with numba. Their numpy versions are the reference (`run --reference-solver`).
- A ray caster that renders a town with true depth and true poses.
- A recorder and a loader for an OAK-D Lite.

Loop closure (`loop.py`, `graph.py`) has tests but the `run` command does not use it yet.

## Run time

At 20 frames each second, one stereo pair has 50 ms. The full odometry (CUDA front end, pose
solver, bundle adjustment with a window of 8) stays inside this limit at the 95th and the 99th
percentile.

Hardware: a laptop with an Intel Core Ultra 9 285H and an RTX 5070 Laptop GPU. The program had 4
cores. **The machine was not idle:** other programs ran during all measurements (load average 5
to 11). Each drive has 640 frames of 960 x 360 pixels and approximately 380 features for each
frame. The first 10 frames do not count. The times do not include the read of the images.

| Full odometry, five drives [ms] | Median | 95th | 99th | Largest | Frames over 50 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| One frame each 50 ms (20 frames each second) | 11 to 14 | 14 to 26 | 15 to 32 | 20 to 70 | 3 of 3150 |
| No wait between frames | 7 to 23 | 9 to 26 | 9 to 27 | 10 to 30 | 0 of 3150 |

Each range is from the best drive to the worst drive. The 3 slow frames are all on the last drive,
at the highest load. In that run, a frame waited up to 57 ms for a CPU core. This is not a
real-time system: it cannot promise a largest time.

Each step of the GPU is fast or slow with the power state of the GPU. For example, the tracker
takes approximately 0.6 ms or 10 ms. This is the reason for the large range of the medians.

The solvers are compiled with numba and use one CPU thread. The numpy code is the reference. This
table compares the two on the first 200 frames at 640 x 480 (the image size of the OAK-D Lite),
with the CUDA front end and no wait between frames:

| Median and 95th percentile [ms] | Compiled | numpy reference |
| --- | ---: | ---: |
| Pose solver | 1.8, 2.2 | 7.3, 13 |
| Bundle adjustment | 1.6, 3.0 | 20, 35 |
| Full odometry | 25, 28 | 31, 61 |

In this run the GPU was in its slow state for most frames with the compiled solver, and in its
fast state for most frames with the reference. Thus the solver rows show the change better than
the last row. Before this change, the full odometry had a 95th percentile of 107 to 150 ms.

Without a GPU, the same input takes 38 ms at the median and 48 ms at the 95th percentile, and 5 of
190 frames are over 50 ms. Thus the CPU path has almost no margin.

The bundle adjustment does not run on its own thread. It takes a few milliseconds, so tracking
does not have to continue without it. Also, the result does not depend on the timing.

A full garbage collection of Python added approximately 30 ms to one frame in some runs. `run`
moves the start-up objects out of the collector (`gc.freeze`). Do the same if you call
`Odometry.process` from your own loop.

**Jetson Orin Nano:** nothing here was measured on a Jetson. The kernels compile for its compute
capability (8.7) on the laptop. Its CPU and GPU are much slower, so these times do not apply to
it. Measure with `scripts/bench.py` there. The project needs CMake 3.25 and Python 3.12, which
are newer than the JetPack versions.

```sh
taskset -c 0-3 uv run python scripts/bench.py --frames 200
taskset -c 0-3 uv run python scripts/bench.py --data ~/.cache/parallax/town --frames 640 \
    --devices cuda --rate 20
```

## Accuracy of the compiled solver

`scripts/lockstep.py` gives each input of the compiled solver to the numpy reference too. On four
drives (639 calls of each solver for each drive), the inliers are the same, and the poses differ
by less than 1e-12.

`scripts/accuracy.py` runs the whole odometry with each solver. Round-off differences become
larger when a feature is near a threshold, so the two paths are not identical. On five drives of
approximately 488 m, with three RANSAC seeds each:

- The drift of the two solvers differs by 0.0011 percentage points or less. The seed changes the
  drift by up to 0.011 percentage points.
- The two live paths are at most 26 mm apart.
- No run lost a frame.

## Drift

Drift is the mean error over path segments of 100 m to 400 m (the KITTI odometry measure). Both drives are renders, so these values do not tell you the error
with a real camera. The parameters were set on town A. Town B is a check.

| Variant (CPU front end) | Town A | Town B |
| --- | ---: | ---: |
| Alignment of 3D points only | 0.392 % | 0.380 % |
| With reprojection refinement | 0.131 % | 0.127 % |
| With bundle adjustment | 0.108 % | 0.133 % |

Refinement gives the large gain. Bundle adjustment helps on town A and not on town B. On town A,
the CUDA front end gives the same drift as the CPU: 0.108 % with bundle adjustment.
`scripts/study.py` reproduces the table.

## Install and run

You need Python 3.12 or later and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run parallax render        # the drive: about 10 minutes, 470 MB
uv run parallax run           # CPU
```

For CUDA you also need a CUDA toolkit (13.5 is tested), CMake 3.25 or later and an NVIDIA GPU.

```sh
cmake -S . -B build && cmake --build build -j 4
uv run parallax run --cuda
```

The build targets the GPU of the build machine. For another GPU, give
`-DCMAKE_CUDA_ARCHITECTURES=87` (87 is Jetson Orin). The package loads
`build/libparallax_cuda.so`. `PARALLAX_CUDA_LIB` gives another path.

## Record with an OAK-D Lite

[docs/own-camera/RECORDING.md](docs/own-camera/RECORDING.md) gives the procedure. Add `--cuda` to
the `run` command to use the GPU. The recorder has tests on synthetic files. Nobody ran it with a
camera, so there is no result on real images.

## Limitations

- All results are on rendered images. They have no motion blur, noise model or lens error.
- The CUDA code calculates in single precision. A feature near a threshold can pass on one device
  and fail on the other.
- The CUDA front end waits for the GPU after each step and copies each result to the host.
- The IMU is recorded but not used.

## Tests

```sh
uv run pytest
uv run ruff check
```

The tests compare the code with independent references: the true depth and motion of the renderer,
OpenCV, SciPy and finite differences.

`tests/test_native.py` compares the compiled solvers with the numpy solvers.

`tests/test_cuda.py` compares each CUDA step with the CPU code on rendered images, also with points
outside the image and with an image of odd size. Tracked positions and disparities must agree
within 0.01 pixel for 99 % of the points, and the accept or reject decision for more than 99 %. It
also compares the odometry poses. These tests are skipped without the library or a GPU.
