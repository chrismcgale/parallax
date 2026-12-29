# stereotrail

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
- Bundle adjustment on a window of the last 8 poses.
- A ray caster that renders a town with true depth and true poses.
- A recorder and a loader for an OAK-D Lite.

Loop closure (`loop.py`, `graph.py`) has tests but the `run` command does not use it yet.

## Run time

The input is the first 200 frames of the rendered drive at 640 x 480, the image size of the OAK-D
Lite. There are 285 features for each frame. The first 10 frames do not count. Hardware: an x86-64
laptop with an RTX 5070 Laptop GPU. The CPU code used 4 cores.

**These times are preliminary.** Other programs used the machine during the runs (load average
3 to 9). Each column is one run.

| Median time for each stereo pair [ms] | CPU | CUDA |
| --- | ---: | ---: |
| Pyramid | 0.48 | 0.14 |
| Corners | 6.5 | 0.90 |
| Tracking | 15 | 0.53 |
| Stereo matching | 27 | 0.39 |
| **Front end** | **50** | **2.0** |
| Full odometry, window of 8 | 82 | 35 |
| Full odometry, no bundle adjustment | 36 | 7.9 |

At 20 frames each second, one pair has 50 ms. With CUDA, the front end is well inside this limit.
The full odometry with bundle adjustment has a median inside the limit, but its 95th percentile
is 120 to 150 ms. Bundle adjustment and the pose solver are Python code on the CPU. Without bundle
adjustment, the 95th percentile is 10 ms.

The corner time with CUDA includes the selection of the corners, which is sequential and stays on
the CPU. The GPU was not idle for all runs.

On these 200 frames, the CPU and CUDA paths with bundle adjustment are at most 4 mm apart. Both
have a final position error of 0.27 m after 157 m. Without bundle adjustment they are at most
22 mm apart.

The Jetson Orin Nano is the next target. The kernels compile for its compute capability (8.7) on
the laptop, but they did not run on a Jetson.

Reproduce a column pair with `scripts/bench.py` (`--window 0` for no bundle adjustment):

```sh
taskset -c 0-3 uv run python scripts/bench.py --frames 200
```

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
uv run stereotrail render        # the drive: about 10 minutes, 470 MB
uv run stereotrail run           # CPU
```

For CUDA you also need a CUDA toolkit (13.5 is tested), CMake 3.25 or later and an NVIDIA GPU.

```sh
cmake -S . -B build && cmake --build build -j 4
uv run stereotrail run --cuda
```

The build targets the GPU of the build machine. For another GPU, give
`-DCMAKE_CUDA_ARCHITECTURES=87` (87 is Jetson Orin). The package loads
`build/libstereotrail_cuda.so`. `STEREOTRAIL_CUDA_LIB` gives another path.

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

`tests/test_cuda.py` compares each CUDA step with the CPU code on rendered images, also with points
outside the image and with an image of odd size. Tracked positions and disparities must agree
within 0.01 pixel for 99 % of the points, and the accept or reject decision for more than 99 %. It
also compares the odometry poses. These tests are skipped without the library or a GPU.
