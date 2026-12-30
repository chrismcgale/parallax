---
name: parallax
description: Runbook for parallax, the stereo visual odometry with a CPU and a CUDA front end. Use to run, build, test, time or debug it, or to record from the OAK-D Lite.
---

# parallax runbook

## Run

Use these commands in the repository folder.

```sh
uv run --offline pytest -q && uv run --offline ruff check
cmake -S . -B build && cmake --build build -j 4       # CUDA library
uv run --offline parallax render                   # ~/.cache/parallax/town, about 10 min
uv run --offline parallax run --cuda --out out/run.npz    # --window 0, --no-refine
taskset -c 0-3 uv run --offline python scripts/bench.py --frames 200   # --window 0
taskset -c 0-3 uv run --offline python scripts/study.py               # drift table
taskset -c 0-3 uv run --offline python scripts/accuracy.py DRIVE...    # compiled and reference
taskset -c 0-3 uv run --offline python scripts/lockstep.py DRIVE...    # the same, call by call
taskset -c 0-3 uv run --offline python scripts/make_animation.py      # docs/images/drive.webp
```

Recording: `docs/own-camera/RECORDING.md`. Start the camera only when the owner asks for it.

## Debug and common errors

- `no CUDA library at ...`: build it. The tests in `tests/test_cuda.py` are skipped without it.
- A CUDA test fails after a kernel change: compare one stage at a time with `frontend.CPU`.
- `make_animation.py` also writes `drive.check.png` beside the animation. Do not commit it.
- `scripts/study.py` uses again each result in `out/study`. Delete the folder after a change of the
  algorithm.
- Odometry is lost on each frame of a rendered sequence: make sure that the drive has 640 frames.
  `world.drive(town, n)` puts the full route in `n` frames. Cut the first frames instead.

## Architecture

- `odometry.py` calls the front end through `frontend.make("cpu" | "cuda")`: `pyramid`, `detect`,
  `track`, `match`.
- CPU: `image.py`, `features.py`, `klt.py`, `stereo.py` (numba). This code is the reference.
- CUDA: `cuda/*.cu` with the C interface `cuda/api.h`, loaded by `cuda.py` (ctypes).
  - `context.cu`: memory and pyramid.
  - `corners.cu`: score only. `features.select` picks the corners on the CPU for both devices.
  - `track.cu`: one warp for each point. `klt.track` does the round-trip test for both devices.
  - `stereo.cu`: one block for each point, one thread for each disparity.
- Pose solver and bundle adjustment: `native.py` (numba, one CPU thread, the default).
  `pose.py` and `ba.py` (numpy) are the reference: `Config(solver="reference")` or
  `run --reference-solver`. `tests/test_native.py` compares the two, and
  `scripts/accuracy.py` compares them on whole drives.
- All steps of one frame run in sequence on one thread. There is no solver thread: the solver
  takes a few milliseconds, and a thread would make the result depend on the timing.
- Recorder: `oak.py`, `recording.py`. It does not use the front end.

## Gotchas

- Change the reference solver and `native.py` together.
- `Odometry()` calls `native.warm_up`. The first call after a change of `native.py` compiles the
  kernels, which takes some seconds. numba keeps the result in `__pycache__`.
- The reference solver is slow on a loaded machine. `OPENBLAS_NUM_THREADS=1` did not change its
  BLAS calls in a test: they use one thread.
- A full garbage collection adds approximately 30 ms to one frame. `run.run` and `bench.py` call
  `gc.freeze()` after the start.
- `bench.py` shows "wait for CPU" for each frame. Look there first for a slow frame: other
  programs on the same cores are the usual cause.
- The GPU changes its power state between runs and in a run. A tracker time of 10 ms and not
  0.6 ms is not an error.
- `scripts/bench.py --rate 20` gives the latency with idle time between frames.
- Change the CPU and the CUDA code together. The kernels repeat the CPU arithmetic in float.
- Positions are double in the kernels. A position becomes an integer part and a float fraction.
- Do not use texture filtering: it has 8-bit fractions and does not agree with the CPU.
- Do not change a test tolerance to make a test pass.
- A `Frontend` owns a pool of pyramid memory. Use it from one thread.
- Jetson Orin Nano: build with `-DCMAKE_CUDA_ARCHITECTURES=87` (or on the device). JetPack has
  older CMake and Python than the project needs (CMake 3.25, Python 3.12). Not tested on a Jetson.
- Times are only valid on an idle machine. Record the load average and the GPU load.

## Changelog and decisions

- 2026-12-29: compiled the pose solver and bundle adjustment with numba (`native.py`), and
  vectorized the point bookkeeping in `odometry.py`. Profile before this change (CUDA front end,
  640 x 480): bundle adjustment about 60 ms, pose solver about 20 ms, front end about 5 ms for
  each frame. No CUDA solver: the problem is small (about 500 points, 7 free poses).
- 2026-12-29: results after the change (load average 5 to 11): 95th percentile 14 to 26 ms at 20
  frames each second. See README. No solver thread.
- 2026-12-29: the plan for an own camera (`docs/own-camera`) is stopped. The files stay.
- Added the CUDA front end (corners, tracker, stereo), `--cuda`, `scripts/bench.py`.
