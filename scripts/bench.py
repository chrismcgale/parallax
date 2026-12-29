"""Time of each front end stage and of the whole odometry, on the CPU and with CUDA.

The input is the rendered town with the image size of the OAK-D Lite (640 x 480): the first
frames of the reference drive. No camera is used. The script renders the frames one time and
keeps them in ~/.cache/stereotrail. It also compares the two trajectories with the truth.

    taskset -c 0-3 uv run python scripts/bench.py --frames 120
"""

import argparse
import os
import platform
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numba
import numpy as np

from stereotrail import frontend, metrics, render, se3, sequence, world
from stereotrail.camera import StereoCamera
from stereotrail.image import to_gray
from stereotrail.odometry import Config, Odometry

# The focal length is near that of the OAK-D Lite. The baseline is that of the reference drive
# (0.5 m), not 7.5 cm, because the town is much larger than a room.
CAMERA = StereoCamera(640, 480, 430.0, 430.0, 319.5, 239.5, 0.5)
STAGES = ("pyramid", "detect", "track", "match")
WARM_UP = 10  # frames that the statistics do not use


def gpu_state() -> str:
    query = "name,utilization.gpu,memory.used,power.draw"
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nvidia-smi is not available"  # Jetson has tegrastats


def timed(front, spent: dict) -> SimpleNamespace:
    """The same front end, with the time of each call added to spent[stage]."""

    def wrap(stage):
        function = getattr(front, stage)

        def call(*args, **options):
            start = time.perf_counter()
            result = function(*args, **options)
            spent[stage] += time.perf_counter() - start
            return result

        return call

    return SimpleNamespace(**{stage: wrap(stage) for stage in STAGES})


def inputs(path: Path, frames: int):
    """Stereo pairs and true poses of the first `frames` frames of the drive."""
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            if len(data["poses"]) >= frames:
                return (list(zip(data["left"][:frames], data["right"][:frames], strict=True)),
                        data["poses"][:frames])
    town = world.build_town(3)
    renderer = render.Renderer(town, CAMERA)
    truth = world.drive(town, sequence.FRAMES, 4)[:frames]
    left, right = [], []
    for k in range(frames):
        colour, second, _ = renderer.stereo(truth[k], k)
        left.append(np.round(to_gray(colour)).astype(np.uint8))
        right.append(np.round(to_gray(second)).astype(np.uint8))
    poses = se3.inverse(truth[0]) @ truth
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, left=left, right=right, poses=poses)
    return list(zip(left, right, strict=True)), poses


def measure(images, config: Config):
    odometry = Odometry(CAMERA, config)
    spent = defaultdict(float)
    odometry.front = timed(odometry.front, spent)
    rows, features = [], []
    for left, right in images:
        spent.clear()
        start = time.perf_counter()
        frame = odometry.process(left, right)
        total = time.perf_counter() - start
        rows.append([spent[s] for s in STAGES] + [sum(spent.values()), total])
        features.append(len(frame.ids))
    return 1000 * np.array(rows[WARM_UP:]), np.array(odometry.trajectory), np.mean(features)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--cache", type=Path,
                        default=sequence.default_path().parent / "bench-640x480.npz")
    parser.add_argument("--window", type=int, default=8,
                        help="poses in the bundle adjustment, 0 for none")
    args = parser.parse_args()
    images, truth = inputs(args.cache, args.frames)

    print(f"{platform.machine()}, {len(os.sched_getaffinity(0))} cores, "
          f"{numba.get_num_threads()} numba threads")
    print(f"{CAMERA.width} x {CAMERA.height}, {len(images)} frames, "
          f"first {WARM_UP} not counted, window {args.window}")
    print(f"load average before: {os.getloadavg()[0]:.1f}")
    print(f"GPU before: {gpu_state()}")
    poses = {}
    frontend.make("cuda")  # fail before the CPU run if there is no library
    for device in ("cpu", "cuda"):
        times, poses[device], features = measure(images, Config(device=device, window=args.window))
        final = metrics.position_error(truth, poses[device])[-1]
        length = np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1).sum()
        print(f"\n{device}: {features:.0f} features for each frame, final position error "
              f"{final:.3f} m after {length:.1f} m")
        print("  [ms]        median  95th percentile")
        for name, column in zip((*STAGES, "front end", "odometry"), times.T, strict=True):
            print(f"  {name:10s}{np.median(column):8.2f}{np.percentile(column, 95):8.2f}")
    print(f"\nload average after: {os.getloadavg()[0]:.1f}")
    print(f"GPU after: {gpu_state()}")
    difference = np.linalg.norm(poses["cuda"][:, :3, 3] - poses["cpu"][:, :3, 3], axis=1)
    print(f"largest distance between the two trajectories: {difference.max():.4f} m")


if __name__ == "__main__":
    main()
