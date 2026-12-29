"""Time of each stage and of the whole odometry, on the CPU and with CUDA.

The default input is the rendered town with the image size of the OAK-D Lite (640 x 480): the
first frames of the reference drive. The script renders the frames one time and keeps them in
~/.cache/parallax. With --data it reads a rendered drive instead. The times do not include the
read of the images. "wait for CPU" is the part of a frame in which the main thread was ready to
run, but other programs had the cores (Linux run queue).

With --rate, each frame starts on a fixed clock, as with a camera. The CPU and the GPU are
then idle between frames and can go to a lower clock, so the times are usually longer.

    taskset -c 0-3 uv run python scripts/bench.py --frames 200
    taskset -c 0-3 uv run python scripts/bench.py --data ~/.cache/parallax/town \
        --devices cuda --rate 20
"""

import argparse
import gc
import os
import platform
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numba
import numpy as np

from parallax import frontend, metrics, render, se3, sequence, world
from parallax.camera import StereoCamera
from parallax.image import to_gray
from parallax.odometry import Config, Odometry

# The focal length is near that of the OAK-D Lite. The baseline is that of the reference drive
# (0.5 m), not 7.5 cm, because the town is much larger than a room.
CAMERA = StereoCamera(640, 480, 430.0, 430.0, 319.5, 239.5, 0.5)
STAGES = ("pyramid", "detect", "track", "match")
SOLVERS = ("pose", "bundle adj.")
BUDGET_MS = 50.0  # one frame at 20 frames each second
WARM_UP = 10  # frames that the statistics do not use


def gpu_state() -> str:
    query = "name,utilization.gpu,memory.used,power.draw"
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "nvidia-smi is not available"  # Jetson has tegrastats


def waited() -> float:
    """Time that this thread was ready to run but had no CPU [s]. Linux only, else 0."""
    try:
        return int(Path("/proc/thread-self/schedstat").read_text().split()[1]) * 1e-9
    except (OSError, IndexError):
        return 0.0


def timed(target, spent: dict, names: dict) -> SimpleNamespace:
    """The functions of `target`, with the time of each call added to spent[name]."""

    def wrap(attribute, name):
        function = getattr(target, attribute)

        def call(*args, **options):
            start = time.perf_counter()
            result = function(*args, **options)
            spent[name] += time.perf_counter() - start
            return result

        return call

    return SimpleNamespace(**{key: wrap(key, name) for key, name in names.items()})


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


def measure(camera, images, config: Config, rate: float):
    """Times [ms] of all frames (stages, front end, solvers, CPU wait, total) and the poses."""
    odometry = Odometry(camera, config)
    spent = defaultdict(float)
    odometry.front = timed(odometry.front, spent, {stage: stage for stage in STAGES})
    solvers = SimpleNamespace(estimate=odometry._estimate, solve=odometry._solve)
    solvers = timed(solvers, spent, {"estimate": "pose", "solve": "bundle adj."})
    odometry._estimate, odometry._solve = solvers.estimate, solvers.solve
    rows, features = [], []
    gc.collect()
    gc.freeze()  # as run.run does
    clock = time.perf_counter()
    for index, (left, right) in enumerate(images):
        if rate:
            time.sleep(max(0.0, clock + index / rate - time.perf_counter()))
        spent.clear()
        before = waited()
        start = time.perf_counter()
        frame = odometry.process(left, right)
        total = time.perf_counter() - start
        delay = waited() - before
        front = sum(spent[s] for s in STAGES)
        rows.append([spent[s] for s in STAGES] + [front] + [spent[s] for s in SOLVERS]
                    + [delay, total])
        features.append(len(frame.ids))
    return 1000 * np.array(rows), np.array(odometry.trajectory), np.mean(features)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--cache", type=Path,
                        default=sequence.default_path().parent / "bench-640x480.npz")
    parser.add_argument("--data", type=Path, help="folder of a rendered drive, not the cache")
    parser.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    parser.add_argument("--solver", default="native", choices=["native", "reference"])
    parser.add_argument("--rate", type=float, default=0.0, help="frames each second, 0: no wait")
    parser.add_argument("--window", type=int, default=8,
                        help="poses in the bundle adjustment, 0 for none")
    args = parser.parse_args()
    if args.data:
        drive = sequence.Sequence(args.data)
        count = min(args.frames, len(drive))
        camera = drive.camera
        images = [drive.images(k) for k in range(count)]
        truth = drive.poses[:count]
    else:
        camera = CAMERA
        images, truth = inputs(args.cache, args.frames)

    print(f"{platform.machine()}, {len(os.sched_getaffinity(0))} cores, "
          f"{numba.get_num_threads()} numba threads")
    print(f"{camera.width} x {camera.height}, {len(images)} frames, "
          f"first {WARM_UP} not counted, window {args.window}, solver {args.solver}, "
          f"rate {args.rate or 'free'}")
    print(f"load average before: {os.getloadavg()[0]:.1f}")
    print(f"GPU before: {gpu_state()}")
    poses = {}
    if "cuda" in args.devices:
        frontend.make("cuda")  # fail before the CPU run if there is no library
    for device in args.devices:
        config = Config(device=device, window=args.window, solver=args.solver)
        times, poses[device], features = measure(camera, images, config, args.rate)
        counted = times[WARM_UP:]
        final = metrics.position_error(truth, poses[device])[-1]
        length = np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1).sum()
        print(f"\n{device}: {features:.0f} features for each frame, final position error "
              f"{final:.3f} m after {length:.1f} m")
        print("  [ms]           median     95th     99th  largest")
        names = (*STAGES, "front end", *SOLVERS, "wait for CPU", "odometry")
        for name, column in zip(names, counted.T, strict=True):
            values = (*np.percentile(column, (50, 95, 99)), column.max())
            print(f"  {name:13s}" + "".join(f"{v:9.2f}" for v in values))
        total = counted[:, -1]
        print(f"  frames over {BUDGET_MS:.0f} ms: {np.sum(total > BUDGET_MS)} of {len(total)}; "
              f"largest of the first {WARM_UP} frames: {times[:WARM_UP, -1].max():.1f} ms")
    print(f"\nload average after: {os.getloadavg()[0]:.1f}")
    print(f"GPU after: {gpu_state()}")
    if len(poses) == 2:
        difference = np.linalg.norm(poses["cuda"][:, :3, 3] - poses["cpu"][:, :3, 3], axis=1)
        print(f"largest distance between the two trajectories: {difference.max():.4f} m")


if __name__ == "__main__":
    main()
