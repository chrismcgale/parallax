"""Command line: render the drive or record from a camera, run the odometry, print the error."""

import argparse
import time
from pathlib import Path

import numpy as np

from . import metrics, sequence
from .odometry import Config
from .run import run, save


def report(truth: np.ndarray, poses: np.ndarray) -> str:
    result = metrics.drift(truth[: len(poses)], poses)
    final = metrics.position_error(truth[: len(poses)], poses)[-1]
    return (
        f"drift {100 * result.translation:.3f} %, "
        f"{np.degrees(result.rotation):.5f} deg/m over {result.segments} segments; "
        f"final position error {final:.2f} m"
    )


def closed_loop_report(poses: np.ndarray) -> str:
    distance, angle, length = metrics.end_error(poses)
    percent = f" ({100 * distance / length:.2f} %)" if length > 0 else ""
    return (
        f"end error {distance:.3f} m{percent}, {np.degrees(angle):.2f} deg "
        f"after an estimated path of {length:.1f} m"
    )


def record(args) -> None:
    from . import oak, recording

    out = args.out or Path("data") / time.strftime("room-%Y%m%d-%H%M%S")
    camera = oak.Oak(args.fps, args.exposure_us, args.iso)
    try:
        writer = recording.Writer(out, camera.calibration, args.fps, camera.info)
        print(f"camera open, IMU: {camera.info['imu']}. Starts in {args.delay:.0f} s.")
        summary = recording.Summary()
        try:
            summary = recording.record(camera.events(), writer, args.seconds, args.delay)
        except KeyboardInterrupt:
            print("stopped")
        finally:
            writer.close()
    finally:
        camera.close()
    print(
        f"{writer.count} pairs in {out}; missed pairs: {summary.missed}; "
        f"IMU samples: {summary.imu_samples}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="parallax", description=__doc__)
    parser.add_argument("--data", type=Path, default=sequence.default_path())
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="render the drive")
    render.add_argument("--frames", type=int, default=sequence.FRAMES)
    render.add_argument("--town-seed", type=int, default=3)
    render.add_argument("--drive-seed", type=int, default=4)
    capture = commands.add_parser("record", help="record from an OAK-D Lite")
    capture.add_argument("--out", type=Path, help="new folder, default data/room-<time>")
    capture.add_argument("--seconds", type=float, default=90.0)
    capture.add_argument("--delay", type=float, default=5.0, help="wait before the recording")
    capture.add_argument("--fps", type=float, default=20.0)
    capture.add_argument("--exposure-us", type=int, default=5000, help="0 for automatic")
    capture.add_argument("--iso", type=int, default=800)
    odometry = commands.add_parser("run", help="run the odometry and print the error")
    odometry.add_argument("--out", type=Path, default=Path("out/run.npz"))
    odometry.add_argument("--no-refine", action="store_true", help="no reprojection refinement")
    odometry.add_argument("--window", type=int, default=8,
                          help="poses in the bundle adjustment, 0 for none")
    odometry.add_argument("--seed", type=int, default=0)
    odometry.add_argument("--cuda", action="store_true",
                          help="corners, tracking and stereo matching on the GPU")
    odometry.add_argument("--reference-solver", action="store_true",
                          help="pose and bundle adjustment in numpy, not compiled")
    args = parser.parse_args()

    if args.command == "render":
        sequence.render_sequence(args.data, args.frames, town_seed=args.town_seed,
                                 drive_seed=args.drive_seed, progress=True)
        return
    if args.command == "record":
        record(args)
        return
    drive = sequence.Sequence(args.data)
    config = Config(refine_reprojection=not args.no_refine, window=args.window,
                    seed=args.seed, device="cuda" if args.cuda else "cpu",
                    solver="reference" if args.reference_solver else "native")
    result = run(drive, config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(result, args.out)
    if drive.poses is None:
        describe = closed_loop_report
        print("no true poses: the error is correct only if the path is a closed loop")
    else:
        def describe(poses):
            return report(drive.poses, poses)
    print(describe(result.poses))
    if args.window > 1:
        causal = np.array([f.pose for f in result.frames])
        print(f"without later corrections: {describe(causal)}")
    print(
        f"median {1000 * np.median(result.seconds):.0f} ms for each pair; "
        f"lost frames: {sum(f.lost for f in result.frames)}"
    )
