"""Command line: render the drive, run the odometry, print the drift."""

import argparse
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


def main() -> None:
    parser = argparse.ArgumentParser(prog="stereotrail", description=__doc__)
    parser.add_argument("--data", type=Path, default=sequence.default_path())
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="render the drive")
    render.add_argument("--frames", type=int, default=sequence.FRAMES)
    render.add_argument("--town-seed", type=int, default=3)
    render.add_argument("--drive-seed", type=int, default=4)
    odometry = commands.add_parser("run", help="run the odometry and print the drift")
    odometry.add_argument("--out", type=Path, default=Path("out/run.npz"))
    odometry.add_argument("--no-refine", action="store_true", help="no reprojection refinement")
    odometry.add_argument("--window", type=int, default=8,
                          help="poses in the bundle adjustment, 0 for none")
    odometry.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.command == "render":
        sequence.render_sequence(args.data, args.frames, town_seed=args.town_seed,
                                 drive_seed=args.drive_seed, progress=True)
        return
    drive = sequence.Sequence(args.data)
    config = Config(refine_reprojection=not args.no_refine, window=args.window,
                    seed=args.seed)
    result = run(drive, config)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(result, args.out)
    print(report(drive.poses, result.poses))
    if args.window > 1:
        causal = np.array([f.pose for f in result.frames])
        print(f"without later corrections: {report(drive.poses, causal)}")
    print(
        f"median {1000 * np.median(result.seconds):.0f} ms for each pair; "
        f"lost frames: {sum(f.lost for f in result.frames)}"
    )
