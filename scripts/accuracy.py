"""Compare the compiled solver with the numpy reference on whole drives and several seeds.

For each drive and each RANSAC seed, the odometry runs two times with the same front end.
The only difference is the solver. The table gives the drift of each run and the largest
distance between the two live trajectories (the pose as each frame gave it).

    taskset -c 0-3 uv run python scripts/accuracy.py ~/.cache/parallax/town* --seeds 0 1 2
"""

import argparse
from pathlib import Path

import numpy as np

from parallax import metrics, sequence
from parallax.odometry import Config
from parallax.run import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drives", type=Path, nargs="+", help="folders of rendered drives")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--device", default="cuda", help="front end: cpu or cuda")
    args = parser.parse_args()

    print("| Drive | Seed | Drift, reference [%] | Drift, compiled [%] | "
          "Rotation, reference [deg/m] | Rotation, compiled [deg/m] | "
          "Final error [m] (ref., comp.) | Largest distance [mm] | Lost (ref., comp.) |")
    print("| --- |" + " ---: |" * 8)
    for path in args.drives:
        drive = sequence.Sequence(path)
        for seed in args.seeds:
            found = {}
            for solver in ("reference", "native"):
                result = run(drive, Config(window=args.window, seed=seed, device=args.device,
                                           solver=solver))
                live = np.array([f.pose for f in result.frames])
                found[solver] = (
                    live,
                    metrics.drift(drive.poses, result.poses),
                    metrics.position_error(drive.poses, result.poses)[-1],
                    sum(f.lost for f in result.frames),
                )
            (a, drift_a, final_a, lost_a), (b, drift_b, final_b, lost_b) = found.values()
            apart = 1000 * np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1).max()
            print(f"| {path.name} | {seed} | {100 * drift_a.translation:.4f} | "
                  f"{100 * drift_b.translation:.4f} | {np.degrees(drift_a.rotation):.6f} | "
                  f"{np.degrees(drift_b.rotation):.6f} | {final_a:.3f}, {final_b:.3f} | "
                  f"{apart:.4f} | {lost_a}, {lost_b} |", flush=True)


if __name__ == "__main__":
    main()
