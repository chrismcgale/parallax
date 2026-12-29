"""Give each call of the compiled solver to the numpy reference too, and compare the results.

The odometry runs with the compiled solver. Each call has the same input for both solvers, so a
difference is not the sum of earlier differences.

    taskset -c 0-3 uv run python scripts/lockstep.py ~/.cache/parallax/town-b --seed 2
"""

import argparse
import copy
from pathlib import Path

import numpy as np

from parallax import ba, pose, se3, sequence
from parallax.odometry import Config, Odometry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("drives", type=Path, nargs="+", help="folders of rendered drives")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda", help="front end: cpu or cuda")
    parser.add_argument("--every", type=int, default=1, help="compare one call of bundle "
                        "adjustment in this many (the reference is slow)")
    args = parser.parse_args()

    for path in args.drives:
        drive = sequence.Sequence(path)
        odometry = Odometry(drive.camera, Config(seed=args.seed, device=args.device))
        estimate, solve = odometry._estimate, odometry._solve
        calls = {"pose": 0, "adjust": 0, "inliers": 0}
        worst = {"pose": 0.0, "poses": 0.0, "points": 0.0, "cost": 0.0}

        def both_estimate(camera, first, second, rng, *options, calls=calls, worst=worst,
                          estimate=estimate):
            other = copy.deepcopy(rng)
            found = estimate(camera, first, second, rng, *options)
            reference = pose.estimate(camera, first, second, other, *options)
            calls["pose"] += 1
            calls["inliers"] += int(np.sum(found.inliers != reference.inliers))
            apart = se3.inverse(reference.transform) @ found.transform
            worst["pose"] = max(worst["pose"], float(np.linalg.norm(se3.log(apart))))
            return found

        def both_solve(camera, problem, *, iterations, calls=calls, worst=worst, solve=solve):
            found = solve(camera, problem, iterations=iterations)
            calls["adjust"] += 1
            if calls["adjust"] % args.every == 0:
                reference = ba.solve(camera, problem, iterations=iterations)
                for name, a, b in zip(("poses", "points"), found, reference, strict=False):
                    worst[name] = max(worst[name], float(np.abs(a - b).max()))
                cost = abs(found[2][-1] - reference[2][-1]) / reference[2][-1]
                worst["cost"] = max(worst["cost"], cost)
            return found

        odometry._estimate, odometry._solve = both_estimate, both_solve
        for k in range(len(drive)):
            odometry.process(*drive.images(k))
        print(f"{path.name} seed {args.seed}: {calls['pose']} pose calls, {calls['inliers']} "
              f"different inliers, largest pose difference {worst['pose']:.1e}; "
              f"{calls['adjust'] // args.every} adjustments compared, largest difference of a "
              f"pose {worst['poses']:.1e}, of a point {worst['points']:.1e} m, of the cost "
              f"{worst['cost']:.1e} (relative)", flush=True)


if __name__ == "__main__":
    main()
