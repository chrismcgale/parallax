"""Run each variant of the odometry on each drive and keep the estimates in out/study.

The drives are renders of two towns. Parameters were chosen on town A. Town B is a check.
"""

from pathlib import Path

import numpy as np

from stereotrail import metrics, sequence
from stereotrail.odometry import Config
from stereotrail.run import load, run, save

CACHE = Path.home() / ".cache" / "stereotrail"
DRIVES = {"A": (CACHE / "town", 3, 4), "B": (CACHE / "town-b", 11, 12)}
VARIANTS = {
    "align": Config(refine_reprojection=False, window=0),
    "refine": Config(window=0),
    "window": Config(window=8),
}


def main() -> None:
    out = Path("out/study")
    out.mkdir(parents=True, exist_ok=True)
    for name, (path, town_seed, drive_seed) in DRIVES.items():
        if not (path / "meta.json").exists():
            print(f"render drive {name}", flush=True)
            sequence.render_sequence(path, town_seed=town_seed, drive_seed=drive_seed)
        drive = sequence.Sequence(path)
        for variant, config in VARIANTS.items():
            file = out / f"{name}-{variant}.npz"
            result = load(file) if file.exists() else run(drive, config)
            save(result, file)
            found = metrics.drift(drive.poses, result.poses)
            final = metrics.position_error(drive.poses, result.poses)[-1]
            print(
                f"{name} {variant:7s} drift {100 * found.translation:.3f} % "
                f"{np.degrees(found.rotation):.5f} deg/m, final {final:.2f} m, "
                f"median {1000 * np.median(result.seconds):.0f} ms, "
                f"lost {sum(f.lost for f in result.frames)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
