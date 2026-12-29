"""Drift of a trajectory, with the definition of the KITTI odometry benchmark.

For each start frame (each 10th) and each length L, take the first frame that is more than
L metres along the true path. Compare the motion over this segment:

    E = inverse(estimated motion) @ true motion
    translation error = |t(E)| / L, rotation error = angle(E) / L

The result is the mean over all segments. Lengths that do not fit in the path are not used.
"""

from dataclasses import dataclass

import numpy as np

from . import se3

LENGTHS = tuple(range(100, 801, 100))


def path_length(poses: np.ndarray) -> np.ndarray:
    """(N,) distance along the path from the first pose."""
    steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(steps)])


@dataclass
class Drift:
    translation: float  # fraction of the distance
    rotation: float  # radians per metre
    lengths: dict[int, tuple[float, float]]  # per segment length
    segments: int


def drift(truth: np.ndarray, estimate: np.ndarray, lengths=LENGTHS, step: int = 10) -> Drift:
    distance = path_length(truth)
    errors: dict[int, list[tuple[float, float]]] = {length: [] for length in lengths}
    for first in range(0, len(truth), step):
        for length in lengths:
            last = int(np.searchsorted(distance, distance[first] + length, side="right"))
            if last >= len(truth):
                continue
            true_motion = se3.inverse(truth[first]) @ truth[last]
            found = se3.inverse(estimate[first]) @ estimate[last]
            error = se3.inverse(found) @ true_motion
            errors[length].append(
                (np.linalg.norm(error[:3, 3]) / length,
                 se3.rotation_angle(error[:3, :3]) / length)
            )
    everything = [e for values in errors.values() for e in values]
    if not everything:
        raise ValueError("the path is shorter than the smallest segment")
    mean = np.mean(everything, axis=0)
    per_length = {k: tuple(np.mean(v, axis=0)) for k, v in errors.items() if v}
    return Drift(float(mean[0]), float(mean[1]), per_length, len(everything))


def position_error(truth: np.ndarray, estimate: np.ndarray) -> np.ndarray:
    """(N,) distance between the positions, both paths starting at the same pose."""
    return np.linalg.norm(truth[:, :3, 3] - estimate[:, :3, 3], axis=1)


def end_error(estimate: np.ndarray) -> tuple[float, float, float]:
    """For a path that ends where it starts: distance [m] and angle [rad] between the first
    and the last estimated pose, and the estimated path length [m]."""
    error = se3.inverse(estimate[0]) @ estimate[-1]
    return (
        float(np.linalg.norm(error[:3, 3])),
        float(se3.rotation_angle(error[:3, :3])),
        float(path_length(estimate)[-1]),
    )
