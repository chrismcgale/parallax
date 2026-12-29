"""Loop closure: find a place that the camera saw before, then correct the path.

1. Keyframes get corners with stereo depth and a BRIEF descriptor (Calonder et al.): 256
   comparisons of pixel pairs in a smoothed patch, matched by Hamming distance.
2. A candidate is an old keyframe whose estimated position is near. Matches that are mutual and
   clearly best go into the same RANSAC pose solver as the odometry.
3. A pose graph spreads the correction over the keyframes, and the frames between follow.

The distance gate assumes that the drift before the loop is smaller than the gate.
BRIEF has no rotation or scale invariance: the camera must come back in a similar direction.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from . import features, graph, pose, se3, stereo
from .camera import StereoCamera
from .image import to_gray

PATCH = 15  # half size of the descriptor patch
_rng = np.random.default_rng(5)
PAIRS = np.clip(np.round(_rng.normal(0, PATCH / 2.5, (256, 4))), -PATCH, PATCH).astype(np.int64)


@njit(cache=True)
def _describe(image, points, pairs):
    out = np.zeros((len(points), 4), np.uint64)
    height, width = image.shape
    for k in range(len(points)):
        x, y = int(points[k, 0]), int(points[k, 1])
        for bit in range(len(pairs)):
            dx0, dy0, dx1, dy1 = pairs[bit]
            a = image[min(max(y + dy0, 0), height - 1), min(max(x + dx0, 0), width - 1)]
            b = image[min(max(y + dy1, 0), height - 1), min(max(x + dx1, 0), width - 1)]
            if a < b:
                out[k, bit // 64] |= np.uint64(1) << np.uint64(bit % 64)
    return out


def _smooth(image: np.ndarray) -> np.ndarray:
    """Binomial filter [1 4 6 4 1] / 16 at full resolution."""
    kernel = np.array([1, 4, 6, 4, 1], np.float32) / 16
    for axis in (0, 1):
        pad = [(2, 2) if a == axis else (0, 0) for a in (0, 1)]
        padded = np.pad(image, pad, mode="edge")
        image = sum(
            w * np.take(padded, range(k, k + image.shape[axis]), axis=axis)
            for k, w in enumerate(kernel)
        )
    return image


def describe(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N, 4) uint64 words: 256 bits for each point."""
    return _describe(_smooth(to_gray(image)), np.round(points).astype(np.int64), PAIRS)


@njit(cache=True, inline="always")
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(parallel=True, cache=True)
def hamming(first, second):
    """(N, M) number of different bits."""
    out = np.empty((len(first), len(second)), np.int64)
    for i in prange(len(first)):
        for j in range(len(second)):
            total = 0
            for word in range(4):
                total += _popcount(first[i, word] ^ second[j, word])
            out[i, j] = total
    return out


def matches(first: np.ndarray, second: np.ndarray, ratio: float = 0.8, limit: int = 80):
    """Index pairs that are each other's nearest neighbour and pass the ratio test (Lowe)."""
    if len(first) < 2 or len(second) < 2:
        return np.empty(0, int), np.empty(0, int)
    distance = hamming(first, second)
    best = distance.argmin(1)
    rows = np.arange(len(first))
    nearest = distance[rows, best]
    other = distance.copy()
    other[rows, best] = 1000
    good = (nearest <= limit) & (nearest < ratio * other.min(1))
    good &= distance.argmin(0)[best] == rows
    return rows[good], best[good]


@dataclass
class Keyframe:
    index: int
    measurements: np.ndarray  # (N, 3)
    descriptors: np.ndarray  # (N, 4)


def keyframe(index: int, left: np.ndarray, right: np.ndarray) -> Keyframe:
    left, right = to_gray(left), to_gray(right)
    corners = features.detect(left, per_cell=6)
    disparity = stereo.match(left, right, corners)
    good = np.isfinite(disparity)
    corners, disparity = corners[good], disparity[good]
    measurements = np.column_stack([corners, corners[:, 0] - disparity])
    return Keyframe(index, measurements, describe(left, corners))


@dataclass
class Loop:
    old: int  # frame index
    new: int
    motion: np.ndarray  # T_old_new
    inliers: int


def find_loops(
    camera: StereoCamera,
    keyframes: list[Keyframe],
    poses: np.ndarray,
    gate: float = 8.0,
    min_gap: int = 200,
    min_inliers: int = 30,
    seed: int = 0,
) -> list[Loop]:
    rng = np.random.default_rng(seed)
    loops = []
    positions = np.array([poses[k.index][:3, 3] for k in keyframes])
    for n, new in enumerate(keyframes):
        older = [
            m for m, old in enumerate(keyframes[:n])
            if new.index - old.index >= min_gap
            and np.linalg.norm(positions[n] - positions[m]) < gate
        ]
        # The nearest candidates are the most likely to share the view.
        older.sort(key=lambda m: np.linalg.norm(positions[n] - positions[m]))
        for m in older[:3]:
            old = keyframes[m]
            i, j = matches(new.descriptors, old.descriptors)
            if len(i) < min_inliers:
                continue
            result = pose.estimate(
                camera, new.measurements[i], old.measurements[j], rng, hypotheses=500,
                threshold=2.0,
            )
            if result is None or result.inliers.sum() < min_inliers:
                continue
            loops.append(Loop(old.index, new.index, result.transform, int(result.inliers.sum())))
            break
    return loops


def close_loops(poses: np.ndarray, loops: list[Loop], every: int = 5) -> np.ndarray:
    """Correct all poses with a pose graph over each `every`-th frame and the loop frames."""
    if not loops:
        return poses.copy()
    nodes = sorted({*range(0, len(poses), every), len(poses) - 1,
                    *(x.old for x in loops), *(x.new for x in loops)})
    where = {frame: n for n, frame in enumerate(nodes)}
    edges = []
    for a, b in zip(nodes[:-1], nodes[1:], strict=True):
        motion = se3.inverse(poses[a]) @ poses[b]
        # Odometry error grows with the number of steps.
        sigma = np.array([0.01] * 3 + [0.0006] * 3) * np.sqrt(b - a)
        edges.append(graph.Edge(where[a], where[b], motion, np.diag(sigma**-2)))
    loop_information = np.diag(np.array([0.03] * 3 + [0.002] * 3) ** -2)
    for loop in loops:
        edges.append(graph.Edge(where[loop.old], where[loop.new], loop.motion, loop_information))
    corrected = graph.optimize(poses[nodes], edges)
    out = poses.copy()
    for frame in range(len(poses)):
        n = np.searchsorted(nodes, frame, side="right") - 1
        out[frame] = corrected[n] @ se3.inverse(poses[nodes[n]]) @ poses[frame]
    return out
