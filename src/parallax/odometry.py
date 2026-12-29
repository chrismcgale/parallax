"""Stereo visual odometry: frame to frame, with an optional window of bundle adjustment.

For each new pair: track the features of the last left image, match them in the right image,
estimate the motion, keep the inliers and add corners in the empty cells. With `window` above
zero, bundle adjustment then corrects the last `window` poses and the points that they see.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import ba, frontend, native, pose, se3
from .camera import StereoCamera


@dataclass(frozen=True)
class Config:
    levels: int = 4
    per_cell: int = 3
    cell: int = 48
    threshold: float = 1.5  # inlier limit of the reprojection error [pixel]
    hypotheses: int = 200
    refine_reprojection: bool = True
    window: int = 8  # poses in the bundle adjustment, 0 for none
    seed: int = 0
    device: str = "cpu"  # "cpu" or "cuda" for corners, tracking and stereo matching
    solver: str = "native"  # pose and bundle adjustment: "native" or "reference" (numpy)


@dataclass
class Frame:
    """Result for one stereo pair."""

    pose: np.ndarray  # T_wc, with the world at the first camera
    ids: np.ndarray  # feature id for each measurement that stays
    measurements: np.ndarray  # (N, 3): uL, v, uR
    previous: np.ndarray  # (N, 2) left position in the last frame, NaN for a new feature
    outliers: np.ndarray  # (M, 4): last (u, v) and current (u, v) of rejected tracks
    tracked: int = 0
    lost: bool = False


@dataclass
class Odometry:
    camera: StereoCamera
    config: Config = field(default_factory=Config)

    def __post_init__(self):
        self.front = frontend.make(self.config.device)
        if self.config.solver == "native":
            self._estimate, self._solve = native.estimate, native.solve
            native.warm_up(self.camera)
        elif self.config.solver == "reference":
            self._estimate, self._solve = pose.estimate, ba.solve
        else:
            raise ValueError(f"unknown solver: {self.config.solver}")
        self.rng = np.random.default_rng(self.config.seed)
        self.pose = np.eye(4)
        self.motion = np.eye(4)  # last relative motion, previous camera to current camera
        self.pyramid = None
        self.ids = np.empty(0, np.int64)
        self.measurements = np.empty((0, 3))
        self.next_id = 0
        self.trajectory: list[np.ndarray] = []  # T_wc; the window changes the last entries
        self.history: deque = deque(maxlen=max(self.config.window, 1))  # (ids, measurements)
        # World position of the features in the window, with sorted ids.
        self.point_ids = np.empty(0, np.int64)
        self.points = np.empty((0, 3))

    def _adjust(self) -> None:
        """Bundle adjustment of the last poses. The oldest pose of the window stays fixed."""
        frames = list(self.history)
        size = len(frames)
        poses = self.trajectory[-size:]
        camera_index = np.concatenate([np.full(len(ids), c) for c, (ids, _) in enumerate(frames)])
        all_ids = np.concatenate([ids for ids, _ in frames])
        observed = np.vstack([m for _, m in frames])
        ids, first, point_index, seen = np.unique(
            all_ids, return_index=True, return_inverse=True, return_counts=True
        )
        # A point that only one frame sees does not constrain the poses.
        useful = seen[point_index] > 1
        kept = np.flatnonzero(seen > 1)
        if len(kept) < 10:
            return
        # Start from the last solution. A new point comes from the first frame that sees it.
        start = self.camera.triangulate(observed[first[kept]])
        row = np.searchsorted(self.point_ids, ids[kept])
        known = row < len(self.point_ids)
        known[known] = self.point_ids[row[known]] == ids[kept][known]
        seen_first = camera_index[first[kept]]
        for c in np.unique(seen_first[~known]):
            new = ~known & (seen_first == c)
            start[new] = se3.apply(poses[c], start[new])
        start[known] = self.points[row[known]]
        problem = ba.Problem(
            np.array([se3.inverse(p) for p in poses]),
            start,
            camera_index[useful],
            np.searchsorted(kept, point_index[useful]),
            observed[useful],
        )
        solved, points, _ = self._solve(self.camera, problem, iterations=5)
        self.trajectory[-size:] = [se3.inverse(t) for t in solved]
        self.point_ids, self.points = ids[kept], points
        self.pose = self.trajectory[-1]

    def _measure(self, levels, right, points):
        """Stereo measurements (uL, v, uR) of left points, and the mask of the matched ones."""
        disparity = self.front.match(levels, right, points)
        good = np.isfinite(disparity)
        return np.column_stack([points, points[:, 0] - disparity])[good], good

    def process(self, left: np.ndarray, right: np.ndarray) -> Frame:
        config = self.config
        levels = self.front.pyramid(left, config.levels)
        right = self.front.pyramid(right, 1)
        ids = np.empty(0, np.int64)
        measurements = np.empty((0, 3))
        previous = np.empty((0, 2))
        outliers = np.empty((0, 4))
        tracked, lost = 0, False

        if self.pyramid is not None:
            last = self.measurements
            # Predict each position with the motion of the last step.
            guess = self.camera.project(
                se3.apply(self.motion, self.camera.triangulate(last))
            )[:, :2]
            moved, good = self.front.track(self.pyramid, levels, last[:, :2], guess)
            current, matched = self._measure(levels, right, moved[good])
            keep = np.flatnonzero(good)[matched]
            tracked = len(keep)
            result = self._estimate(
                self.camera, last[keep], current, self.rng, config.hypotheses,
                config.threshold, config.refine_reprojection,
            )
            if result is None:
                lost = True
            else:
                self.motion = result.transform
                inliers = result.inliers
                ids = self.ids[keep][inliers]
                measurements = current[inliers]
                previous = last[keep][inliers, :2]
                outliers = np.column_stack([last[keep][~inliers, :2], current[~inliers, :2]])
            self.pose = self.pose @ se3.inverse(self.motion)

        self.trajectory.append(self.pose.copy())
        if config.window > 1:
            # Only tracked features are here: new ones join the history after this step.
            if self.history:
                self.history.append((ids, measurements))
                self._adjust()

        taken = np.vstack([measurements[:, :2], outliers[:, 2:]])
        corners = self.front.detect(levels, taken, cell=config.cell, per_cell=config.per_cell)
        fresh, _ = self._measure(levels, right, corners)
        new_ids = np.arange(self.next_id, self.next_id + len(fresh))
        self.next_id += len(fresh)
        self.ids = np.concatenate([ids, new_ids])
        self.measurements = np.vstack([measurements, fresh])
        self.pyramid = levels
        if config.window > 1:
            # The entry of this frame also holds the new features, for the next steps.
            if self.history:
                self.history.pop()
            self.history.append((self.ids, self.measurements))
        return Frame(
            pose=self.pose.copy(),
            ids=self.ids.copy(),
            measurements=self.measurements.copy(),
            previous=np.vstack([previous, np.full((len(fresh), 2), np.nan)]),
            outliers=outliers,
            tracked=tracked,
            lost=lost,
        )
