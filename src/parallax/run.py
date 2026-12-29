"""Run the odometry over a sequence and keep what the figures need."""

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .odometry import Config, Frame, Odometry


@dataclass
class Run:
    poses: np.ndarray  # (N, 4, 4) estimate, after the last correction of each pose
    frames: list[Frame]
    seconds: np.ndarray  # (N,) time of each call, without the image read


def run(sequence, config: Config | None = None, count: int | None = None) -> Run:
    odometry = Odometry(sequence.camera, config or Config())
    frames, seconds = [], []
    # The objects of the imports stay for the whole run. Without this, each full garbage
    # collection examines them again and adds approximately 30 ms to one frame.
    gc.collect()
    gc.freeze()
    for k in range(count or len(sequence)):
        left, right = sequence.images(k)
        start = time.perf_counter()
        frames.append(odometry.process(left, right))
        seconds.append(time.perf_counter() - start)
    return Run(np.array(odometry.trajectory), frames, np.array(seconds))


def save(result: Run, path: Path) -> None:
    """One npz file without pickled objects: per-frame arrays are concatenated."""
    frames = result.frames
    np.savez_compressed(
        path,
        poses=result.poses,
        causal=np.array([f.pose for f in frames]),
        seconds=result.seconds,
        count=np.array([len(f.ids) for f in frames]),
        outlier_count=np.array([len(f.outliers) for f in frames]),
        ids=np.concatenate([f.ids for f in frames]),
        measurements=np.concatenate([f.measurements for f in frames]),
        previous=np.concatenate([f.previous for f in frames]),
        outliers=np.concatenate([f.outliers for f in frames]),
        tracked=np.array([f.tracked for f in frames]),
        lost=np.array([f.lost for f in frames]),
    )


def load(path: Path) -> Run:
    with np.load(path, allow_pickle=False) as data:
        data = {key: data[key] for key in data.files}
    ends = np.cumsum(data["count"])[:-1]
    out_ends = np.cumsum(data["outlier_count"])[:-1]
    parts = zip(
        data["causal"], np.split(data["ids"], ends), np.split(data["measurements"], ends),
        np.split(data["previous"], ends), np.split(data["outliers"], out_ends),
        data["tracked"], data["lost"], strict=True,
    )
    frames = [Frame(p, i, m, v, o, int(t), bool(x)) for p, i, m, v, o, t, x in parts]
    return Run(data["poses"], frames, data["seconds"])
