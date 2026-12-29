"""A recording from a real stereo camera: rectify the frames and write them to disk.

The layout is the one that `sequence.Sequence` reads, without `poses.npy`:

    meta.json         camera model of the rectified pair, frame count, rate
    left/00000.png    rectified gray images, one file for each frame in each folder
    right/00000.png
    times.csv         frame, t_left, t_right [s, device clock]
    imu.csv           t, sensor (gyro in rad/s, accel in m/s^2), x, y, z; only with an IMU
    calibration.json  factory calibration and the rectification

The IMU axes are those of the sensor. The odometry does not read `imu.csv` or `times.csv`.

This module needs OpenCV (the `oak` extra) for the rectification, and no camera.
"""

import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .camera import StereoCamera


@dataclass
class Calibration:
    """Factory values of the pair. A point moves to the right camera as R @ x + t (metres)."""

    size: tuple[int, int]  # width, height
    left_K: np.ndarray
    left_distortion: np.ndarray
    right_K: np.ndarray
    right_distortion: np.ndarray
    R: np.ndarray
    t: np.ndarray


class Rectifier:
    """Rectify raw pairs. `camera` is the model of the images that come out."""

    def __init__(self, calibration: Calibration):
        import cv2

        self._cv2 = cv2
        c = calibration
        size = tuple(c.size)
        r1, r2, p1, p2, *_ = cv2.stereoRectify(
            c.left_K, c.left_distortion, c.right_K, c.right_distortion, size, c.R,
            np.asarray(c.t, float).reshape(3, 1), flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
        )
        baseline = float(-p2[0, 3] / p2[0, 0])
        if not baseline > 0:
            raise ValueError("the right camera is not to the right: are the sockets swapped?")
        self.matrices = {"R1": r1, "R2": r2, "P1": p1, "P2": p2}
        self.camera = StereoCamera(
            size[0], size[1], float(p1[0, 0]), float(p1[1, 1]), float(p1[0, 2]),
            float(p1[1, 2]), baseline,
        )
        self._maps = [
            cv2.initUndistortRectifyMap(k, d, r, p, size, cv2.CV_32FC1)
            for k, d, r, p in (
                (c.left_K, c.left_distortion, r1, p1),
                (c.right_K, c.right_distortion, r2, p2),
            )
        ]

    def __call__(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return tuple(
            self._cv2.remap(image, *maps, self._cv2.INTER_LINEAR)
            for image, maps in zip((left, right), self._maps, strict=True)
        )


class Pairer:
    """Join left and right frames that have the same capture time."""

    def __init__(self, tolerance: float):
        self.tolerance = tolerance
        self._waiting = {"left": deque(maxlen=30), "right": deque(maxlen=30)}

    def add(self, side: str, t: float, image: np.ndarray):
        """Return (t_left, left, t_right, right) when this frame completes a pair."""
        other = self._waiting["right" if side == "left" else "left"]
        # Times rise on each side, so a frame that is too old here never gets a partner.
        while other and other[0][0] < t - self.tolerance:
            other.popleft()
        if other and abs(other[0][0] - t) <= self.tolerance:
            found = other.popleft()
            pair = (t, image), found
            (t_left, left), (t_right, right) = pair if side == "left" else pair[::-1]
            return t_left, left, t_right, right
        self._waiting[side].append((t, image))
        return None


class Writer:
    """Write one recording. `close` writes meta.json, so call it also after an interrupt."""

    def __init__(self, path: Path, calibration: Calibration, rate_hz: float,
                 device: dict | None = None):
        self.path = Path(path)
        if self.path.exists() and any(self.path.iterdir()):
            raise FileExistsError(f"{self.path} is not empty: give a new folder")
        self.rectify = Rectifier(calibration)
        self.rate_hz = rate_hz
        self.count = 0
        for side in ("left", "right"):
            (self.path / side).mkdir(parents=True, exist_ok=True)
        stored = {
            key: np.asarray(value).tolist() for key, value in asdict(calibration).items()
        }
        stored["rectification"] = {k: v.tolist() for k, v in self.rectify.matrices.items()}
        stored["device"] = device or {}
        (self.path / "calibration.json").write_text(json.dumps(stored, indent=1))
        self._times = open(self.path / "times.csv", "w")
        self._times.write("frame,t_left,t_right\n")
        self._imu = None

    def pair(self, t_left: float, left: np.ndarray, t_right: float, right: np.ndarray) -> None:
        for side, image in zip(("left", "right"), self.rectify(left, right), strict=True):
            Image.fromarray(image).save(
                self.path / side / f"{self.count:05d}.png", compress_level=1
            )
        self._times.write(f"{self.count},{t_left:.6f},{t_right:.6f}\n")
        self.count += 1

    def imu(self, t: float, sensor: str, x: float, y: float, z: float) -> None:
        if self._imu is None:
            self._imu = open(self.path / "imu.csv", "w")
            self._imu.write("t,sensor,x,y,z\n")
        self._imu.write(f"{t:.6f},{sensor},{x:.8g},{y:.8g},{z:.8g}\n")

    def close(self) -> None:
        self._times.close()
        if self._imu is not None:
            self._imu.close()
        meta = {
            "camera": self.rectify.camera.__dict__,
            "frames": self.count,
            "rate_hz": self.rate_hz,
            "source": "camera",
        }
        (self.path / "meta.json").write_text(json.dumps(meta, indent=1))


@dataclass
class Summary:
    frames: int = 0
    missed: int = 0  # pairs that did not arrive, from the gaps in the times
    imu_samples: int = 0


def record(events, writer: Writer, seconds: float, delay: float = 0.0, say=print) -> Summary:
    """Write `seconds` of camera events after `delay` seconds.

    An event is ("left" or "right", t, image) or ("gyro" or "accel", t, (x, y, z)).
    """
    pairer = Pairer(tolerance=0.25 / writer.rate_hz)
    summary = Summary()
    first = start = last = None
    told_end = False
    for kind, t, value in events:
        first = t if first is None else first
        start_at = first + delay
        if start is not None and t > start + seconds + pairer.tolerance:
            if kind in ("left", "right"):
                break
            continue
        if kind in ("gyro", "accel"):
            if t >= start_at:
                writer.imu(t, kind, *value)
                summary.imu_samples += 1
            continue
        pair = pairer.add(kind, t, value)
        if pair is None or pair[0] < start_at:
            continue
        if start is None:
            start = pair[0]
            say("RECORDING. Hold still for 3 s, then move.")
            if np.mean(pair[1]) < 40:
                say("warning: the image is dark: add light or give a longer --exposure-us")
        if last is not None:
            summary.missed += max(round((pair[0] - last) * writer.rate_hz) - 1, 0)
        last = pair[0]
        writer.pair(*pair)
        summary.frames += 1
        if not told_end and pair[0] - start > seconds - 10:
            told_end = True
            say("10 s left: put the camera back on its marks and hold it still.")
    return summary
