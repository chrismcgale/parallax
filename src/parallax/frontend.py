"""The front end of the odometry on one device: pyramid, corners, tracking, stereo matching.

The four functions have the same meaning on each device. A pyramid belongs to the device
that made it. The CPU code is the reference for the CUDA code.
"""

from types import SimpleNamespace

from . import features, image, klt, stereo


def _cpu_detect(levels, taken=None, **options):
    return features.detect(levels[0], taken, **options)


def _cpu_match(left, right, points, **options):
    return stereo.match(left[0], right[0], points, **options)


CPU = SimpleNamespace(pyramid=image.pyramid, detect=_cpu_detect, track=klt.track,
                      match=_cpu_match)


def make(device: str):
    """The front end of "cpu" or "cuda"."""
    if device == "cpu":
        return CPU
    if device == "cuda":
        from .cuda import Frontend

        return Frontend()
    raise ValueError(f"unknown device: {device}")
