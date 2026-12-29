"""CUDA front end through ctypes. Build the library first:

    cmake -S . -B build && cmake --build build -j 4

STEREOTRAIL_CUDA_LIB gives another path to the library. The corner selection and the
round-trip test of the tracker are the CPU functions: only the pixel work is on the GPU.
"""

import ctypes
import os
import weakref
from ctypes import c_double, c_int, c_void_p
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

from . import features, klt
from .image import to_gray

_U8 = ndpointer(np.uint8, flags="C_CONTIGUOUS")
_F32 = ndpointer(np.float32, flags="C_CONTIGUOUS")
_F64 = ndpointer(np.float64, flags="C_CONTIGUOUS")


def library_path() -> Path:
    default = Path(__file__).resolve().parents[2] / "build" / "libstereotrail_cuda.so"
    return Path(os.environ.get("STEREOTRAIL_CUDA_LIB", default))


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    path = library_path()
    if not path.exists():
        raise OSError(f"no CUDA library at {path}: build it with cmake (see README.md)")
    lib = ctypes.CDLL(str(path))
    for name, result, arguments in (
        ("st_error", ctypes.c_char_p, []),
        ("st_context_create", c_void_p, []),
        ("st_context_destroy", None, [c_void_p]),
        ("st_pyramid_create", c_void_p, [c_int, c_int, c_int]),
        ("st_pyramid_destroy", None, [c_void_p]),
        ("st_pyramid_build_u8", c_int, [c_void_p, c_void_p, _U8]),
        ("st_pyramid_build_f32", c_int, [c_void_p, c_void_p, _F32]),
        ("st_pyramid_download", c_int, [c_void_p, c_int, _F32]),
        ("st_corner_score", c_int, [c_void_p, c_void_p, c_int, _F32]),
        ("st_track", c_int, [c_void_p, c_void_p, c_void_p, c_int, _F64, _F64, c_int, c_int,
                             _F64, _F64]),
        ("st_match", c_int, [c_void_p, c_void_p, c_void_p, c_int, _F64, c_int, c_int, c_double,
                             c_double, _F64]),
    ):
        function = getattr(lib, name)
        function.restype, function.argtypes = result, arguments
    return lib


def _check(status) -> None:
    if not status:
        raise RuntimeError(_library().st_error().decode())


class Pyramid:
    """Gaussian pyramid in GPU memory. The memory goes back to its pool with the object."""

    def __init__(self, handle: int, shapes: list[tuple[int, int]]):
        self.handle = handle
        self.shapes = shapes

    def __len__(self) -> int:
        return len(self.shapes)

    def level(self, index: int) -> np.ndarray:
        """A copy of one level in host memory."""
        out = np.empty(self.shapes[index], np.float32)
        _check(not _library().st_pyramid_download(self.handle, index, out))
        return out


def _release(lib, context, free: dict) -> None:
    for handles in free.values():
        for handle in handles:
            lib.st_pyramid_destroy(handle)
    lib.st_context_destroy(context)


class Frontend:
    """Same functions as frontend.CPU. Use one object from one thread."""

    def __init__(self):
        self.lib = _library()
        self.context = self.lib.st_context_create()
        _check(self.context)
        self._free: dict[tuple, list[int]] = {}
        weakref.finalize(self, _release, self.lib, self.context, self._free)

    def pyramid(self, image: np.ndarray, levels: int) -> Pyramid:
        if image.ndim == 3 or image.dtype != np.uint8:
            image = np.ascontiguousarray(to_gray(image))
            build = self.lib.st_pyramid_build_f32
        else:
            image = np.ascontiguousarray(image)
            build = self.lib.st_pyramid_build_u8
        height, width = image.shape
        pool = self._free.setdefault((width, height, levels), [])
        handle = pool.pop() if pool else self.lib.st_pyramid_create(width, height, levels)
        _check(handle)
        shapes = [(height, width)]
        for _ in range(levels - 1):
            shapes.append(((shapes[-1][0] + 1) // 2, (shapes[-1][1] + 1) // 2))
        result = Pyramid(handle, shapes)
        result.owner = self  # the context and the pool must live as long as the pyramid
        weakref.finalize(result, pool.append, handle)
        _check(not build(self.context, handle, image))
        return result

    def corner_score(self, levels: Pyramid, radius: int) -> np.ndarray:
        out = np.empty(levels.shapes[0], np.float32)
        _check(not self.lib.st_corner_score(self.context, levels.handle, radius, out))
        return out

    def detect(self, levels: Pyramid, taken: np.ndarray | None = None, **options) -> np.ndarray:
        return features.select(self.corner_score(levels, 2), taken, **options)

    def _track(self, first, second, points, guess, radius, iterations):
        points = np.ascontiguousarray(points, float)
        guess = np.ascontiguousarray(guess, float)
        moved, error = np.empty_like(points), np.empty(len(points))
        _check(not self.lib.st_track(self.context, first.handle, second.handle, len(points),
                                     points, guess, radius, iterations, moved, error))
        return moved, error

    def track(self, first: Pyramid, second: Pyramid, points, guess=None, **options):
        return klt.track(first, second, points, guess, solve=self._track, **options)

    def match(self, left: Pyramid, right: Pyramid, points, radius: int = 5,
              max_disparity: int = 128, max_cost: float = 14.0,
              uniqueness: float = 0.85) -> np.ndarray:
        if not len(points):
            return np.empty(0)
        points = np.ascontiguousarray(points, float)
        out = np.empty(len(points))
        _check(not self.lib.st_match(self.context, left.handle, right.handle, len(points), points,
                                     radius, max_disparity, max_cost, uniqueness, out))
        return out
