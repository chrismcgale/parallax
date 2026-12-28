"""Gray images: conversion, bilinear samples and a Gaussian pyramid."""

import numpy as np
from numba import njit, prange

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def to_gray(image: np.ndarray) -> np.ndarray:
    """float32 gray image from an (H, W) or (H, W, 3) array."""
    if image.ndim == 3:
        return image.astype(np.float32) @ LUMA
    return image.astype(np.float32)


@njit(cache=True, inline="always")
def bilinear(image, x, y):
    """Sample at column x and row y. The caller keeps (x, y) inside the image."""
    i, j = int(y), int(x)
    fy, fx = y - i, x - j
    top = image[i, j] * (1 - fx) + image[i, j + 1] * fx
    bottom = image[i + 1, j] * (1 - fx) + image[i + 1, j + 1] * fx
    return top * (1 - fy) + bottom * fy


@njit(cache=True, inline="always")
def bilinear_clamped(image, x, y):
    """Sample that repeats the edge pixels outside the image."""
    x = min(max(x, 0.0), image.shape[1] - 1.001)
    y = min(max(y, 0.0), image.shape[0] - 1.001)
    return bilinear(image, x, y)


@njit(parallel=True, cache=True)
def halve(image):
    """Filter with [1 4 6 4 1] / 16 in both directions and keep each second pixel."""
    height, width = image.shape
    rows = np.empty((height, (width + 1) // 2), np.float32)
    for y in prange(height):
        for x in range(rows.shape[1]):
            c = 2 * x
            rows[y, x] = (
                image[y, max(c - 2, 0)] + 4 * image[y, max(c - 1, 0)] + 6 * image[y, c]
                + 4 * image[y, min(c + 1, width - 1)] + image[y, min(c + 2, width - 1)]
            ) / 16
    out = np.empty(((height + 1) // 2, rows.shape[1]), np.float32)
    for y in prange(out.shape[0]):
        r = 2 * y
        for x in range(out.shape[1]):
            out[y, x] = (
                rows[max(r - 2, 0), x] + 4 * rows[max(r - 1, 0), x] + 6 * rows[r, x]
                + 4 * rows[min(r + 1, height - 1), x] + rows[min(r + 2, height - 1), x]
            ) / 16
    return out


def pyramid(image: np.ndarray, levels: int) -> tuple[np.ndarray, ...]:
    out = [to_gray(image)]
    for _ in range(levels - 1):
        out.append(halve(out[-1]))
    return tuple(out)
