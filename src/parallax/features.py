"""Corners of Shi and Tomasi: the smaller eigenvalue of the structure tensor.

A grid of cells spreads the corners over the image, which conditions the pose estimate.
"""

import numpy as np
from numba import njit, prange

from .image import to_gray


@njit(parallel=True, cache=True)
def corner_score(image, radius):
    """Smaller eigenvalue of the gradient products, averaged over a (2 radius + 1) window."""
    height, width = image.shape
    products = np.zeros((3, height, width), np.float32)
    for y in prange(1, height - 1):
        for x in range(1, width - 1):
            gx = 0.5 * (image[y, x + 1] - image[y, x - 1])
            gy = 0.5 * (image[y + 1, x] - image[y - 1, x])
            products[0, y, x] = gx * gx
            products[1, y, x] = gx * gy
            products[2, y, x] = gy * gy
    size = 2 * radius + 1
    for c in range(3):  # separable box filter
        rows = np.zeros((height, width), np.float32)
        for y in prange(height):
            for x in range(radius, width - radius):
                total = 0.0
                for k in range(-radius, radius + 1):
                    total += products[c, y, x + k]
                rows[y, x] = total
        for y in prange(radius, height - radius):
            for x in range(width):
                total = 0.0
                for k in range(-radius, radius + 1):
                    total += rows[y + k, x]
                products[c, y, x] = total / size**2
    score = np.zeros((height, width), np.float32)
    for y in prange(2 * radius, height - 2 * radius):
        for x in range(2 * radius, width - 2 * radius):
            a, b, d = products[0, y, x], products[1, y, x], products[2, y, x]
            score[y, x] = 0.5 * (a + d) - np.sqrt(0.25 * (a - d) ** 2 + b * b)
    return score


@njit(cache=True)
def _select(score, taken, cell, per_cell, spacing, threshold, border):
    height, width = score.shape
    occupied = np.zeros((height, width), np.bool_)
    cells_y, cells_x = (height + cell - 1) // cell, (width + cell - 1) // cell
    count = np.zeros((cells_y, cells_x), np.int64)
    for k in range(len(taken)):
        x, y = int(taken[k, 0]), int(taken[k, 1])
        if 0 <= x < width and 0 <= y < height:
            count[y // cell, x // cell] += 1
            occupied[max(y - spacing, 0) : y + spacing + 1,
                     max(x - spacing, 0) : x + spacing + 1] = True
    found = []
    for cy in range(cells_y):
        for cx in range(cells_x):
            while count[cy, cx] < per_cell:
                best, bx, by = threshold, -1, -1
                for y in range(max(cy * cell, border), min((cy + 1) * cell, height - border)):
                    for x in range(max(cx * cell, border), min((cx + 1) * cell, width - border)):
                        if score[y, x] > best and not occupied[y, x]:
                            best, bx, by = score[y, x], x, y
                if bx < 0:
                    break
                found.append((bx, by))
                occupied[max(by - spacing, 0) : by + spacing + 1,
                         max(bx - spacing, 0) : bx + spacing + 1] = True
                count[cy, cx] += 1
    return found


def _subpixel(score: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Move each integer corner to the peak of a parabola in each direction."""
    x, y = points[:, 0].astype(int), points[:, 1].astype(int)
    out = points.copy()
    for axis, (dx, dy) in enumerate(((1, 0), (0, 1))):
        low, mid, high = score[y - dy, x - dx], score[y, x], score[y + dy, x + dx]
        curve = low - 2 * mid + high
        shift = np.where(curve < 0, 0.5 * (low - high) / np.where(curve < 0, curve, 1.0), 0.0)
        out[:, axis] += np.clip(shift, -0.5, 0.5)
    return out


def detect(
    image: np.ndarray,
    taken: np.ndarray | None = None,
    cell: int = 40,
    per_cell: int = 4,
    spacing: int = 7,
    threshold: float = 12.0,
    border: int = 10,
) -> np.ndarray:
    """(N, 2) new corners (x, y). `taken` holds points that already occupy the grid."""
    return select(corner_score(to_gray(image), 2), taken, cell, per_cell, spacing, threshold,
                  border)


def select(
    score: np.ndarray,
    taken: np.ndarray | None = None,
    cell: int = 40,
    per_cell: int = 4,
    spacing: int = 7,
    threshold: float = 12.0,
    border: int = 10,
) -> np.ndarray:
    """The corners of a score image. The CPU and the CUDA score share this step."""
    taken = np.empty((0, 2)) if taken is None else np.asarray(taken, float)
    found = _select(score, taken, cell, per_cell, spacing, threshold, border)
    if not found:
        return np.empty((0, 2))
    return _subpixel(score, np.array(found, float))
