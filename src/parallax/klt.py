"""Pyramidal Lucas-Kanade tracker (inverse compositional form, Baker and Matthews).

Each patch has its mean removed, so a change of exposure has no effect.
"""

import numpy as np
from numba import njit, prange

from .image import bilinear_clamped as sample


@njit(cache=True)
def _track_level(first, second, px, py, gx, gy, radius, iterations):
    """Improve (gx, gy), the position in `second` of the patch at (px, py) in `first`."""
    size = 2 * radius + 1
    height, width = first.shape
    # The patch can cross the border: a coarse level is small. The centre must be inside.
    if not (1 <= px < width - 1 and 1 <= py < height - 1):
        return gx, gy, -1.0
    template = np.empty((size, size))
    grad = np.empty((size, size, 2))
    mean = 0.0
    hxx, hxy, hyy, mean_x, mean_y = 0.0, 0.0, 0.0, 0.0, 0.0
    for i in range(size):
        for j in range(size):
            x, y = px + j - radius, py + i - radius
            template[i, j] = sample(first, x, y)
            grad[i, j, 0] = 0.5 * (sample(first, x + 1, y) - sample(first, x - 1, y))
            grad[i, j, 1] = 0.5 * (sample(first, x, y + 1) - sample(first, x, y - 1))
            mean += template[i, j]
            mean_x += grad[i, j, 0]
            mean_y += grad[i, j, 1]
    n = size * size
    mean, mean_x, mean_y = mean / n, mean_x / n, mean_y / n
    for i in range(size):
        for j in range(size):
            template[i, j] -= mean
            grad[i, j, 0] -= mean_x
            grad[i, j, 1] -= mean_y
            hxx += grad[i, j, 0] ** 2
            hxy += grad[i, j, 0] * grad[i, j, 1]
            hyy += grad[i, j, 1] ** 2
    det = hxx * hyy - hxy * hxy
    if det < 1e-3:
        return gx, gy, -1.0

    window = np.empty((size, size))
    error = -1.0
    for _ in range(iterations):
        if not (1 <= gx < width - 1 and 1 <= gy < height - 1):
            return gx, gy, -1.0
        mean = 0.0
        for i in range(size):
            for j in range(size):
                window[i, j] = sample(second, gx + j - radius, gy + i - radius)
                mean += window[i, j]
        mean /= n
        bx, by, error = 0.0, 0.0, 0.0
        for i in range(size):
            for j in range(size):
                difference = window[i, j] - mean - template[i, j]
                bx += grad[i, j, 0] * difference
                by += grad[i, j, 1] * difference
                error += abs(difference)
        error /= n
        dx = (hyy * bx - hxy * by) / det
        dy = (hxx * by - hxy * bx) / det
        gx -= dx
        gy -= dy
        if dx * dx + dy * dy < 1e-4:
            break
    return gx, gy, error


@njit(parallel=True, cache=True)
def _track(first, second, points, guess, radius, iterations):
    count = len(points)
    out = np.empty((count, 2))
    error = np.empty(count)
    top = len(first) - 1
    for k in prange(count):
        gx, gy = guess[k, 0] / 2**top, guess[k, 1] / 2**top
        for level in range(top, -1, -1):
            scale = 1.0 / 2**level
            nx, ny, e = _track_level(first[level], second[level], points[k, 0] * scale,
                                     points[k, 1] * scale, gx, gy, radius, iterations)
            if e >= 0:  # keep the guess if a coarse level fails near the border
                gx, gy = nx, ny
            if level > 0:
                gx, gy = 2 * gx, 2 * gy
        out[k, 0], out[k, 1] = gx, gy
        error[k] = e
    return out, error


def track(
    first: tuple[np.ndarray, ...],
    second: tuple[np.ndarray, ...],
    points: np.ndarray,
    guess: np.ndarray | None = None,
    radius: int = 7,
    iterations: int = 20,
    max_error: float = 14.0,
    max_round_trip: float = 0.7,
    solve=_track,
) -> tuple[np.ndarray, np.ndarray]:
    """Positions of `points` in the second pyramid and a mask of the good ones.

    A point is good if the patch difference is small and if the track from the second image
    back to the first one ends near the start. `solve` is `_track` or its CUDA version.
    """
    if not len(points):
        return np.empty((0, 2)), np.zeros(0, bool)
    points = np.asarray(points, float)
    guess = points if guess is None else np.asarray(guess, float)
    moved, error = solve(first, second, points, guess, radius, iterations)
    # The start of the return track is shifted, so that it does not begin at the answer.
    back, back_error = solve(second, first, moved, moved + (points - guess), radius, iterations)
    good = (error >= 0) & (error < max_error) & (back_error >= 0)
    good &= np.linalg.norm(back - points, axis=1) < max_round_trip
    return moved, good
