"""Disparity of single features in a rectified pair.

A search along the row finds the integer disparity with the smallest zero-mean sum of
absolute differences. Gauss-Newton steps along the row then give the fraction of a pixel.
A match must be unique and must agree with the search from right to left.
"""

import numpy as np
from numba import njit, prange

from .image import bilinear


@njit(cache=True)
def _patch(image, x, y, radius, out):
    mean = 0.0
    size = 2 * radius + 1
    for i in range(size):
        for j in range(size):
            out[i, j] = bilinear(image, x + j - radius, y + i - radius)
            mean += out[i, j]
    mean /= size * size
    for i in range(size):
        for j in range(size):
            out[i, j] -= mean


@njit(cache=True)
def _search(reference, image, x, y, radius, direction, max_disparity, costs):
    """Best integer d with `image` at x + direction * d. Fills costs[d]."""
    size = 2 * radius + 1
    window = np.empty((size, size))
    best, best_d = 1e18, -1
    width = image.shape[1]
    for d in range(max_disparity + 1):
        xx = x + direction * d
        if not radius + 1 <= xx < width - radius - 2:
            costs[d] = 1e18
            continue
        _patch(image, xx, y, radius, window)
        cost = 0.0
        for i in range(size):
            for j in range(size):
                cost += abs(window[i, j] - reference[i, j])
        costs[d] = cost / (size * size)
        if costs[d] < best:
            best, best_d = costs[d], d
    return best_d


@njit(parallel=True, cache=True)
def _match(left, right, points, radius, max_disparity, max_cost, uniqueness):
    count = len(points)
    disparity = np.full(count, np.nan)
    height, width = left.shape
    size = 2 * radius + 1
    for k in prange(count):
        x, y = points[k, 0], points[k, 1]
        if not (radius + 2 <= x < width - radius - 2 and radius + 2 <= y < height - radius - 2):
            continue
        reference = np.empty((size, size))
        _patch(left, x, y, radius, reference)
        costs = np.empty(max_disparity + 1)
        d = _search(reference, right, x, y, radius, -1, max_disparity, costs)
        if d < 0 or costs[d] > max_cost:
            continue
        second = 1e18
        for other in range(max_disparity + 1):
            if abs(other - d) > 1:
                second = min(second, costs[other])
        if costs[d] > uniqueness * second:
            continue

        # Right-to-left check from the matched patch.
        match = np.empty((size, size))
        _patch(right, x - d, y, radius, match)
        back = _search(match, left, x - d, y, radius, 1, max_disparity, costs)
        if back < 0 or abs(back - d) > 1:
            continue

        # Gauss-Newton on the shift along the row, with the gradient of the left patch.
        gradient = np.empty((size, size))
        hessian, mean = 0.0, 0.0
        for i in range(size):
            for j in range(size):
                gradient[i, j] = 0.5 * (bilinear(left, x + j - radius + 1, y + i - radius)
                                        - bilinear(left, x + j - radius - 1, y + i - radius))
                mean += gradient[i, j]
        mean /= size * size
        for i in range(size):
            for j in range(size):
                gradient[i, j] -= mean
                hessian += gradient[i, j] ** 2
        if hessian < 1e-3:
            continue
        xr = x - d
        converged = False
        window = np.empty((size, size))
        for _ in range(10):
            if not radius + 1 <= xr < width - radius - 2:
                break
            _patch(right, xr, y, radius, window)
            step = 0.0
            for i in range(size):
                for j in range(size):
                    step += gradient[i, j] * (window[i, j] - reference[i, j])
            step /= hessian
            xr -= step
            if abs(step) < 5e-3:
                converged = True
                break
        if converged and abs((x - xr) - d) < 1.0 and x - xr > 0.3:
            disparity[k] = x - xr
    return disparity


def match(
    left: np.ndarray,
    right: np.ndarray,
    points: np.ndarray,
    radius: int = 5,
    max_disparity: int = 128,
    max_cost: float = 14.0,
    uniqueness: float = 0.85,
) -> np.ndarray:
    """(N,) disparity of each left point, NaN where no reliable match exists."""
    if not len(points):
        return np.empty(0)
    return _match(left, right, np.asarray(points, float), radius, max_disparity, max_cost,
                  uniqueness)
