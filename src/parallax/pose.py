"""Relative pose from two sets of stereo measurements of the same points.

1. RANSAC (Fischler and Bolles) on three-point rigid alignments (Arun et al.; Umeyama).
2. Weighted alignment of the inliers.
3. Gauss-Newton on the reprojection error in the second image pair, with a Huber weight.

The result T maps points from the first camera frame to the second one.
"""

from dataclasses import dataclass

import numpy as np

from . import se3
from .camera import StereoCamera


def align(source: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Rigid T that minimizes sum w |target - T source|^2 (closed form with an SVD)."""
    w = np.ones(len(source)) if weights is None else weights
    w = w / w.sum()
    source_mean, target_mean = w @ source, w @ target
    cross = (target - target_mean).T @ ((source - source_mean) * w[:, None])
    u, _, vt = np.linalg.svd(cross)
    sign = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ sign @ vt
    return se3.make(rotation, target_mean - rotation @ source_mean)


def _align_batch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """align() for (K, 3, 3) samples. Returns (K, 3, 3) rotations and (K, 3) translations."""
    source_mean, target_mean = source.mean(1), target.mean(1)
    cross = (target - target_mean[:, None]).transpose(0, 2, 1) @ (source - source_mean[:, None])
    u, _, vt = np.linalg.svd(cross)
    u[:, :, 2] *= np.sign(np.linalg.det(u @ vt))[:, None]
    rotation = u @ vt
    translation = target_mean - np.einsum("kij,kj->ki", rotation, source_mean)
    return rotation, translation


def residuals(
    camera: StereoCamera, transform: np.ndarray, points: np.ndarray, observed: np.ndarray
) -> np.ndarray:
    """(N, 3) reprojection errors in pixels of points moved by `transform`."""
    return camera.project(se3.apply(transform, points)) - observed


def votes(
    camera: StereoCamera,
    rotation: np.ndarray,
    translation: np.ndarray,
    source: np.ndarray,
    observed: np.ndarray,
    threshold: float,
) -> np.ndarray:
    """(K, N) True where point n is an inlier of hypothesis k."""
    moved = np.einsum("kij,nj->kni", rotation, source) + translation[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = camera.project(moved.reshape(-1, 3)).reshape(len(rotation), len(source), 3)
    error = np.linalg.norm(projected - observed, axis=2)
    return (error < threshold) & (moved[:, :, 2] > 0)


def projection_jacobian(camera: StereoCamera, points: np.ndarray) -> np.ndarray:
    """(N, 3, 3) derivative of (uL, v, uR) with respect to the camera point."""
    x, y, z = points.T
    jac = np.zeros((len(points), 3, 3))
    jac[:, 0, 0] = jac[:, 2, 0] = camera.fx / z
    jac[:, 1, 1] = camera.fy / z
    jac[:, 0, 2] = -camera.fx * x / z**2
    jac[:, 1, 2] = -camera.fy * y / z**2
    jac[:, 2, 2] = -camera.fx * (x - camera.baseline) / z**2
    return jac


def huber_weights(errors: np.ndarray, delta: float) -> np.ndarray:
    norm = np.linalg.norm(errors, axis=1)
    return np.minimum(1.0, delta / np.maximum(norm, 1e-12))


def refine(
    camera: StereoCamera,
    transform: np.ndarray,
    points: np.ndarray,
    observed: np.ndarray,
    huber: float = 1.0,
    iterations: int = 10,
) -> np.ndarray:
    """Gauss-Newton with a left perturbation: T <- exp(xi) T."""
    for _ in range(iterations):
        moved = se3.apply(transform, points)
        error = camera.project(moved) - observed
        # d(exp(xi) p) / d xi = [I, -skew(p)]
        point_jac = np.concatenate(
            [np.broadcast_to(np.eye(3), (len(points), 3, 3)), -se3.skew(moved)], axis=2
        )
        jac = projection_jacobian(camera, moved) @ point_jac
        w = huber_weights(error, huber)
        hessian = np.einsum("n,nri,nrj->ij", w, jac, jac)
        gradient = np.einsum("n,nri,nr->i", w, jac, error)
        step = -np.linalg.solve(hessian + 1e-9 * np.eye(6), gradient)
        transform = se3.exp(step) @ transform
        if np.linalg.norm(step) < 1e-8:
            break
    return transform


@dataclass
class PoseResult:
    transform: np.ndarray
    inliers: np.ndarray  # bool, one for each input point


def estimate(
    camera: StereoCamera,
    first: np.ndarray,
    second: np.ndarray,
    rng: np.random.Generator,
    hypotheses: int = 200,
    threshold: float = 1.5,
    refine_reprojection: bool = True,
    count_votes=votes,
    refine_pose=refine,
) -> PoseResult | None:
    """Pose of the second pair from (N, 3) measurements (uL, v, uR) in both pairs.

    A point is an inlier if its reprojection error in the second pair is below `threshold` pixels.
    """
    count = len(first)
    if count < 6:
        return None
    source, target = camera.triangulate(first), camera.triangulate(second)

    picks = rng.integers(0, count, size=(hypotheses, 3))
    rotation, translation = _align_batch(source[picks], target[picks])
    agree = count_votes(camera, rotation, translation, source, second, threshold)
    best = int(agree.sum(1).argmax())
    inliers = agree[best]
    if inliers.sum() < 6:
        return None
    transform = se3.make(rotation[best], translation[best])

    for _ in range(2):
        if refine_reprojection:
            transform = refine_pose(camera, transform, source[inliers], second[inliers])
        else:
            # Far points have a large depth error: weight by the inverse variance of the point.
            variance = np.trace(camera.point_covariance(second[inliers]), axis1=1, axis2=2)
            transform = align(source[inliers], target[inliers], 1.0 / variance)
        error = np.linalg.norm(residuals(camera, transform, source, second), axis=1)
        updated = error < threshold
        if updated.sum() < 6:
            break
        inliers = updated
    return PoseResult(transform, inliers)
