"""Oracles: scipy rotations and least squares, finite differences, and exact synthetic data."""

import numpy as np
from scipy.linalg import expm
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from stereotrail import pose, se3
from stereotrail.camera import StereoCamera

CAMERA = StereoCamera(1000, 400, 600.0, 600.0, 500.0, 200.0, 0.5)


def random_points(rng, count):
    return rng.uniform([-10, -3, 4], [10, 2, 40], size=(count, 3))


def test_exp_agrees_with_the_matrix_exponential():
    rng = np.random.default_rng(1)
    for scale in (1e-10, 0.3, 2.5):
        xi = rng.normal(size=6)
        xi[3:] *= scale / np.linalg.norm(xi[3:])
        generator = np.zeros((4, 4))
        generator[:3, :3] = se3.skew(xi[3:])
        generator[:3, 3] = xi[:3]
        np.testing.assert_allclose(se3.exp(xi), expm(generator), atol=1e-12)
        np.testing.assert_allclose(se3.log(se3.exp(xi)), xi, atol=1e-9)


def test_triangulate_inverts_project():
    points = random_points(np.random.default_rng(2), 50)
    np.testing.assert_allclose(CAMERA.triangulate(CAMERA.project(points)), points, atol=1e-9)


def test_align_agrees_with_scipy():
    rng = np.random.default_rng(3)
    source = rng.normal(size=(30, 3))
    target = Rotation.random(random_state=4).apply(source) + rng.normal(0, 0.1, (30, 3)) + 2.0
    weights = rng.uniform(0.1, 1.0, 30)
    w = weights / weights.sum()
    best, _ = Rotation.align_vectors(target - w @ target, source - w @ source, weights=weights)
    np.testing.assert_allclose(
        pose.align(source, target, weights)[:3, :3], best.as_matrix(), atol=1e-9
    )


def test_projection_jacobian_agrees_with_finite_differences():
    points = random_points(np.random.default_rng(5), 10)
    analytic = pose.projection_jacobian(CAMERA, points)
    step = 1e-6
    for axis in range(3):
        offset = np.eye(3)[axis] * step
        numeric = (CAMERA.project(points + offset) - CAMERA.project(points - offset)) / (2 * step)
        np.testing.assert_allclose(analytic[:, :, axis], numeric, rtol=1e-5, atol=1e-6)


def test_point_covariance_agrees_with_monte_carlo():
    rng = np.random.default_rng(6)
    mean = CAMERA.project(np.array([[3.0, 1.0, 12.0]]))
    samples = CAMERA.triangulate(mean + rng.normal(0, 0.1, (400000, 3)))
    np.testing.assert_allclose(
        np.cov(samples.T), CAMERA.point_covariance(mean, 0.1)[0], rtol=0.02, atol=1e-5
    )


def test_refine_agrees_with_scipy_least_squares():
    rng = np.random.default_rng(7)
    points = random_points(rng, 60)
    truth = se3.exp(np.array([0.1, -0.05, -1.0, 0.01, 0.03, -0.02]))
    observed = CAMERA.project(se3.apply(truth, points)) + rng.normal(0, 0.3, (60, 3))
    ours = pose.refine(CAMERA, np.eye(4), points, observed, huber=1e9, iterations=30)

    def cost(xi):
        return pose.residuals(CAMERA, se3.exp(xi), points, observed).ravel()

    reference = se3.exp(least_squares(cost, np.zeros(6), xtol=1e-12, ftol=1e-12).x)
    np.testing.assert_allclose(ours, reference, atol=1e-5)


def test_estimate_rejects_outliers():
    rng = np.random.default_rng(8)
    points = random_points(rng, 300)
    truth = se3.exp(np.array([0.02, 0.0, -0.9, 0.0, 0.05, 0.0]))
    first = CAMERA.project(points)
    second = CAMERA.project(se3.apply(truth, points)) + rng.normal(0, 0.1, (300, 3))
    wrong = rng.random(300) < 0.4
    second[wrong] += rng.uniform(5, 60, (wrong.sum(), 1))
    result = pose.estimate(CAMERA, first, second, rng)
    assert not (result.inliers & wrong).any()
    assert (result.inliers & ~wrong).sum() > 0.95 * (~wrong).sum()
    assert np.linalg.norm(se3.log(result.transform @ se3.inverse(truth))) < 2e-3
