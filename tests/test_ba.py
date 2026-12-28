"""Oracles: finite differences and scipy.optimize.least_squares on the same cost."""

import numpy as np
from scipy.optimize import least_squares

from stereotrail import ba, se3
from stereotrail.camera import StereoCamera

CAMERA = StereoCamera(1000, 400, 600.0, 600.0, 500.0, 200.0, 0.5)


def make_problem(noise, cameras=4, count=25, seed=1, fixed=1):
    rng = np.random.default_rng(seed)
    points = rng.uniform([-8, -3, 8], [8, 2, 30], size=(count, 3))
    poses = np.array(
        [se3.exp(np.array([0.05 * k, 0, -0.8 * k, 0, 0.02 * k, 0])) for k in range(cameras)]
    )
    camera_index = np.repeat(np.arange(cameras), count)
    point_index = np.tile(np.arange(count), cameras)
    observed = np.vstack([CAMERA.project(se3.apply(t, points)) for t in poses])
    observed += rng.normal(0, noise, observed.shape)
    start_poses = poses.copy()
    for k in range(fixed, cameras):
        start_poses[k] = se3.exp(rng.normal(0, 0.02, 6)) @ poses[k]
    start_points = points + rng.normal(0, 0.3, points.shape)
    problem = ba.Problem(start_poses, start_points, camera_index, point_index, observed, fixed)
    return problem, poses, points


def test_jacobians_agree_with_finite_differences():
    problem, _, _ = make_problem(0.5, count=6)
    residual, by_pose, by_point = ba.jacobians(CAMERA, problem, problem.poses, problem.points)
    step = 1e-6

    def residual_for(poses, points):
        return ba.jacobians(CAMERA, problem, poses, points)[0]

    for axis in range(6):
        twist = np.eye(6)[axis] * step
        high = residual_for(np.array([se3.exp(twist) @ t for t in problem.poses]), problem.points)
        low = residual_for(np.array([se3.exp(-twist) @ t for t in problem.poses]), problem.points)
        np.testing.assert_allclose(by_pose[:, :, axis], (high - low) / (2 * step), rtol=1e-5,
                                   atol=1e-5)
    for axis in range(3):
        offset = np.eye(3)[axis] * step
        high = residual_for(problem.poses, problem.points + offset)
        low = residual_for(problem.poses, problem.points - offset)
        np.testing.assert_allclose(by_point[:, :, axis], (high - low) / (2 * step), rtol=1e-5,
                                   atol=1e-5)


def test_exact_data_gives_the_true_state():
    problem, poses, points = make_problem(0.0)
    found_poses, found_points, history = ba.solve(CAMERA, problem, iterations=30)
    assert history[-1] < 1e-10
    np.testing.assert_allclose(found_poses, poses, atol=1e-6)
    np.testing.assert_allclose(found_points, points, atol=1e-5)


def test_solution_agrees_with_scipy():
    problem, _, _ = make_problem(0.4)
    found_poses, found_points, history = ba.solve(CAMERA, problem, huber=1e9, iterations=40)
    cameras, count = len(problem.poses), len(problem.points)

    def unpack(x):
        poses = problem.poses.copy()
        for k in range(1, cameras):
            poses[k] = se3.exp(x[6 * (k - 1) : 6 * k]) @ problem.poses[k]
        return poses, x[6 * (cameras - 1) :].reshape(count, 3)

    def residual(x):
        poses, points = unpack(x)
        return ba.jacobians(CAMERA, problem, poses, points)[0].ravel()

    start = np.concatenate([np.zeros(6 * (cameras - 1)), problem.points.ravel()])
    reference = least_squares(residual, start, xtol=1e-12, ftol=1e-12)
    np.testing.assert_allclose(history[-1], reference.cost, rtol=1e-6)
    ref_poses, ref_points = unpack(reference.x)
    np.testing.assert_allclose(found_poses, ref_poses, atol=1e-4)
    np.testing.assert_allclose(found_points, ref_points, atol=1e-2)


def test_huber_loss_limits_the_effect_of_a_wrong_measurement():
    problem, poses, _ = make_problem(0.1, count=40)
    problem.observed[45] += 30.0
    robust = ba.solve(CAMERA, problem, huber=1.0, iterations=30)[0]
    plain = ba.solve(CAMERA, problem, huber=1e9, iterations=30)[0]
    error = lambda found: np.abs(found - poses).max()  # noqa: E731
    assert error(robust) < 0.3 * error(plain)
