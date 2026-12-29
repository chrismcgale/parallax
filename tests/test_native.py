"""Oracle: the numpy code in ba.py and pose.py, on the same inputs."""

import numpy as np
import pytest
from test_ba import CAMERA, make_problem

from parallax import ba, native, pose, render, se3, world
from parallax.camera import StereoCamera
from parallax.odometry import Config, Odometry


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("fixed", [1, 2])
def test_bundle_adjustment_agrees_with_the_reference(seed, fixed):
    problem, _, _ = make_problem(0.4, cameras=8, count=200, seed=seed, fixed=fixed)
    rng = np.random.default_rng(seed)
    # Remove measurements, so that each point has its own set of cameras, and add wrong ones.
    keep = rng.random(len(problem.observed)) < 0.6
    problem.camera_index = problem.camera_index[keep]
    problem.point_index = problem.point_index[keep]
    problem.observed = problem.observed[keep]
    problem.observed[::23] += 20.0
    poses, points, history = ba.solve(CAMERA, problem, iterations=10)
    found_poses, found_points, found_history = native.solve(CAMERA, problem, iterations=10)
    assert len(found_history) == len(history)
    np.testing.assert_allclose(found_history, history, rtol=1e-8)
    np.testing.assert_allclose(found_poses, poses, atol=1e-7)
    np.testing.assert_allclose(found_points, points, atol=1e-6)


def test_bundle_adjustment_does_not_change_its_input():
    problem, _, _ = make_problem(0.4)
    poses, points = problem.poses.copy(), problem.points.copy()
    native.solve(CAMERA, problem)
    np.testing.assert_array_equal(problem.poses, poses)
    np.testing.assert_array_equal(problem.points, points)


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_pose_agrees_with_the_reference(seed):
    rng = np.random.default_rng(seed)
    points = rng.uniform([-8, -3, 6], [8, 2, 40], size=(300, 3))
    motion = se3.exp(rng.normal(0, [0.1, 0.05, 0.3, 0.01, 0.03, 0.01]))
    first = CAMERA.project(points) + rng.normal(0, 0.2, (300, 3))
    second = CAMERA.project(se3.apply(motion, points)) + rng.normal(0, 0.2, (300, 3))
    second[::5] += rng.uniform(-30, 30, second[::5].shape)
    reference = pose.estimate(CAMERA, first, second, np.random.default_rng(seed))
    found = native.estimate(CAMERA, first, second, np.random.default_rng(seed))
    np.testing.assert_array_equal(found.inliers, reference.inliers)
    np.testing.assert_allclose(found.transform, reference.transform, atol=1e-9)


def test_odometry_agrees_with_the_reference_over_a_full_window():
    camera = StereoCamera(640, 240, 350.0, 350.0, 319.5, 119.5, 0.5)
    town = world.build_town(moving=False)
    renderer = render.Renderer(town, camera)
    frames = [renderer.stereo(pose_wc, k)
              for k, pose_wc in enumerate(world.drive(town, frames=640)[40:52])]
    found = {}
    for solver in ("reference", "native"):
        odometry = Odometry(camera, Config(window=8, solver=solver))
        live = [odometry.process(left, right).pose for left, right, _ in frames]
        found[solver] = np.array(live), np.array(odometry.trajectory)
    for reference, compiled in zip(*found.values(), strict=True):
        np.testing.assert_allclose(compiled, reference, atol=1e-6)


def test_unknown_solver_is_an_error():
    with pytest.raises(ValueError, match="unknown solver"):
        Odometry(CAMERA, Config(solver="gpu"))
