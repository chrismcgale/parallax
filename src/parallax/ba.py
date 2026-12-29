"""Bundle adjustment of a window of poses and points with stereo measurements.

Unknowns: each camera pose (world to camera, T_cw) except the fixed ones, and each point.
Cost: Huber loss of the reprojection error (uL, v, uR). Solver: Levenberg-Marquardt. The
point blocks of the normal equations are diagonal, so the Schur complement leaves a small
dense system for the cameras (Triggs et al., "Bundle adjustment, a modern synthesis").
"""

from dataclasses import dataclass

import numpy as np

from . import se3
from .camera import StereoCamera
from .pose import projection_jacobian


@dataclass
class Problem:
    poses: np.ndarray  # (C, 4, 4) T_cw
    points: np.ndarray  # (P, 3) world
    camera_index: np.ndarray  # (M,) camera of each measurement
    point_index: np.ndarray  # (M,) point of each measurement
    observed: np.ndarray  # (M, 3)
    fixed: int = 1  # the first `fixed` poses do not move


def _project(camera, problem, poses, points):
    rotation = poses[problem.camera_index, :3, :3]
    local = np.einsum("mij,mj->mi", rotation, points[problem.point_index])
    return local + poses[problem.camera_index, :3, 3]


def _loss(errors: np.ndarray, delta: float) -> float:
    norm = np.linalg.norm(errors, axis=1)
    return float(np.sum(np.where(norm < delta, 0.5 * norm**2, delta * (norm - 0.5 * delta))))


def jacobians(camera: StereoCamera, problem: Problem, poses, points):
    """Residuals (M, 3), derivative by the pose (M, 3, 6) and by the point (M, 3, 3).

    The pose update is T <- exp(xi) T.
    """
    local = _project(camera, problem, poses, points)
    residual = camera.project(local) - problem.observed
    projection = projection_jacobian(camera, local)
    by_twist = np.concatenate(
        [np.broadcast_to(np.eye(3), (len(local), 3, 3)), -se3.skew(local)], axis=2
    )
    by_point = projection @ poses[problem.camera_index, :3, :3]
    return residual, projection @ by_twist, by_point


def solve(
    camera: StereoCamera, problem: Problem, huber: float = 1.0, iterations: int = 8
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Returns the poses, the points and the cost after each accepted step."""
    poses, points = problem.poses.copy(), problem.points.copy()
    cameras, count = len(poses), len(points)
    free = cameras - problem.fixed
    damping = 1e-4
    cost = _loss(camera.project(_project(camera, problem, poses, points)) - problem.observed,
                 huber)
    history = [cost]
    for _ in range(iterations):
        residual, by_pose, by_point = jacobians(camera, problem, poses, points)
        norm = np.linalg.norm(residual, axis=1)
        weight = np.minimum(1.0, huber / np.maximum(norm, 1e-12))
        weighted_pose = by_pose * weight[:, None, None]
        weighted_point = by_point * weight[:, None, None]

        h_pp = np.zeros((count, 3, 3))
        np.add.at(h_pp, problem.point_index, by_point.transpose(0, 2, 1) @ weighted_point)
        g_p = np.zeros((count, 3))
        np.add.at(g_p, problem.point_index,
                  np.einsum("mri,mr->mi", weighted_point, residual))
        moving = problem.camera_index >= problem.fixed
        column = problem.camera_index[moving] - problem.fixed
        h_cc = np.zeros((free, 6, 6))
        np.add.at(h_cc, column, by_pose[moving].transpose(0, 2, 1) @ weighted_pose[moving])
        g_c = np.zeros((free, 6))
        np.add.at(g_c, column, np.einsum("mri,mr->mi", weighted_pose[moving], residual[moving]))
        cross = np.zeros((count, free, 6, 3))
        np.add.at(cross, (problem.point_index[moving], column),
                  by_pose[moving].transpose(0, 2, 1) @ weighted_point[moving])

        while True:
            # Marquardt damping scales the diagonal.
            damp = np.eye(3) * (damping * np.einsum("pii->pi", h_pp) + 1e-9)[:, None, :]
            inverse = np.linalg.inv(h_pp + damp)
            scaled = np.einsum("pcik,pkl->pcil", cross, inverse)
            schur = -np.einsum("pcik,pdjk->cidj", scaled, cross, optimize=True)
            rhs = -g_c + np.einsum("pcik,pk->ci", scaled, g_p)
            for c in range(free):
                schur[c, :, c] += h_cc[c] + damping * np.diag(np.diag(h_cc[c])) + 1e-9 * np.eye(6)
            step_c = np.linalg.solve(schur.reshape(6 * free, 6 * free), rhs.ravel())
            step_c = step_c.reshape(free, 6)
            step_p = -np.einsum(
                "pij,pj->pi", inverse, g_p + np.einsum("pcik,ci->pk", cross, step_c)
            )
            new_poses = poses.copy()
            for c in range(free):
                new_poses[c + problem.fixed] = se3.exp(step_c[c]) @ poses[c + problem.fixed]
            new_points = points + step_p
            new_cost = _loss(
                camera.project(_project(camera, problem, new_poses, new_points))
                - problem.observed,
                huber,
            )
            if new_cost < cost:
                break
            damping *= 10
            if damping > 1e6:
                return poses, points, history
        gain = (cost - new_cost) / cost
        poses, points, cost = new_poses, new_points, new_cost
        history.append(cost)
        damping = max(damping / 10, 1e-7)
        if gain < 1e-4:
            break
    return poses, points, history
