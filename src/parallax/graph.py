"""Pose graph: poses that agree as well as possible with measured relative motions.

An edge (i, j, Z) says that inverse(T_i) T_j = Z. The residual is log(inverse(Z) inverse(T_i) T_j),
a twist in the frame of pose j. Gauss-Newton updates T <- T exp(xi). The first pose is fixed.
The Jacobians use the approximation that the residual is small.
"""

from dataclasses import dataclass

import numpy as np

from . import se3


@dataclass(frozen=True)
class Edge:
    first: int
    second: int
    motion: np.ndarray  # T_first_second
    information: np.ndarray  # (6, 6), inverse covariance of the twist (translation, rotation)


def adjoint(transform: np.ndarray) -> np.ndarray:
    """Ad with T exp(xi) = exp(Ad xi) T, for xi = (translation, rotation)."""
    r, t = transform[:3, :3], transform[:3, 3]
    out = np.zeros((6, 6))
    out[:3, :3] = out[3:, 3:] = r
    out[:3, 3:] = se3.skew(t) @ r
    return out


def residual(poses: np.ndarray, edge: Edge) -> np.ndarray:
    found = se3.inverse(poses[edge.first]) @ poses[edge.second]
    return se3.log(se3.inverse(edge.motion) @ found)


def optimize(poses: np.ndarray, edges: list[Edge], iterations: int = 20) -> np.ndarray:
    poses = poses.copy()
    size = 6 * len(poses)
    for _ in range(iterations):
        hessian = np.zeros((size, size))
        gradient = np.zeros(size)
        for edge in edges:
            i, j = edge.first, edge.second
            error = residual(poses, edge)
            blocks = {
                i: -adjoint(se3.inverse(poses[j]) @ poses[i]),
                j: np.eye(6),
            }
            for a, jac_a in blocks.items():
                weighted = jac_a.T @ edge.information
                gradient[6 * a : 6 * a + 6] += weighted @ error
                for b, jac_b in blocks.items():
                    hessian[6 * a : 6 * a + 6, 6 * b : 6 * b + 6] += weighted @ jac_b
        step = np.zeros(size)
        step[6:] = -np.linalg.solve(hessian[6:, 6:] + 1e-9 * np.eye(size - 6), gradient[6:])
        for k in range(1, len(poses)):
            poses[k] = poses[k] @ se3.exp(step[6 * k : 6 * k + 6])
        if np.abs(step).max() < 1e-9:
            break
    return poses
