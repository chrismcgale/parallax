"""Rectified stereo camera model.

Camera axes: x right, y down, z forward. A pose T_wc maps camera points to the world.
A stereo measurement of one point is (uL, v, uR).
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class StereoCamera:
    """Rectified pinhole pair. The right camera is `baseline` metres along +x of the left one."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    baseline: float

    def project(self, points: np.ndarray) -> np.ndarray:
        """(N, 3) camera points to (N, 3) measurements (uL, v, uR)."""
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        u_left = self.fx * x / z + self.cx
        v = self.fy * y / z + self.cy
        return np.column_stack([u_left, v, u_left - self.fx * self.baseline / z])

    def triangulate(self, measurements: np.ndarray) -> np.ndarray:
        """(N, 3) measurements to camera points: z = fx * baseline / disparity."""
        u_left, v, u_right = measurements.T
        z = self.fx * self.baseline / (u_left - u_right)
        return np.column_stack(
            [(u_left - self.cx) * z / self.fx, (v - self.cy) * z / self.fy, z]
        )

    def point_covariance(self, measurements: np.ndarray, sigma: float = 0.5) -> np.ndarray:
        """(N, 3, 3) covariance of triangulated points for pixel noise `sigma` (first order)."""
        u_left, v, u_right = measurements.T
        d = u_left - u_right
        b = self.baseline
        aspect = self.fx / self.fy
        jac = np.zeros((len(measurements), 3, 3))
        jac[:, 0, 0] = b / d - b * (u_left - self.cx) / d**2
        jac[:, 0, 2] = b * (u_left - self.cx) / d**2
        jac[:, 1, 0] = -b * (v - self.cy) * aspect / d**2
        jac[:, 1, 1] = b * aspect / d
        jac[:, 1, 2] = b * (v - self.cy) * aspect / d**2
        jac[:, 2, 0] = -self.fx * b / d**2
        jac[:, 2, 2] = self.fx * b / d**2
        return sigma**2 * jac @ jac.transpose(0, 2, 1)
