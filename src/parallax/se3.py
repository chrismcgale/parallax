"""Rigid transforms as 4x4 matrices, with the exponential map for small updates."""

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    """(..., 3) vectors to (..., 3, 3) matrices with skew(a) b = a x b."""
    out = np.zeros((*v.shape[:-1], 3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def exp(xi: np.ndarray) -> np.ndarray:
    """Transform from the twist xi = (rho, phi): translation part first, then rotation."""
    rho, phi = xi[:3], xi[3:]
    theta = np.linalg.norm(phi)
    k = skew(phi)
    if theta < 1e-8:
        a, b, c = 1.0, 0.5, 1.0 / 6.0
    else:
        a = np.sin(theta) / theta
        b = (1.0 - np.cos(theta)) / theta**2
        c = (theta - np.sin(theta)) / theta**3
    out = np.eye(4)
    out[:3, :3] = np.eye(3) + a * k + b * k @ k
    out[:3, 3] = (np.eye(3) + b * k + c * k @ k) @ rho
    return out


def log(transform: np.ndarray) -> np.ndarray:
    """Inverse of exp, for rotation angles below pi."""
    r = transform[:3, :3]
    theta = np.arccos(np.clip((np.trace(r) - 1.0) / 2.0, -1.0, 1.0))
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if theta < 1e-8:
        phi = w / 2.0
        c = 1.0 / 12.0
    else:
        phi = w * theta / (2.0 * np.sin(theta))
        c = (1.0 - theta * np.sin(theta) / (2.0 * (1.0 - np.cos(theta)))) / theta**2
    k = skew(phi)
    v_inv = np.eye(3) - 0.5 * k + c * k @ k
    return np.concatenate([v_inv @ transform[:3, 3], phi])


def inverse(transform: np.ndarray) -> np.ndarray:
    r, t = transform[:3, :3], transform[:3, 3]
    out = np.eye(4)
    out[:3, :3] = r.T
    out[:3, 3] = -r.T @ t
    return out


def apply(transform: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def make(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rotation
    out[:3, 3] = translation
    return out


def rotation_angle(rotation: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)))
