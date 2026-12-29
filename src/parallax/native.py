"""Compiled (numba) versions of the pose solver and of bundle adjustment.

`pose.py` and `ba.py` are the reference. The functions here have the same arguments, the same
results and the same steps. Each kernel runs on one thread and releases the GIL.

The point blocks of the normal equations are 3 x 3 and independent. The Schur complement goes
point by point, only over the cameras that see the point. The camera system is small (6 x 6
for each free pose), so a dense Cholesky factorization solves it.
"""

import numpy as np
from numba import njit

from . import ba, pose, se3
from .camera import StereoCamera

_KERNEL = dict(cache=True, nogil=True, error_model="numpy")


def _intrinsics(camera: StereoCamera) -> np.ndarray:
    return np.array([camera.fx, camera.fy, camera.cx, camera.cy, camera.baseline], np.float64)


@njit(**_KERNEL)
def _residual(k, x, y, z, observed, i, out):
    """out = (uL, v, uR) of the camera point (x, y, z) minus observed[i]."""
    u = k[0] * x / z + k[2]
    out[0] = u - observed[i, 0]
    out[1] = k[1] * y / z + k[3] - observed[i, 1]
    out[2] = u - k[0] * k[4] / z - observed[i, 2]


@njit(**_KERNEL)
def _projection_jacobian(k, x, y, z, jac):
    jac[0, 0] = jac[2, 0] = k[0] / z
    jac[0, 1] = jac[1, 0] = jac[2, 1] = 0.0
    jac[1, 1] = k[1] / z
    jac[0, 2] = -k[0] * x / (z * z)
    jac[1, 2] = -k[1] * y / (z * z)
    jac[2, 2] = -k[0] * (x - k[4]) / (z * z)


@njit(**_KERNEL)
def _twist_jacobian(jac, x, y, z, out):
    """out (3, 6) = jac [I, -skew(p)]."""
    for r in range(3):
        a, b, c = jac[r, 0], jac[r, 1], jac[r, 2]
        out[r, 0] = a
        out[r, 1] = b
        out[r, 2] = c
        out[r, 3] = c * y - b * z
        out[r, 4] = a * z - c * x
        out[r, 5] = b * x - a * y


@njit(**_KERNEL)
def _cost(k, poses, points, camera_index, point_index, observed, huber):
    """Huber loss of all measurements."""
    error = np.empty(3)
    total = 0.0
    for i in range(len(camera_index)):
        t = poses[camera_index[i]]
        p = points[point_index[i]]
        x = t[0, 0] * p[0] + t[0, 1] * p[1] + t[0, 2] * p[2] + t[0, 3]
        y = t[1, 0] * p[0] + t[1, 1] * p[1] + t[1, 2] * p[2] + t[1, 3]
        z = t[2, 0] * p[0] + t[2, 1] * p[1] + t[2, 2] * p[2] + t[2, 3]
        _residual(k, x, y, z, observed, i, error)
        norm = np.sqrt(error[0] ** 2 + error[1] ** 2 + error[2] ** 2)
        total += 0.5 * norm * norm if norm < huber else huber * (norm - 0.5 * huber)
    return total


@njit(**_KERNEL)
def _linearize(k, poses, points, camera_index, point_index, observed, huber, fixed,
               h_cc, g_c, h_pp, g_p, cross, sees):
    """Blocks of the weighted normal equations. cross[p, c] is the 6 x 3 block."""
    h_cc[:] = 0.0
    g_c[:] = 0.0
    h_pp[:] = 0.0
    g_p[:] = 0.0
    cross[:] = 0.0
    sees[:] = False
    error = np.empty(3)
    jac = np.empty((3, 3))
    by_pose = np.empty((3, 6))
    by_point = np.empty((3, 3))
    for i in range(len(camera_index)):
        camera, point = camera_index[i], point_index[i]
        t = poses[camera]
        p = points[point]
        x = t[0, 0] * p[0] + t[0, 1] * p[1] + t[0, 2] * p[2] + t[0, 3]
        y = t[1, 0] * p[0] + t[1, 1] * p[1] + t[1, 2] * p[2] + t[1, 3]
        z = t[2, 0] * p[0] + t[2, 1] * p[1] + t[2, 2] * p[2] + t[2, 3]
        _residual(k, x, y, z, observed, i, error)
        norm = np.sqrt(error[0] ** 2 + error[1] ** 2 + error[2] ** 2)
        weight = min(1.0, huber / max(norm, 1e-12))
        _projection_jacobian(k, x, y, z, jac)
        for r in range(3):
            for c in range(3):
                by_point[r, c] = jac[r, 0] * t[0, c] + jac[r, 1] * t[1, c] + jac[r, 2] * t[2, c]
        for a in range(3):
            for r in range(3):
                w = weight * by_point[r, a]
                g_p[point, a] += w * error[r]
                for b in range(3):
                    h_pp[point, a, b] += by_point[r, b] * w
        column = camera - fixed
        if column < 0:
            continue
        sees[point, column] = True
        _twist_jacobian(jac, x, y, z, by_pose)
        for a in range(6):
            for r in range(3):
                w = weight * by_pose[r, a]
                g_c[column, a] += w * error[r]
                for b in range(6):
                    h_cc[column, a, b] += w * by_pose[r, b]
                for b in range(3):
                    cross[point, column, a, b] += w * by_point[r, b]


@njit(**_KERNEL)
def _invert3(m, out):
    """Inverse of a symmetric 3 x 3 matrix by the adjugate."""
    a, b, c, d, e, f = m[0, 0], m[0, 1], m[0, 2], m[1, 1], m[1, 2], m[2, 2]
    c00, c01, c02 = d * f - e * e, c * e - b * f, b * e - c * d
    scale = 1.0 / (a * c00 + b * c01 + c * c02)
    out[0, 0] = c00 * scale
    out[0, 1] = out[1, 0] = c01 * scale
    out[0, 2] = out[2, 0] = c02 * scale
    out[1, 1] = (a * f - c * c) * scale
    out[1, 2] = out[2, 1] = (b * c - a * e) * scale
    out[2, 2] = (a * d - b * b) * scale


@njit(**_KERNEL)
def _cholesky_solve(a, b):
    """Solve a x = b for a symmetric positive matrix, in place. False if it is not positive.

    Only the lower triangle of `a` is read.
    """
    n = len(b)
    for j in range(n):
        total = a[j, j]
        for k in range(j):
            total -= a[j, k] * a[j, k]
        if not total > 0.0:
            return False
        a[j, j] = np.sqrt(total)
        for i in range(j + 1, n):
            value = a[i, j]
            for k in range(j):
                value -= a[i, k] * a[j, k]
            a[i, j] = value / a[j, j]
    for i in range(n):
        for k in range(i):
            b[i] -= a[i, k] * b[k]
        b[i] /= a[i, i]
    for i in range(n - 1, -1, -1):
        for k in range(i + 1, n):
            b[i] -= a[k, i] * b[k]
        b[i] /= a[i, i]
    return True


@njit(**_KERNEL)
def _step(damping, h_cc, g_c, h_pp, g_p, cross, sees, step_c, step_p):
    """One damped step by the Schur complement on the points. False if the solve fails."""
    count, free = len(h_pp), len(h_cc)
    schur = np.zeros((6 * free, 6 * free))
    rhs = np.zeros(6 * free)
    inverse = np.empty((count, 3, 3))
    damped = np.empty((3, 3))
    scaled = np.empty((free, 6, 3))
    for c in range(free):
        for a in range(6):
            rhs[6 * c + a] = -g_c[c, a]
            for b in range(6):
                schur[6 * c + a, 6 * c + b] = h_cc[c, a, b]
            schur[6 * c + a, 6 * c + a] += damping * h_cc[c, a, a] + 1e-9
    for p in range(count):
        damped[:] = h_pp[p]
        for a in range(3):
            damped[a, a] += damping * h_pp[p, a, a] + 1e-9
        _invert3(damped, inverse[p])
        for c in range(free):
            if not sees[p, c]:
                continue
            for a in range(6):
                for b in range(3):
                    scaled[c, a, b] = (cross[p, c, a, 0] * inverse[p, 0, b]
                                       + cross[p, c, a, 1] * inverse[p, 1, b]
                                       + cross[p, c, a, 2] * inverse[p, 2, b])
                rhs[6 * c + a] += (scaled[c, a, 0] * g_p[p, 0] + scaled[c, a, 1] * g_p[p, 1]
                                   + scaled[c, a, 2] * g_p[p, 2])
            # Lower triangle only.
            for d in range(c + 1):
                if not sees[p, d]:
                    continue
                for a in range(6):
                    for b in range(6):
                        schur[6 * c + a, 6 * d + b] -= (scaled[c, a, 0] * cross[p, d, b, 0]
                                                        + scaled[c, a, 1] * cross[p, d, b, 1]
                                                        + scaled[c, a, 2] * cross[p, d, b, 2])
    if not _cholesky_solve(schur, rhs):
        return False
    for c in range(free):
        for a in range(6):
            step_c[c, a] = rhs[6 * c + a]
    total = np.empty(3)
    for p in range(count):
        total[:] = g_p[p]
        for c in range(free):
            if not sees[p, c]:
                continue
            for b in range(3):
                for a in range(6):
                    total[b] += cross[p, c, a, b] * step_c[c, a]
        for a in range(3):
            step_p[p, a] = -(inverse[p, a, 0] * total[0] + inverse[p, a, 1] * total[1]
                             + inverse[p, a, 2] * total[2])
    return True


@njit(**_KERNEL)
def _solve(k, poses, points, camera_index, point_index, observed, fixed, huber, iterations):
    """The Levenberg-Marquardt loop of ba.solve. Changes `poses` and `points` in place."""
    count, free = len(points), len(poses) - fixed
    h_cc = np.empty((free, 6, 6))
    g_c = np.empty((free, 6))
    h_pp = np.empty((count, 3, 3))
    g_p = np.empty((count, 3))
    cross = np.empty((count, free, 6, 3))
    sees = np.empty((count, free), np.bool_)
    step_c = np.empty((free, 6))
    step_p = np.empty((count, 3))
    history = np.empty(iterations + 1)
    damping = 1e-4
    cost = _cost(k, poses, points, camera_index, point_index, observed, huber)
    history[0] = cost
    accepted = 0
    for _ in range(iterations):
        _linearize(k, poses, points, camera_index, point_index, observed, huber, fixed,
                   h_cc, g_c, h_pp, g_p, cross, sees)
        while True:
            new_cost = np.inf
            if _step(damping, h_cc, g_c, h_pp, g_p, cross, sees, step_c, step_p):
                new_poses = poses.copy()
                for c in range(free):
                    new_poses[c + fixed] = _product(_exp(step_c[c]), poses[c + fixed])
                new_points = points + step_p
                new_cost = _cost(k, new_poses, new_points, camera_index, point_index,
                                 observed, huber)
            if new_cost < cost:
                break
            damping *= 10
            if damping > 1e6:
                return history[: accepted + 1]
        gain = (cost - new_cost) / cost
        poses[:] = new_poses
        points[:] = new_points
        cost = new_cost
        accepted += 1
        history[accepted] = cost
        damping = max(damping / 10, 1e-7)
        if gain < 1e-4:
            break
    return history[: accepted + 1]


@njit(**_KERNEL)
def _product(a, b):
    out = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            for k in range(4):
                out[i, j] += a[i, k] * b[k, j]
    return out


@njit(**_KERNEL)
def _exp(xi):
    """se3.exp."""
    rx, ry, rz = xi[3], xi[4], xi[5]
    theta = np.sqrt(rx * rx + ry * ry + rz * rz)
    skew = np.zeros((4, 4))
    skew[0, 1], skew[0, 2] = -rz, ry
    skew[1, 0], skew[1, 2] = rz, -rx
    skew[2, 0], skew[2, 1] = -ry, rx
    if theta < 1e-8:
        a, b, c = 1.0, 0.5, 1.0 / 6.0
    else:
        a = np.sin(theta) / theta
        b = (1.0 - np.cos(theta)) / theta**2
        c = (theta - np.sin(theta)) / theta**3
    square = _product(skew, skew)
    out = np.eye(4)
    for i in range(3):
        for j in range(3):
            out[i, j] += a * skew[i, j] + b * square[i, j]
            v = (1.0 if i == j else 0.0) + b * skew[i, j] + c * square[i, j]
            out[i, 3] += v * xi[j]
    return out


def solve(
    camera: StereoCamera, problem: ba.Problem, huber: float = 1.0, iterations: int = 8
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """ba.solve, compiled."""
    poses = np.array(problem.poses, np.float64, order="C")
    points = np.array(problem.points, np.float64, order="C")
    camera_index = np.ascontiguousarray(problem.camera_index, np.int64)
    point_index = np.ascontiguousarray(problem.point_index, np.int64)
    observed = np.ascontiguousarray(problem.observed, np.float64)
    history = _solve(_intrinsics(camera), poses, points, camera_index, point_index, observed,
                     int(problem.fixed), float(huber), int(iterations))
    return poses, points, history.tolist()


@njit(**_KERNEL)
def _votes(k, rotation, translation, source, observed, threshold, votes):
    """votes[h, n]: point n agrees with hypothesis h."""
    error = np.empty(3)
    for h in range(len(rotation)):
        r, t = rotation[h], translation[h]
        for n in range(len(source)):
            p = source[n]
            x = r[0, 0] * p[0] + r[0, 1] * p[1] + r[0, 2] * p[2] + t[0]
            y = r[1, 0] * p[0] + r[1, 1] * p[1] + r[1, 2] * p[2] + t[1]
            z = r[2, 0] * p[0] + r[2, 1] * p[1] + r[2, 2] * p[2] + t[2]
            if z > 0:
                _residual(k, x, y, z, observed, n, error)
                votes[h, n] = (np.sqrt(error[0] ** 2 + error[1] ** 2 + error[2] ** 2)
                               < threshold)
            else:
                votes[h, n] = False


@njit(**_KERNEL)
def _pose_equations(k, transform, points, observed, huber, hessian, gradient):
    hessian[:] = 0.0
    gradient[:] = 0.0
    error = np.empty(3)
    jac = np.empty((3, 3))
    full = np.empty((3, 6))
    t = transform
    for n in range(len(points)):
        p = points[n]
        x = t[0, 0] * p[0] + t[0, 1] * p[1] + t[0, 2] * p[2] + t[0, 3]
        y = t[1, 0] * p[0] + t[1, 1] * p[1] + t[1, 2] * p[2] + t[1, 3]
        z = t[2, 0] * p[0] + t[2, 1] * p[1] + t[2, 2] * p[2] + t[2, 3]
        _residual(k, x, y, z, observed, n, error)
        norm = np.sqrt(error[0] ** 2 + error[1] ** 2 + error[2] ** 2)
        weight = min(1.0, huber / max(norm, 1e-12))
        _projection_jacobian(k, x, y, z, jac)
        _twist_jacobian(jac, x, y, z, full)
        for i in range(6):
            for r in range(3):
                w = weight * full[r, i]
                gradient[i] += w * error[r]
                for j in range(6):
                    hessian[i, j] += w * full[r, j]


def refine(
    camera: StereoCamera,
    transform: np.ndarray,
    points: np.ndarray,
    observed: np.ndarray,
    huber: float = 1.0,
    iterations: int = 10,
) -> np.ndarray:
    """pose.refine with compiled normal equations."""
    k = _intrinsics(camera)
    points = np.ascontiguousarray(points, np.float64)
    observed = np.ascontiguousarray(observed, np.float64)
    hessian, gradient = np.empty((6, 6)), np.empty(6)
    for _ in range(iterations):
        _pose_equations(k, np.ascontiguousarray(transform), points, observed, float(huber),
                        hessian, gradient)
        step = -np.linalg.solve(hessian + 1e-9 * np.eye(6), gradient)
        transform = se3.exp(step) @ transform
        if np.linalg.norm(step) < 1e-8:
            break
    return transform


def votes(camera: StereoCamera, rotation, translation, source, observed, threshold) -> np.ndarray:
    """pose.votes, compiled."""
    out = np.empty((len(rotation), len(source)), np.bool_)
    _votes(_intrinsics(camera), np.ascontiguousarray(rotation),
           np.ascontiguousarray(translation), np.ascontiguousarray(source),
           np.ascontiguousarray(observed, np.float64), float(threshold), out)
    return out


def estimate(camera, first, second, rng, hypotheses=200, threshold=1.5,
             refine_reprojection=True):
    """pose.estimate with the compiled vote count and refinement."""
    return pose.estimate(camera, first, second, rng, hypotheses, threshold, refine_reprojection,
                         count_votes=votes, refine_pose=refine)


def warm_up(camera: StereoCamera) -> None:
    """Compile the kernels, or load them from the cache, before the first frame."""
    rng = np.random.default_rng(0)
    points = rng.uniform([-3.0, -2.0, 6.0], [3.0, 2.0, 20.0], size=(12, 3))
    observed = camera.project(points)
    estimate(camera, observed, observed, rng, hypotheses=4)
    problem = ba.Problem(np.array([np.eye(4), np.eye(4)]), points,
                         np.repeat(np.arange(2), 12), np.tile(np.arange(12), 2),
                         np.vstack([observed, observed + 0.1]))
    solve(camera, problem, iterations=1)
