"""Oracles: scipy.optimize.least_squares for the graph, numpy for bits, true motion for loops."""

import numpy as np
from scipy.optimize import least_squares

from stereotrail import graph, loop, se3


def test_adjoint_moves_a_twist_across_a_transform():
    rng = np.random.default_rng(1)
    transform = se3.exp(rng.normal(size=6))
    xi = rng.normal(size=6) * 0.2
    np.testing.assert_allclose(
        transform @ se3.exp(xi), se3.exp(graph.adjoint(transform) @ xi) @ transform, atol=1e-12
    )


def test_graph_agrees_with_scipy_and_closes_the_gap():
    rng = np.random.default_rng(2)
    step = se3.exp(np.array([0, 0, 1.0, 0, 2 * np.pi / 12, 0]))
    truth = [np.eye(4)]
    for _ in range(12):
        truth.append(truth[-1] @ step)
    truth = np.array(truth)
    information = np.diag(np.array([0.02] * 3 + [0.005] * 3) ** -2)
    noisy = lambda m: m @ se3.exp(rng.normal(0, [0.02] * 3 + [0.005] * 3))  # noqa: E731
    edges = [graph.Edge(k, k + 1, noisy(step), information) for k in range(12)]
    start = [np.eye(4)]
    for edge in edges:
        start.append(start[-1] @ edge.motion)
    start = np.array(start)
    edges.append(graph.Edge(0, 12, noisy(np.eye(4)), information * 100))
    found = graph.optimize(start, edges)

    def residual(x):
        poses = start.copy()
        for k in range(1, 13):
            poses[k] = start[k] @ se3.exp(x[6 * (k - 1) : 6 * k])
        weights = [np.sqrt(np.diag(e.information)) for e in edges]
        return np.concatenate(
            [w * graph.residual(poses, e) for w, e in zip(weights, edges, strict=True)]
        )

    reference = least_squares(residual, np.zeros(72), xtol=1e-12, ftol=1e-12)
    cost = sum(
        0.5 * r @ e.information @ r for e in edges for r in [graph.residual(found, e)]
    )
    # The Jacobians are approximate, the minimum is the same.
    np.testing.assert_allclose(cost, reference.cost, rtol=1e-3)
    assert np.linalg.norm(found[12][:3, 3] - truth[12][:3, 3]) < 0.5 * np.linalg.norm(
        start[12][:3, 3] - truth[12][:3, 3]
    )


def test_hamming_agrees_with_numpy():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 2**63, (20, 4)).astype(np.uint64)
    b = rng.integers(0, 2**63, (30, 4)).astype(np.uint64)
    expected = np.bitwise_count(a[:, None] ^ b[None]).sum(2)
    np.testing.assert_array_equal(loop.hamming(a, b), expected)


def test_a_revisit_gives_the_true_motion():
    from stereotrail import render, world
    from stereotrail.camera import StereoCamera

    camera = StereoCamera(640, 240, 350.0, 350.0, 319.5, 119.5, 0.5)
    town = world.build_town(moving=False)
    renderer = render.Renderer(town, camera)
    poses = world.drive(town, frames=640)
    # A second visit: 0.6 m to the side, 1 m further and turned by 2 degrees.
    second = poses[40] @ se3.exp(np.array([0.6, 0, 1.0, 0, np.radians(2), 0]))
    frames = []
    for index, view in ((0, poses[40]), (300, second)):
        left, right, _ = renderer.stereo(view, index)
        frames.append(loop.keyframe(index, left, right))
    estimate = np.tile(np.eye(4), (301, 1, 1))
    found = loop.find_loops(camera, frames, estimate, min_inliers=20)
    assert len(found) == 1
    error = se3.inverse(se3.inverse(poses[40]) @ second) @ found[0].motion
    assert np.linalg.norm(error[:3, 3]) < 0.05
    assert np.degrees(se3.rotation_angle(error[:3, :3])) < 0.2
