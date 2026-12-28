"""Oracles: paths whose drift is known from their construction."""

import numpy as np

from stereotrail import metrics, se3


def straight(count=1001, step=1.0, scale=1.0):
    poses = np.tile(np.eye(4), (count, 1, 1))
    poses[:, 2, 3] = np.arange(count) * step * scale
    return poses


def test_a_scale_error_gives_the_same_translation_drift():
    result = metrics.drift(straight(), straight(scale=1.01))
    # The devkit takes the first frame beyond L, so each segment is L + 1 metres long.
    expected = np.mean([0.01 * (k + 1) / k for k, v in result.lengths.items() for _ in [v]])
    np.testing.assert_allclose(result.lengths[100][0], 0.0101, rtol=1e-9)
    assert abs(result.translation - expected) < 2e-4
    assert result.rotation < 1e-7


def test_a_constant_yaw_drift_gives_that_rotation_rate():
    rate = 1e-4  # rad per metre
    truth = straight()
    estimate = truth.copy()
    for k, p in enumerate(estimate):
        p[:3, :3] = se3.exp(np.array([0, 0, 0, 0, rate * k, 0]))[:3, :3]
    result = metrics.drift(truth, estimate)
    np.testing.assert_allclose(result.lengths[200][1], rate * 201 / 200, rtol=1e-6)


def test_a_rigid_move_of_the_estimate_has_no_drift():
    truth = straight()
    move = se3.exp(np.array([3.0, 1.0, -2.0, 0.1, 0.5, -0.2]))
    assert metrics.drift(truth, move @ truth).translation < 1e-9
