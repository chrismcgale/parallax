import numpy as np

from stereotrail import se3
from stereotrail.odometry import Odometry


def test_one_step_agrees_with_the_true_motion(pairs):
    camera, poses, frames = pairs
    odometry = Odometry(camera)
    for left, right, _ in frames:
        result = odometry.process(left, right)
    truth = se3.inverse(poses[0]) @ poses[1]
    error = se3.inverse(truth) @ result.pose
    assert np.linalg.norm(error[:3, 3]) < 0.03  # of a step of about 1 m
    assert np.degrees(se3.rotation_angle(error[:3, :3])) < 0.2
