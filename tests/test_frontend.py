"""Oracles: the true depth and motion of the renderer, and OpenCV."""

import cv2
import numpy as np

from stereotrail import features, klt, se3, stereo
from stereotrail.image import pyramid, to_gray


def true_values(camera, poses, depth, points):
    """True disparity of pixels in frame 0 and their true positions in frame 1."""
    col, row = np.round(points).astype(int).T
    # Keep points on smooth surfaces: at a depth edge the true value is not defined.
    window = np.array(
        [depth[r - 4 : r + 5, c - 4 : c + 5] for r, c in zip(row, col, strict=True)]
    )
    smooth = window.max((1, 2)) - window.min((1, 2)) < 0.05 * depth[row, col]
    z = depth[row, col]
    local = np.column_stack(
        [(col - camera.cx) * z / camera.fx, (row - camera.cy) * z / camera.fy, z]
    )
    moved = se3.apply(se3.inverse(poses[1]) @ poses[0], local)
    return camera.fx * camera.baseline / z, camera.project(moved)[:, :2], smooth


def test_corners_are_at_the_junctions_of_a_checkerboard():
    board = ((np.indices((200, 200)) // 40).sum(0) % 2 * 200.0 + 20).astype(np.float32)
    found = features.detect(board, per_cell=1, threshold=100.0)
    junctions = np.array([(40 * i - 0.5, 40 * j - 0.5) for i in range(1, 5) for j in range(1, 5)])
    distance = np.linalg.norm(found[:, None] - junctions[None], axis=2)
    assert distance.min(1).max() < 3.0  # each corner is at a junction
    assert (distance.min(0) < 3.0).all()  # each junction has a corner


def test_corner_score_agrees_with_opencv(pairs):
    gray = to_gray(pairs[2][0][0])
    ours = features.corner_score(gray, 2)
    reference = cv2.cornerMinEigenVal(gray, 5, ksize=1)
    inner = (slice(8, -8), slice(8, -8))
    # OpenCV scales the same matrix by a constant factor.
    correlation = np.corrcoef(ours[inner].ravel(), reference[inner].ravel())[0, 1]
    assert correlation > 0.999


def test_stereo_agrees_with_the_true_disparity(pairs):
    camera, poses, frames = pairs
    left, right, depth = frames[0]
    points = np.round(features.detect(left))
    disparity = stereo.match(to_gray(left), to_gray(right), points)
    truth, _, smooth = true_values(camera, poses, depth, points)
    use = smooth & np.isfinite(disparity)
    error = np.abs(disparity - truth)[use]
    assert use.sum() > 0.6 * smooth.sum()
    assert np.median(error) < 0.15
    assert np.mean(error < 1.0) > 0.97


def test_tracker_agrees_with_the_true_motion_and_opencv(pairs):
    camera, poses, frames = pairs
    first, second = frames[0][0], frames[1][0]
    points = np.round(features.detect(first))
    moved, good = klt.track(pyramid(first, 4), pyramid(second, 4), points)
    _, truth, smooth = true_values(camera, poses, frames[0][2], points)
    use = smooth & good
    error = np.linalg.norm(moved - truth, axis=1)[use]
    assert use.sum() > 0.7 * smooth.sum()
    assert np.median(error) < 0.15
    reference, status, _ = cv2.calcOpticalFlowPyrLK(
        to_gray(first).astype(np.uint8), to_gray(second).astype(np.uint8),
        points.astype(np.float32), None, winSize=(15, 15), maxLevel=3,
    )
    both = use & (status.ravel() == 1)
    assert np.median(np.linalg.norm(moved - reference, axis=1)[both]) < 0.15
