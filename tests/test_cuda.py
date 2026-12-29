"""The CPU front end is the reference for the CUDA front end.

The tolerances follow from the stop rules and from single precision. Positions agree within
0.01 pixel, the step at which the tracker stops. A point at a threshold can fall on either
side, so the masks must agree for 99 % of the points.
"""

import numpy as np
import pytest

from stereotrail import frontend
from stereotrail.camera import StereoCamera
from stereotrail.image import pyramid, to_gray
from stereotrail.odometry import Config, Odometry

CPU = frontend.CPU


@pytest.fixture(scope="module")
def gpu():
    try:
        return frontend.make("cuda")
    except (OSError, RuntimeError) as error:
        pytest.skip(str(error))


def images(pairs, kind):
    """(left 0, right 0, left 1) as uint8 or float32, at the rendered size or an odd size."""
    frames = pairs[2]
    left0, left1 = (np.round(to_gray(frames[k][0])) for k in (0, 1))
    right0 = np.asarray(frames[0][1], np.float32)
    out = [left0, right0, left1]
    if kind == "odd":
        out = [i[:237, :633] for i in out]
    return [i.astype(np.float32 if kind == "float32" else np.uint8) for i in out]


KINDS = ("uint8", "float32", "odd")


def border_points(shape, count=200):
    """Seeded points over the full image and a margin outside it."""
    rng = np.random.default_rng(1)
    height, width = shape
    return rng.uniform((-5, -5), (width + 5, height + 5), (count, 2))


@pytest.mark.parametrize("kind", KINDS)
def test_pyramid_levels(gpu, pairs, kind):
    left = images(pairs, kind)[0]
    ours = gpu.pyramid(left, 4)
    for level, reference in enumerate(pyramid(left, 4)):
        np.testing.assert_allclose(ours.level(level), reference, rtol=0, atol=1e-3)


@pytest.mark.parametrize("kind", KINDS)
def test_corner_score_and_corners(gpu, pairs, kind):
    left = images(pairs, kind)[0]
    ours = gpu.pyramid(left, 1)
    reference = CPU.pyramid(left, 1)
    from stereotrail.features import corner_score

    np.testing.assert_allclose(gpu.corner_score(ours, 2), corner_score(reference[0], 2),
                               rtol=0, atol=0.01)
    expected = CPU.detect(reference, cell=48, per_cell=3)
    found = gpu.detect(ours, cell=48, per_cell=3)
    assert len(expected) > 100
    assert found.shape == expected.shape
    np.testing.assert_allclose(found, expected, rtol=0, atol=0.01)


@pytest.mark.parametrize("kind", KINDS)
def test_tracker(gpu, pairs, kind):
    left0, _, left1 = images(pairs, kind)
    first = CPU.pyramid(left0, 4)
    points = np.vstack([CPU.detect(first), border_points(left0.shape)])
    expected, expected_good = CPU.track(first, CPU.pyramid(left1, 4), points)
    moved, good = gpu.track(gpu.pyramid(left0, 4), gpu.pyramid(left1, 4), points)
    assert expected_good.sum() > 100
    assert np.mean(good == expected_good) > 0.99
    both = good & expected_good
    assert np.quantile(np.abs(moved - expected)[both].max(1), 0.99) < 0.01


@pytest.mark.parametrize("kind", KINDS)
def test_stereo_match(gpu, pairs, kind):
    left, right, _ = images(pairs, kind)
    levels = CPU.pyramid(left, 1)
    points = np.vstack([CPU.detect(levels), border_points(left.shape)])
    expected = CPU.match(levels, CPU.pyramid(right, 1), points)
    found = gpu.match(gpu.pyramid(left, 1), gpu.pyramid(right, 1), points)
    assert np.isfinite(expected).sum() > 100
    assert np.mean(np.isfinite(found) == np.isfinite(expected)) > 0.99
    both = np.isfinite(found) & np.isfinite(expected)
    assert np.quantile(np.abs(found - expected)[both], 0.99) < 0.01


def test_other_patch_sizes_and_disparity_range(gpu, pairs):
    left0, right, left1 = images(pairs, "uint8")
    points = CPU.detect(CPU.pyramid(left0, 1))
    options = {"radius": 9, "max_disparity": 200}  # more disparities than threads in a block
    expected = CPU.match(CPU.pyramid(left0, 1), CPU.pyramid(right, 1), points, **options)
    found = gpu.match(gpu.pyramid(left0, 1), gpu.pyramid(right, 1), points, **options)
    assert np.mean(np.isfinite(found) == np.isfinite(expected)) > 0.99
    both = np.isfinite(found) & np.isfinite(expected)
    assert np.quantile(np.abs(found - expected)[both], 0.99) < 0.01

    expected, expected_good = CPU.track(CPU.pyramid(left0, 3), CPU.pyramid(left1, 3), points,
                                        radius=10)
    moved, good = gpu.track(gpu.pyramid(left0, 3), gpu.pyramid(left1, 3), points, radius=10)
    assert np.mean(good == expected_good) > 0.99
    both = good & expected_good
    assert np.quantile(np.abs(moved - expected)[both].max(1), 0.99) < 0.01


def test_empty_input(gpu):
    levels = gpu.pyramid(np.zeros((120, 160), np.uint8), 3)
    assert len(gpu.detect(levels)) == 0
    moved, good = gpu.track(levels, levels, np.empty((0, 2)))
    assert len(moved) == len(good) == 0
    assert len(gpu.match(levels, levels, np.empty((0, 2)))) == 0


def test_odometry_poses(gpu, pairs):
    camera: StereoCamera = pairs[0]
    frames = [(np.round(to_gray(left)).astype(np.uint8), right) for left, right, _ in pairs[2]]
    poses = {}
    for device in ("cpu", "cuda"):
        odometry = Odometry(camera, Config(device=device))
        for left, right in frames + frames[::-1]:  # forward and back
            assert not odometry.process(left, right).lost
        poses[device] = np.array(odometry.trajectory)
    np.testing.assert_allclose(poses["cuda"], poses["cpu"], rtol=0, atol=0.005)
