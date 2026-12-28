"""The renderer is the ground truth of the project, so test its geometry against projection."""

import numpy as np

from stereotrail import render, se3, world
from stereotrail.camera import StereoCamera

CAMERA = StereoCamera(320, 120, 170.0, 170.0, 159.5, 59.5, 0.5)


def empty_town(prims):
    road = world.rounded_rectangle()
    return world.Town(road, np.array(prims, dtype=float), [])


def test_depth_of_the_ground_agrees_with_the_pinhole_model():
    far_box = world._box(500, 500, 1, 1, 1, 0, 0, world.METAL, (1, 1, 1), 1)
    renderer = render.Renderer(empty_town([far_box]), CAMERA, supersample=1)
    _, depth = renderer.view(np.eye(4))
    rows = np.arange(70, 120)
    expected = world.CAMERA_HEIGHT * CAMERA.fy / (rows - CAMERA.cy)
    np.testing.assert_allclose(depth[rows, 100], expected, rtol=1e-12)


def test_depth_of_a_turned_box_agrees_with_its_corners():
    # A wall whose near face is turned by 30 degrees, seen by a camera that is also turned.
    wall = world._box(1.0, 12.0, 4.0, 0.5, 4.0, 0, 0.5, world.BRICK, (0.6, 0.3, 0.2), 2)
    renderer = render.Renderer(empty_town([wall]), CAMERA, supersample=1)
    pose = se3.exp(np.array([0, 0, 0, 0.02, -0.1, 0.01]))
    _, depth = renderer.view(pose)
    cos, sin = np.cos(0.5), np.sin(0.5)
    rng = np.random.default_rng(1)
    for _ in range(40):
        lx, height = rng.uniform(-3.8, 3.8), rng.uniform(0.2, 3.8)
        point = np.array(
            [1.0 + cos * lx - sin * 0.5, world.CAMERA_HEIGHT - height, 12 - sin * lx - cos * 0.5]
        )
        local = se3.apply(se3.inverse(pose), point[None])
        u, v, _ = CAMERA.project(local)[0]
        if not (1 <= u < CAMERA.width - 1 and 1 <= v < CAMERA.height - 1):
            continue
        # The depth of a plane varies by less than 1 % within half a pixel here.
        np.testing.assert_allclose(depth[round(v), round(u)], local[0, 2], rtol=0.01)


def test_left_and_right_views_agree_through_the_depth():
    town = world.build_town()
    renderer = render.Renderer(town, CAMERA, supersample=3)
    pose = world.drive(town, frames=60)[5]
    left, right, depth = renderer.stereo(pose, 5, noise=0.0)
    v, u = np.mgrid[0 : CAMERA.height, 0 : CAMERA.width]
    u_right = u - CAMERA.fx * CAMERA.baseline / depth
    inside = (u_right >= 0) & (u_right < CAMERA.width - 1)
    base = np.floor(u_right[inside]).astype(int)
    frac = (u_right[inside] - base)[:, None]
    rows = v[inside]
    warped = (1 - frac) * right[rows, base] + frac * right[rows, base + 1]
    error = np.abs(warped - left[inside])
    # Occlusion boundaries and interpolation give some large errors: use the median.
    assert np.median(error) < 4.0
