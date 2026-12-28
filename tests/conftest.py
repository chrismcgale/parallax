import pytest

from stereotrail import render, world
from stereotrail.camera import StereoCamera


@pytest.fixture(scope="session")
def pairs():
    """Two stereo pairs one frame apart, with the true depth and poses."""
    camera = StereoCamera(640, 240, 350.0, 350.0, 319.5, 119.5, 0.5)
    town = world.build_town(moving=False)
    renderer = render.Renderer(town, camera)
    poses = world.drive(town, frames=640)
    frames = [renderer.stereo(poses[k], k) for k in (40, 41)]
    return camera, poses[[40, 41]], frames
