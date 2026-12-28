"""The rendered drive on disk, so that each experiment sees the same images."""

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import render, se3, world
from .camera import StereoCamera

CAMERA = StereoCamera(960, 360, 520.0, 520.0, 479.5, 179.5, 0.5)
FRAMES = 640
RATE_HZ = 10.0


def default_path() -> Path:
    return Path.home() / ".cache" / "stereotrail" / "town"


def render_sequence(path: Path, frames: int = FRAMES, camera: StereoCamera = CAMERA,
                    town_seed: int = 3, drive_seed: int = 4, progress: bool = False) -> None:
    """Write left colour and right gray PNG files, and the true poses."""
    town = world.build_town(town_seed)
    renderer = render.Renderer(town, camera)
    poses = world.drive(town, frames, drive_seed)
    (path / "left").mkdir(parents=True, exist_ok=True)
    (path / "right").mkdir(exist_ok=True)
    for k in range(frames):
        left, right, _ = renderer.stereo(poses[k], k)
        Image.fromarray(left).save(path / "left" / f"{k:05d}.png", compress_level=3)
        gray = Image.fromarray(right).convert("L")
        gray.save(path / "right" / f"{k:05d}.png", compress_level=3)
        if progress and k % 50 == 0:
            print(f"rendered {k + 1} of {frames}", flush=True)
    np.save(path / "poses.npy", se3.inverse(poses[0]) @ poses)
    meta = {"camera": camera.__dict__, "frames": frames, "town_seed": town_seed,
            "drive_seed": drive_seed, "rate_hz": RATE_HZ}
    (path / "meta.json").write_text(json.dumps(meta, indent=1))


class Sequence:
    """A rendered drive. poses[i] is T_wc with the world at the first camera."""

    def __init__(self, path: Path | None = None):
        self.path = path or default_path()
        meta = self.path / "meta.json"
        if not meta.exists():
            raise FileNotFoundError(f"no sequence in {self.path}: run `stereotrail render`")
        self.meta = json.loads(meta.read_text())
        self.camera = StereoCamera(**self.meta["camera"])
        self.poses = np.load(self.path / "poses.npy", allow_pickle=False)

    def __len__(self) -> int:
        return len(self.poses)

    def colour(self, index: int) -> np.ndarray:
        return np.asarray(Image.open(self.path / "left" / f"{index:05d}.png"))

    def images(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        left = Image.open(self.path / "left" / f"{index:05d}.png").convert("L")
        right = Image.open(self.path / "right" / f"{index:05d}.png")
        return np.asarray(left), np.asarray(right)
