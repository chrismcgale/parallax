"""A small town that we generate: a road loop with buildings, trees, poles and cars.

Town axes: x right, y down, z forward at the start of the road. The ground is the plane
y = CAMERA_HEIGHT. All sizes are in metres. One seed gives one town.
"""

from dataclasses import dataclass

import numpy as np

from . import se3

CAMERA_HEIGHT = 1.65
LANE = 1.8  # lateral distance of a lane centre from the road centre line
ROAD_HALF = 4.5
WALK_HALF = 7.0

# Primitive kinds and materials. The renderer uses the same numbers.
BOX, ELLIPSOID = 0, 1
BRICK, FACADE, PLASTER, PAINT, BARK, FOLIAGE, METAL = range(7)

# Columns of the primitive array.
KIND, CX, CZ, HX, HZ, TOP, BOTTOM, COS, SIN, MATERIAL, RED, GREEN, BLUE, SEED = range(14)


@dataclass(frozen=True)
class Road:
    """Closed centre line, a rounded rectangle, sampled at a constant step of arc length."""

    xz: np.ndarray  # (N, 2)
    yaw: np.ndarray  # (N,), heading; forward = (sin yaw, cos yaw)
    step: float

    @property
    def length(self) -> float:
        return len(self.xz) * self.step

    def at(self, s: float, offset: float = 0.0) -> tuple[np.ndarray, float]:
        """Position (x, z) and heading at arc length s, `offset` metres right of the centre."""
        index = s / self.step
        i = int(np.floor(index)) % len(self.xz)
        j = (i + 1) % len(self.xz)
        frac = index - np.floor(index)
        turn = np.angle(np.exp(1j * (self.yaw[j] - self.yaw[i])))
        yaw = self.yaw[i] + frac * turn
        point = (1 - frac) * self.xz[i] + frac * self.xz[j]
        return point + offset * np.array([np.cos(yaw), -np.sin(yaw)]), yaw


def rounded_rectangle(
    width: float = 130.0, depth: float = 100.0, radius: float = 16.0, step: float = 0.25
) -> Road:
    """Loop that starts at the middle of the west side, goes north and turns right."""
    straight_x, straight_z = width - 2 * radius, depth - 2 * radius
    arc = radius * np.pi / 2
    corner = (arc, np.pi / 2)
    pieces = [  # (length, turn angle)
        (straight_z / 2, 0.0), corner, (straight_x, 0.0), corner, (straight_z, 0.0), corner,
        (straight_x, 0.0), corner, (straight_z / 2, 0.0),
    ]
    total = sum(length for length, _ in pieces)
    count = int(round(total / step))
    step = total / count
    ends = np.cumsum([length for length, _ in pieces])
    piece = np.searchsorted(ends, (np.arange(count) + 0.5) * step)
    rate = np.array([turn / length for length, turn in pieces])[piece]
    yaw = np.cumsum(rate * step) - rate * step
    heading = yaw + 0.5 * rate * step
    deltas = step * np.column_stack([np.sin(heading), np.cos(heading)])
    xz = np.cumsum(deltas, axis=0) - deltas
    return Road(xz, yaw, step)


@dataclass(frozen=True)
class Mover:
    """A car that follows the road at a constant speed."""

    start: float  # arc length at frame 0
    speed: float  # metres per frame; negative goes against the camera
    offset: float
    colour: tuple[float, float, float]
    seed: int


@dataclass
class Town:
    road: Road
    static: np.ndarray  # (M, 14) primitives
    movers: list[Mover]

    def primitives(self, frame: float) -> np.ndarray:
        """All primitives at a frame number."""
        cars = []
        for mover in self.movers:
            (x, z), yaw = self.road.at(mover.start + mover.speed * frame, mover.offset)
            cars += _car(x, z, yaw, mover.colour, mover.seed)
        return np.vstack([self.static, np.array(cars)]) if cars else self.static


def _box(x, z, hx, hz, top, bottom, yaw, material, colour, seed):
    """Box with half sizes hx (across) and hz (along) and heights above the ground."""
    return [BOX, x, z, hx, hz, CAMERA_HEIGHT - top, CAMERA_HEIGHT - bottom,
            np.cos(yaw), np.sin(yaw), material, *colour, seed]


def _car(x, z, yaw, colour, seed):
    dark = (0.10, 0.11, 0.12)
    glass = (0.30, 0.38, 0.48)
    items = [
        _box(x, z, 0.9, 2.1, 0.92, 0.32, yaw, PAINT, colour, seed),
        _box(x, z, 0.80, 1.10, 1.36, 0.92, yaw, METAL, glass, seed + 1),
        _box(x, z, 0.82, 0.95, 1.50, 1.36, yaw, PAINT, colour, seed + 2),
        _box(x, z, 0.84, 1.75, 0.32, 0.18, yaw, METAL, dark, seed + 3),
    ]
    cos, sin = np.cos(yaw), np.sin(yaw)
    for side, end in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        lx, lz = 0.86 * side, 1.35 * end
        items.append([ELLIPSOID, x + cos * lx + sin * lz, z - sin * lx + cos * lz, 0.16, 0.36,
                      CAMERA_HEIGHT - 0.70, CAMERA_HEIGHT, cos, sin, METAL, *dark, seed + 4])
    return items


BRICKS = [(0.62, 0.30, 0.22), (0.70, 0.48, 0.30), (0.50, 0.26, 0.24), (0.68, 0.58, 0.42)]
PLASTERS = [(0.86, 0.80, 0.66), (0.66, 0.74, 0.80), (0.80, 0.68, 0.60), (0.72, 0.78, 0.66)]
PAINTS = [(0.75, 0.10, 0.08), (0.10, 0.28, 0.60), (0.85, 0.83, 0.80), (0.90, 0.62, 0.05),
          (0.12, 0.42, 0.28), (0.30, 0.32, 0.35)]


def build_town(seed: int = 3, parked: int = 34, moving: bool = True) -> Town:
    rng = np.random.default_rng(seed)
    road = rounded_rectangle()
    items: list[list[float]] = []

    def new_seed() -> int:
        return int(rng.integers(1, 1_000_000))

    def pick(table):
        return table[int(rng.integers(len(table)))]

    def clear_of_road(x, z, radius):
        return np.min(np.hypot(*(road.xz - (x, z)).T)) > radius

    # Buildings on both sides of the road.
    for side in (-1, 1):
        s = 0.0
        while s < road.length:
            frontage = float(rng.uniform(7, 16))
            deep = float(rng.uniform(5, 9))
            setback = WALK_HALF + float(rng.uniform(0.3, 3.0))
            (x, z), yaw = road.at(s + frontage / 2, side * (setback + deep / 2))
            radius = np.hypot(deep, frontage) / 2
            if clear_of_road(x, z, WALK_HALF + deep / 2) and rng.random() > 0.08:
                overlaps = any(
                    np.hypot(x - i[CX], z - i[CZ]) < 0.75 * (radius + np.hypot(i[HX], i[HZ]))
                    for i in items
                )
                if not overlaps:
                    material = int(rng.choice([BRICK, FACADE, PLASTER], p=[0.45, 0.3, 0.25]))
                    colour = pick(BRICKS if material == BRICK else PLASTERS)
                    height = float(rng.uniform(3.5, 9.5))
                    items.append(_box(x, z, deep / 2, frontage / 2 * 0.92, height, 0, yaw,
                                      material, colour, new_seed()))
            s += frontage

    # Trees and lamp posts on the sidewalks.
    for side in (-1, 1):
        for s in np.arange(4.0, road.length, 9.5):
            (x, z), _ = road.at(s + float(rng.uniform(-2, 2)), side * (ROAD_HALF + 1.4))
            if rng.random() < 0.55:
                trunk = float(rng.uniform(2.0, 2.8))
                crown = float(rng.uniform(1.1, 1.8))
                items.append(_box(x, z, 0.16, 0.16, trunk, 0, 0, BARK, (0.34, 0.24, 0.16),
                                  new_seed()))
                green = (0.22, float(rng.uniform(0.38, 0.55)), 0.16)
                items.append([ELLIPSOID, x, z, crown, crown,
                              CAMERA_HEIGHT - trunk - 1.7 * crown, CAMERA_HEIGHT - trunk + 0.2,
                              1.0, 0.0, FOLIAGE, *green, new_seed()])
            else:
                items.append(_box(x, z, 0.09, 0.09, 4.6, 0, 0, METAL, (0.25, 0.27, 0.30),
                                  new_seed()))
                items.append(_box(x, z, 0.28, 0.28, 4.9, 4.55, 0, METAL, (0.75, 0.72, 0.55),
                                  new_seed()))

    # Parked cars at the kerb.
    for s in rng.choice(np.arange(8.0, road.length, 6.0), parked, replace=False):
        side = 1 if rng.random() < 0.6 else -1
        (x, z), yaw = road.at(float(s), side * (ROAD_HALF - 0.4))
        items += _car(x, z, yaw, pick(PAINTS), new_seed())

    movers = []
    if moving:
        movers = [
            Mover(60.0 + 95.0 * k, -0.75, -LANE, PAINTS[k % 6], 900 + 10 * k) for k in range(5)
        ] + [Mover(24.0, 0.93, LANE, PAINTS[3], 990)]
    return Town(road, np.array(items, dtype=float), movers)


def drive(town: Town, frames: int = 640, seed: int = 4) -> np.ndarray:
    """(frames, 4, 4) camera poses T_wc: one lap in the right lane and 70 m more.

    The speed changes with the curve of the road. A small roll, pitch and sway make the
    motion three-dimensional. Poses are in the town frame, which the renderer uses.
    """
    rng = np.random.default_rng(seed)
    road = town.road
    phase = rng.uniform(0, 2 * np.pi, 4)
    lap = road.length + 70.0
    curve = np.abs(np.angle(np.exp(1j * (np.roll(road.yaw, -1) - road.yaw)))) / road.step
    mean = lap / (frames - 1)
    s = np.zeros(frames)
    for _ in range(12):  # adjust the mean speed until the drive covers exactly `lap`
        for k in range(1, frames):
            i = int(s[k - 1] / road.step) % len(curve)
            factor = 1.0 - 4.0 * curve[i] + 0.08 * np.sin(k / 23.0 + phase[0])
            s[k] = s[k - 1] + mean * factor
        mean *= lap / s[-1]
    poses = np.empty((frames, 4, 4))
    for k in range(frames):
        sway = 0.22 * np.sin(s[k] / 11.0 + phase[1])
        (x, z), yaw = road.at(s[k], LANE + sway)
        yaw += 0.008 * np.sin(s[k] / 4.3 + phase[2])
        pitch = 0.006 * np.sin(k / 3.1 + phase[3]) + 0.003 * np.sin(k / 1.3)
        roll = 0.005 * np.sin(k / 4.7 + phase[0])
        rotation = (
            se3.exp(np.array([0, 0, 0, 0, yaw, 0]))
            @ se3.exp(np.array([0, 0, 0, pitch, 0, 0]))
            @ se3.exp(np.array([0, 0, 0, 0, 0, roll]))
        )[:3, :3]
        bounce = 0.012 * np.sin(k / 2.2 + phase[1])
        poses[k] = se3.make(rotation, np.array([x, bounce, z]))
    return poses
