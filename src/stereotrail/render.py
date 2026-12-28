"""Ray caster for the town, with procedural textures that are filtered by the pixel footprint.

Each primitive is tested only in the screen rectangle of its bounding box. A texture octave
fades out before its wavelength reaches the size of two pixels, so far surfaces do not alias.
"""

import numpy as np
from numba import njit, prange

from . import world as w
from .camera import StereoCamera

_TOWARD_SUN = np.array([-0.45, -0.80, 0.40])  # y is down
SUN = _TOWARD_SUN / np.linalg.norm(_TOWARD_SUN)
SKY_TOP = np.array([0.42, 0.62, 0.90])
SKY_LOW = np.array([0.88, 0.92, 0.96])
GROUND_STEP = 0.2


@njit(cache=True)
def _hash(i, j, k):
    h = (i * 374761393 + j * 668265263 + k * 2147483647) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    return (h ^ (h >> 16)) / 4294967295.0


@njit(cache=True)
def _noise(x, y, z, seed):
    """Value noise in [0, 1] on a unit lattice."""
    i, j, k = int(np.floor(x)), int(np.floor(y)), int(np.floor(z))
    fx, fy, fz = x - i, y - j, z - k
    fx, fy, fz = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy), fz * fz * (3 - 2 * fz)
    k += seed * 57
    total = 0.0
    for di in range(2):
        for dj in range(2):
            for dk in range(2):
                weight = (fx if di else 1 - fx) * (fy if dj else 1 - fy) * (fz if dk else 1 - fz)
                total += weight * _hash(i + di, j + dj, k + dk)
    return total


@njit(cache=True)
def _band(wavelength, footprint):
    return min(1.0, max(0.0, wavelength / (2.0 * footprint) - 0.6))


@njit(cache=True)
def _grain(x, y, z, seed, footprint, coarsest, octaves):
    """Sum of noise octaves with mean 0, each one removed when it is too fine to see."""
    total = 0.0
    wavelength = coarsest
    for octave in range(octaves):
        fade = _band(wavelength, footprint)
        if fade > 0:
            s = 1.0 / wavelength
            total += fade * (_noise(x * s, y * s, z * s, seed + octave) - 0.5) * 0.85**octave
        wavelength *= 0.5
    return total


@njit(cache=True)
def _line(distance, half_width, footprint):
    """Coverage of a pixel by a painted line at `distance` from its centre."""
    return min(1.0, max(0.0, (half_width - distance) / footprint + 0.5))


@njit(cache=True)
def _surface(material, u, v, px, py, pz, seed, foot, colour):
    """Change `colour` in place to the texture of a wall, car or tree at surface point (u, v)."""
    shade = 1.0
    if material == w.BRICK:
        row = int(np.floor(v / 0.22))
        shifted = u / 0.5 + 0.5 * (row & 1)
        column = int(np.floor(shifted))
        mortar = max(
            _line(min(v / 0.22 - row, row + 1 - v / 0.22) * 0.22, 0.018, foot),
            _line(min(shifted - column, column + 1 - shifted) * 0.5, 0.018, foot),
        )
        tone = 1.0 + (_hash(row, column, seed) - 0.5) * 0.7 * _band(0.4, foot)
        shade = tone + 0.5 * _grain(u, v, 0.0, seed, foot, 0.12, 3)
        for c in range(3):
            colour[c] = colour[c] * (1 - mortar) * shade + 0.82 * mortar
        shade = 1.0 + 0.45 * _grain(u, v, 0.0, seed + 11, foot, 2.5, 4)
    elif material == w.FACADE or material == w.PLASTER:
        shade = 1.0 + 0.36 * _grain(u, v, 0.0, seed, foot, 1.6, 6)
    elif material == w.PAINT:
        shade = 1.0 + 0.16 * _grain(u, v, 0.0, seed, foot, 0.5, 4)
        shade *= 1.0 - 0.6 * _line(abs(u - 0.75 * np.round(u / 0.75)), 0.012, foot)
    elif material == w.BARK:
        shade = 1.0 + 1.2 * _grain(8 * u, v, 0.0, seed, foot, 0.5, 4)
    elif material == w.FOLIAGE:
        shade = 1.0 + 1.9 * _grain(px, py, pz, seed, foot, 0.55, 4)
    else:
        shade = 1.0 + 0.5 * _grain(u, v, 0.0, seed, foot, 0.25, 4)
    for c in range(3):
        colour[c] *= shade

    # Windows on buildings, in a grid of one storey by one bay.
    if material == w.FACADE or material == w.BRICK or material == w.PLASTER:
        bay = 2.6 if material == w.FACADE else 3.3
        bu, bv = u / bay + 0.13, v / 2.9
        iu, iv = int(np.floor(bu)), int(np.floor(bv))
        du = abs(bu - iu - 0.5) * bay
        dv = abs(bv - iv - 0.55) * 2.9
        half_w = 0.75 if material == w.FACADE else 0.55
        frame = _line(du, half_w + 0.09, foot) * _line(dv, 0.79, foot)
        glass = _line(du, half_w, foot) * _line(dv, 0.70, foot)
        glass *= 1.0 - _line(du, 0.035, foot)
        tone = 0.10 + 0.35 * _hash(iu, iv, seed + 5) + 0.25 * _grain(u, v, 0.0, seed, foot, 0.7, 3)
        for c in range(3):
            colour[c] = colour[c] * (1 - frame) + 0.93 * frame
            colour[c] = colour[c] * (1 - glass) + tone * (0.75, 0.9, 1.15)[c] * glass


@njit(cache=True)
def _ground(x, z, lateral, along, foot, colour):
    if lateral < w.ROAD_HALF:
        shade = 0.33 + 0.30 * _grain(x, z, 0.0, 1, foot, 0.9, 5)
        shade += 0.08 * _grain(x, z, 0.0, 9, foot, 6.0, 3)
        dash = _line(lateral, 0.07, foot) * (1.0 if (along % 6.0) < 3.0 else 0.0)
        edge = _line(abs(lateral - (w.ROAD_HALF - 0.3)), 0.06, foot)
        paint = 0.85 + 0.3 * _grain(x, z, 0.0, 4, foot, 0.3, 3)
        for c in range(3):
            colour[c] = shade * (1.0, 1.0, 1.04)[c]
            colour[c] += dash * (paint * (0.92, 0.78, 0.25)[c] - colour[c])
            colour[c] += edge * (paint * 0.9 - colour[c])
    elif lateral < w.WALK_HALF:
        iu, iv = int(np.floor(along / 0.6)), int(np.floor(lateral / 0.6))
        joint = max(
            _line(min(along - 0.6 * iu, 0.6 * iu + 0.6 - along), 0.012, foot),
            _line(min(lateral - 0.6 * iv, 0.6 * iv + 0.6 - lateral), 0.012, foot),
        )
        kerb = _line(abs(lateral - w.ROAD_HALF - 0.1), 0.1, foot)
        shade = 0.66 + 0.22 * (_hash(iu, iv, 3) - 0.5) * _band(0.6, foot)
        shade += 0.22 * _grain(x, z, 0.0, 2, foot, 0.5, 4)
        shade = shade * (1 - 0.55 * joint) + 0.2 * kerb
        for c in range(3):
            colour[c] = shade * (1.03, 1.0, 0.94)[c]
    else:
        shade = 1.0 + 1.1 * _grain(x, z, 0.0, 6, foot, 0.5, 4)
        shade += 0.5 * _grain(x, z, 0.0, 8, foot, 4.0, 3)
        for c in range(3):
            colour[c] = shade * (0.34, 0.48, 0.20)[c]


@njit(cache=True)
def _box_hit(start, d0, d1, d2, half):
    """Slab test. Returns (distance, axis of the entry face), or (inf, 0)."""
    near, far, axis = -1e18, 1e18, 0
    for k in range(3):
        d = d0 if k == 0 else d1 if k == 1 else d2
        if d == 0.0:
            d = 1e-12
        ta, tb = (-half[k] - start[k]) / d, (half[k] - start[k]) / d
        if ta > tb:
            ta, tb = tb, ta
        if ta > near:
            near, axis = ta, k
        far = min(far, tb)
    return (near if near <= far else np.inf), axis


@njit(parallel=True, cache=True)
def _cast(rotation, origin, fx, fy, cx, cy, prims, rects, ground_map, map_origin, image, depth):
    height, width = depth.shape
    for row in prange(height):
        best = np.full(width, 1e9)
        hit = np.full(width, -1)
        face = np.zeros(width, np.int64)
        rays = np.empty((width, 3))
        for col in range(width):
            a, b = (col - cx) / fx, (row - cy) / fy
            for c in range(3):
                rays[col, c] = rotation[c, 0] * a + rotation[c, 1] * b + rotation[c, 2]
            if rays[col, 1] > 1e-6:
                best[col] = (w.CAMERA_HEIGHT - origin[1]) / rays[col, 1]
                hit[col] = -2
        # Nearest primitive on each ray: boxes and ellipsoids.
        half = np.empty(3)
        start = np.empty(3)
        for n in range(prims.shape[0]):
            x0, x1, y0, y1 = rects[n]
            if row < y0 or row >= y1:
                continue
            p = prims[n]
            cos, sin = p[w.COS], p[w.SIN]
            half[0], half[1], half[2] = p[w.HX], 0.5 * (p[w.BOTTOM] - p[w.TOP]), p[w.HZ]
            dx, dz = origin[0] - p[w.CX], origin[2] - p[w.CZ]
            start[0] = cos * dx - sin * dz
            start[1] = origin[1] - 0.5 * (p[w.TOP] + p[w.BOTTOM])
            start[2] = sin * dx + cos * dz
            for col in range(x0, x1):
                d0 = cos * rays[col, 0] - sin * rays[col, 2]
                d1 = rays[col, 1]
                d2 = sin * rays[col, 0] + cos * rays[col, 2]
                if p[w.KIND] == w.BOX:
                    t, axis = _box_hit(start, d0, d1, d2, half)
                    if 0.1 < t < best[col]:
                        best[col], hit[col], face[col] = t, n, axis
                    continue
                qa = (d0 / half[0]) ** 2 + (d1 / half[1]) ** 2 + (d2 / half[2]) ** 2
                qb = (start[0] * d0 / half[0] ** 2 + start[1] * d1 / half[1] ** 2
                      + start[2] * d2 / half[2] ** 2)
                qc = ((start[0] / half[0]) ** 2 + (start[1] / half[1]) ** 2
                      + (start[2] / half[2]) ** 2 - 1.0)
                disc = qb * qb - qa * qc
                if disc <= 0:
                    continue
                t = (-qb - np.sqrt(disc)) / qa
                if not 0.1 < t < best[col]:
                    continue
                if p[w.MATERIAL] != w.FOLIAGE:
                    best[col], hit[col], face[col] = t, n, 3
                    continue
                # Leafy edge: noise removes parts of the thin rim of the crown.
                point = origin + t * rays[col]
                noise = _noise(3 * point[0], 3 * point[1], 3 * point[2], int(p[w.SEED]))
                if disc / qa >= 0.45 * noise:
                    best[col], hit[col], face[col] = t, n, 3

        colour = np.empty(3)
        for col in range(width):
            ray = rays[col]
            length = np.sqrt(ray[0] ** 2 + ray[1] ** 2 + ray[2] ** 2)
            t = best[col]
            if hit[col] == -1:
                up = min(1.0, max(0.0, -ray[1] / length * 3.0))
                cloud = _noise(3.0 * ray[0] / length, 9.0 * ray[1] / length,
                               3.0 * ray[2] / length, 77)
                cloud = max(0.0, cloud - 0.55) * 1.2
                for c in range(3):
                    sky = SKY_LOW[c] + up * (SKY_TOP[c] - SKY_LOW[c])
                    image[row, col, c] = sky + cloud * (1.0 - sky)
                depth[row, col] = np.inf
                continue
            px = origin[0] + t * ray[0]
            py = origin[1] + t * ray[1]
            pz = origin[2] + t * ray[2]
            foot = t * length / fx
            if hit[col] == -2:
                gx = (px - map_origin[0]) / GROUND_STEP
                gz = (pz - map_origin[1]) / GROUND_STEP
                i = min(max(int(gx), 0), ground_map.shape[0] - 1)
                j = min(max(int(gz), 0), ground_map.shape[1] - 1)
                lateral, along, lit = ground_map[i, j]
                # A grazing ray has a long footprint along the ground.
                slant = max(0.15, abs(ray[1]) / length)
                _ground(px, pz, lateral, along, foot / np.sqrt(slant), colour)
                light = 0.50 + 0.60 * lit * -SUN[1]
            else:
                p = prims[hit[col]]
                cos, sin = p[w.COS], p[w.SIN]
                dx, dz = px - p[w.CX], pz - p[w.CZ]
                lx, lz = cos * dx - sin * dz, sin * dx + cos * dz
                up = w.CAMERA_HEIGHT - py
                axis = face[col]
                if axis == 3:  # ellipsoid: normal of the surface
                    half_y = 0.5 * (p[w.BOTTOM] - p[w.TOP])
                    n0 = lx / p[w.HX] ** 2
                    n1 = (py - 0.5 * (p[w.TOP] + p[w.BOTTOM])) / half_y**2
                    n2 = lz / p[w.HZ] ** 2
                    u, v = lx, up
                elif axis == 0:
                    n0, n1, n2, u, v = np.sign(lx), 0.0, 0.0, lz, up
                elif axis == 2:
                    n0, n1, n2, u, v = 0.0, 0.0, np.sign(lz), lx, up
                else:
                    n0, n1, n2, u, v = 0.0, -1.0, 0.0, lx, lz
                norm = np.sqrt(n0 * n0 + n1 * n1 + n2 * n2)
                wx, wz = (cos * n0 + sin * n2) / norm, (-sin * n0 + cos * n2) / norm
                light = 0.55 + 0.6 * max(0.0, wx * SUN[0] + n1 / norm * SUN[1] + wz * SUN[2])
                if axis != 3:
                    light *= 0.72 + 0.28 * min(1.0, up / 1.2)
                for c in range(3):
                    colour[c] = p[w.RED + c]
                # Each face has its own part of the texture.
                _surface(int(p[w.MATERIAL]), u + 7.3 * axis, v, px, py, pz,
                         int(p[w.SEED]), foot, colour)
            haze = 1.0 - np.exp(-t / 450.0)
            for c in range(3):
                value = min(1.0, max(0.0, colour[c] * light))
                image[row, col, c] = value + haze * (SKY_LOW[c] - value)
            depth[row, col] = t


@njit(cache=True)
def _ground_table(xz, step, xs, zs, out):
    for i in range(len(xs)):
        for j in range(len(zs)):
            best, k_best = 1e18, 0
            # Coarse search, then fine search near the best sample.
            for k in range(0, len(xz), 8):
                d = (xz[k, 0] - xs[i]) ** 2 + (xz[k, 1] - zs[j]) ** 2
                if d < best:
                    best, k_best = d, k
            for k in range(k_best - 8, k_best + 9):
                m = k % len(xz)
                d = (xz[m, 0] - xs[i]) ** 2 + (xz[m, 1] - zs[j]) ** 2
                if d < best:
                    best, k_best = d, m
            out[i, j, 0] = np.sqrt(best)
            out[i, j, 1] = k_best * step


def _ground_map(town: w.Town) -> tuple[np.ndarray, np.ndarray]:
    """Grid over the ground: distance to the road centre, arc length, and sunlight."""
    low = town.road.xz.min(0) - 60.0
    high = town.road.xz.max(0) + 60.0
    xs = np.arange(low[0], high[0], GROUND_STEP) + GROUND_STEP / 2
    zs = np.arange(low[1], high[1], GROUND_STEP) + GROUND_STEP / 2
    table = np.ones((len(xs), len(zs), 3))
    _ground_table(town.road.xz, town.road.step, xs, zs, table)

    # A ground point is in shadow if the ray to the sun hits a static primitive.
    reach = SUN[[0, 2]] / -SUN[1]
    for p in town.static:
        top = w.CAMERA_HEIGHT - p[w.TOP]
        radius = np.hypot(p[w.HX], p[w.HZ])
        ends = np.array([[p[w.CX], p[w.CZ]], [p[w.CX], p[w.CZ]] - reach * top])
        i0, j0 = np.maximum(np.floor((ends.min(0) - radius - low) / GROUND_STEP).astype(int), 0)
        i1, j1 = np.ceil((ends.max(0) + radius - low) / GROUND_STEP).astype(int) + 1
        gx, gz = np.meshgrid(xs[i0:i1], zs[j0:j1], indexing="ij")
        if not gx.size:
            continue
        cos, sin = p[w.COS], p[w.SIN]
        dx, dz = gx - p[w.CX], gz - p[w.CZ]
        half = (p[w.HX], 0.5 * (p[w.BOTTOM] - p[w.TOP]), p[w.HZ])
        start = (cos * dx - sin * dz,
                 np.full(gx.shape, w.CAMERA_HEIGHT - 0.5 * (p[w.TOP] + p[w.BOTTOM])),
                 sin * dx + cos * dz)
        ray = (cos * SUN[0] - sin * SUN[2], SUN[1], sin * SUN[0] + cos * SUN[2])
        if p[w.KIND] == w.BOX:
            near, far = np.zeros(gx.shape), np.full(gx.shape, np.inf)
            for k in range(3):
                d = ray[k] if ray[k] != 0 else 1e-12
                ta, tb = (-half[k] - start[k]) / d, (half[k] - start[k]) / d
                near = np.maximum(near, np.minimum(ta, tb))
                far = np.minimum(far, np.maximum(ta, tb))
            shadow = near <= far
        else:
            qa = sum((ray[k] / half[k]) ** 2 for k in range(3))
            qb = sum(start[k] * ray[k] / half[k] ** 2 for k in range(3))
            qc = sum((start[k] / half[k]) ** 2 for k in range(3)) - 1.0
            shadow = (qb * qb - qa * qc > 0) & (qb < 0)
        table[i0 : i0 + gx.shape[0], j0 : j0 + gx.shape[1], 2][shadow] = 0.0
    return table, low


def screen_rects(prims, pose, fx, fy, cx, cy, width, height) -> np.ndarray:
    """(M, 4) pixel rectangles (x0, x1, y0, y1) that contain each primitive."""
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    cos, sin = prims[:, w.COS, None], prims[:, w.SIN, None]
    lx = signs[:, 0] * prims[:, w.HX, None]
    lz = signs[:, 2] * prims[:, w.HZ, None]
    corners = np.empty((len(prims), 8, 3))
    corners[:, :, 0] = prims[:, w.CX, None] + cos * lx + sin * lz
    corners[:, :, 1] = np.where(signs[:, 1] < 0, prims[:, w.TOP, None], prims[:, w.BOTTOM, None])
    corners[:, :, 2] = prims[:, w.CZ, None] - sin * lx + cos * lz
    local = (corners - pose[:3, 3]) @ pose[:3, :3]
    z = local[:, :, 2]
    safe = np.maximum(z, 0.3)
    u = fx * local[:, :, 0] / safe + cx
    v = fy * local[:, :, 1] / safe + cy
    rects = np.column_stack([
        np.clip(np.floor(u.min(1)), 0, width), np.clip(np.ceil(u.max(1)) + 1, 0, width),
        np.clip(np.floor(v.min(1)), 0, height), np.clip(np.ceil(v.max(1)) + 1, 0, height),
    ]).astype(np.int64)
    rects[(z.min(1) < 0.3) & (z.max(1) > 0.0)] = (0, width, 0, height)  # near plane
    rects[z.max(1) <= 0.0] = 0
    return rects


class Renderer:
    """Render colour and depth images of a town from a stereo camera."""

    def __init__(self, town: w.Town, camera: StereoCamera, supersample: int = 2):
        self.town = town
        self.camera = camera
        self.supersample = supersample
        self.ground_map, self.map_origin = _ground_map(town)

    def view(self, pose: np.ndarray, frame: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """(H, W, 3) colour in [0, 1] and (H, W) depth along z from a pose T_wc."""
        cam, s = self.camera, self.supersample
        width, height = cam.width * s, cam.height * s
        fx, fy = cam.fx * s, cam.fy * s
        cx, cy = (cam.cx + 0.5) * s - 0.5, (cam.cy + 0.5) * s - 0.5
        prims = self.town.primitives(frame)
        rects = screen_rects(prims, pose, fx, fy, cx, cy, width, height)
        image = np.empty((height, width, 3))
        depth = np.empty((height, width))
        _cast(pose[:3, :3].copy(), pose[:3, 3].copy(), fx, fy, cx, cy, prims, rects,
              self.ground_map, self.map_origin, image, depth)
        if s > 1:
            image = image.reshape(cam.height, s, cam.width, s, 3).mean((1, 3))
            depth = depth[s // 2 :: s, s // 2 :: s]
        return image, depth

    def stereo(self, pose: np.ndarray, frame: int, noise: float = 2.0):
        """Left and right colour images (uint8) with sensor noise, and the left depth."""
        right = pose.copy()
        right[:3, 3] += self.camera.baseline * pose[:3, 0]
        out, depths = [], []
        for side, view_pose in enumerate((pose, right)):
            image, depth = self.view(view_pose, frame)
            rng = np.random.default_rng([frame, side])
            grain = rng.normal(0.0, noise, image.shape[:2])[:, :, None]
            out.append(np.clip(image * 255.0 + grain + 0.5, 0, 255).astype(np.uint8))
            depths.append(depth)
        return out[0], out[1], depths[0]
