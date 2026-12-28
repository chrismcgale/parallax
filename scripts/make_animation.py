"""The main animation: tracked features in the camera, the map of points and the paths.

Uses the output of `stereotrail run`. All points and paths are estimates of the odometry,
except the black line, which is the true path of the renderer.
"""

import argparse
from pathlib import Path

import numpy as np
import style
from PIL import Image, ImageDraw

from stereotrail import metrics, se3, sequence, stereo
from stereotrail.image import to_gray
from stereotrail.run import load

WIDTH, CAMERA_HEIGHT, LOWER, MAP_WIDTH = 800, 300, 300, 500


def build_map(drive, result, every=3, grid=4, voxel=0.2):
    """A voxel map from the stereo matcher on a grid of textured pixels, at the estimated poses.

    Returns the centre of each voxel, its mean colour and the frame that confirmed it. A voxel
    goes into the map after two different frames see it, which removes most single errors.
    """
    camera = drive.camera
    v, u = np.mgrid[6 : camera.height - 6 : grid, 6 : camera.width - 6 : grid]
    pixels = np.column_stack([u.ravel(), v.ravel()]).astype(float)
    cols, rows = u.ravel(), v.ravel()
    points, colours, born = [], [], []
    for k in range(0, len(result.poses), every):
        left, right = (to_gray(image) for image in drive.images(k))
        textured = np.abs(left[rows, cols + 2] - left[rows, cols - 2]) > 8.0
        chosen = pixels[textured]
        disparity = stereo.match(left, right, chosen)
        good = np.isfinite(disparity)
        chosen, disparity = chosen[good], disparity[good]
        local = camera.triangulate(
            np.column_stack([chosen, chosen[:, 0] - disparity])
        )
        near = (local[:, 2] < 28.0) & (local[:, 1] > -7.0)
        colour = drive.colour(k)[chosen[near, 1].astype(int), chosen[near, 0].astype(int)]
        points.append(se3.apply(result.poses[k], local[near]))
        colours.append(colour)
        born.append(np.full(near.sum(), k))
    points, colours, born = np.vstack(points), np.vstack(colours), np.concatenate(born)

    keys = np.floor(points / voxel).astype(np.int64)
    _, first, owner = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    count = len(first)
    # The frame that confirms a voxel: the first one after the frame that found it.
    later = born > born[first][owner]
    confirmed = np.full(count, np.iinfo(np.int64).max)
    np.minimum.at(confirmed, owner[later], born[later])
    total = np.bincount(owner, minlength=count)
    mean = np.column_stack(
        [np.bincount(owner, colours[:, c], count) / total for c in range(3)]
    ).astype(np.uint8)
    keep = confirmed < np.iinfo(np.int64).max
    return (keys[first][keep] + 0.5) * voxel, mean[keep], confirmed[keep]


def look_at(eye, target):
    """Pose T_wc of a camera at `eye` that looks at `target`. World y is down."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross([0.0, 1.0, 0.0], forward)
    right /= np.linalg.norm(right)
    return se3.make(np.column_stack([right, np.cross(forward, right), forward]), eye)


def draw_map(points, colours, view, size, paths):
    """Perspective view of the points as small squares, near ones over far ones."""
    scale = 2
    width, height = size[0] * scale, size[1] * scale
    focal = 0.9 * width
    canvas = np.full((height, width, 3), 255, np.uint8)
    local = se3.apply(se3.inverse(view), points)
    front = local[:, 2] > 1.0
    local, colours = local[front], colours[front]
    order = np.argsort(-local[:, 2])
    local, colours = local[order], colours[order]
    u = (focal * local[:, 0] / local[:, 2] + width / 2).astype(int)
    v = (focal * local[:, 1] / local[:, 2] + height / 2).astype(int)
    side = np.clip(np.ceil(focal * 0.24 / local[:, 2]).astype(int), 2, 14)
    inside = (u >= 0) & (v >= 0) & (u < width - side) & (v < height - side)
    u, v, side, colours = u[inside], v[inside], side[inside], colours[inside]
    # Far to near. The size of a square grows as it gets nearer, so draw one size at a time.
    for s in np.unique(side):
        now = side == s
        for dy in range(s):
            for dx in range(s):
                canvas[v[now] + dy, u[now] + dx] = colours[now]
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    for path, colour, line_width in paths:
        p = se3.apply(se3.inverse(view), path)
        ok = p[:, 2] > 1.0
        xy = np.column_stack([
            focal * p[:, 0] / np.maximum(p[:, 2], 1.0) + width / 2,
            focal * p[:, 1] / np.maximum(p[:, 2], 1.0) + height / 2,
        ])
        for i in range(len(p) - 1):
            if ok[i] and ok[i + 1]:
                draw.line([tuple(xy[i]), tuple(xy[i + 1])], fill=colour, width=line_width)
    return image.resize(size, Image.LANCZOS)


class TopView:
    """Bird's-eye panel with x to the right and z up, in metres."""

    def __init__(self, truth, size):
        self.size = size
        xz = truth[:, [0, 2], 3]
        low, high = xz.min(0) - 14, xz.max(0) + 14
        self.scale = min((size[0] - 20) / (high[0] - low[0]), (size[1] - 56) / (high[1] - low[1]))
        self.centre = (low + high) / 2

    def pixel(self, xz):
        offset = (xz - self.centre) * self.scale
        return np.column_stack([self.size[0] / 2 + offset[:, 0], self.size[1] / 2 - offset[:, 1]])

    def draw(self, truth, estimate, points):
        image = Image.new("RGB", self.size, "white")
        draw = ImageDraw.Draw(image)
        for x, y in self.pixel(points[::40][:, [0, 2]]):
            draw.point((x, y), fill=(170, 170, 170))
        for path, colour, width in ((truth, style.TRUTH, 3), (estimate, style.ORANGE, 2)):
            draw.line([tuple(p) for p in self.pixel(path[:, [0, 2], 3])], fill=colour,
                      width=width, joint="curve")
        head = self.pixel(estimate[-1:, [0, 2], 3])[0]
        draw.ellipse([*(head - 4), *(head + 4)], fill=style.ORANGE)
        bar = 20 * self.scale
        left, base = 16, self.size[1] - 16
        draw.line([(left, base), (left + bar, base)], fill="black", width=2)
        draw.text((left + bar + 6, base), "20 m", font=style.font(14), fill="black",
                  anchor="lm")
        small = style.font(14)
        draw.line([(16, 16), (36, 16)], fill=style.TRUTH, width=3)
        draw.text((42, 16), "true path", font=small, fill="black", anchor="lm")
        draw.line([(120, 16), (140, 16)], fill=style.ORANGE, width=2)
        draw.text((146, 16), "estimate", font=small, fill="black", anchor="lm")
        return image


def draw_camera(drive, result, k, history):
    """Left image with the tracks of the last frames and the rejected tracks."""
    scale = 2
    base = Image.fromarray(drive.colour(k)).resize(
        (WIDTH * scale, CAMERA_HEIGHT * scale), Image.LANCZOS
    )
    draw = ImageDraw.Draw(base)
    factor = WIDTH * scale / drive.camera.width
    frame = result.frames[k]
    recent = [dict(zip(f.ids, f.measurements[:, :2], strict=True))
              for f in result.frames[max(k - history, 0) : k]]
    for ident, m in zip(frame.ids, frame.measurements, strict=True):
        trail = [r[ident] * factor for r in recent if ident in r] + [m[:2] * factor]
        if len(trail) < 2:
            continue
        draw.line([tuple(p) for p in trail], fill=style.SKY, width=2)
        x, y = trail[-1]
        draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill="white")
    for u0, v0, u1, v1 in frame.outliers * factor:
        draw.line([(u0, v0), (u1, v1)], fill=style.ORANGE, width=3)
        draw.ellipse([u1 - 4, v1 - 4, u1 + 4, v1 + 4], outline=style.ORANGE, width=2)
    return base.resize((WIDTH, CAMERA_HEIGHT), Image.LANCZOS)


def label(image, position, text, size=17):
    draw = ImageDraw.Draw(image)
    font = style.font(size)
    box = draw.textbbox(position, text, font=font)
    draw.rectangle([box[0] - 5, box[1] - 3, box[2] + 5, box[3] + 3], fill="white")
    draw.text(position, text, font=font, fill="black")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("out/run.npz"))
    parser.add_argument("--data", type=Path, default=sequence.default_path())
    parser.add_argument("--out", type=Path, default=Path("docs/images/drive.webp"))
    parser.add_argument("--step", type=int, default=8, help="camera frames for each picture")
    parser.add_argument("--quality", type=int, default=52)
    args = parser.parse_args()

    drive = sequence.Sequence(args.data)
    result = load(args.run)
    truth = drive.poses[: len(result.poses)]
    points, colours, born = build_map(drive, result)
    distance = metrics.path_length(truth)
    error = metrics.position_error(truth, result.poses)
    top = TopView(truth, (WIDTH - MAP_WIDTH, LOWER))
    frames = []
    view = None
    indices = list(range(args.step, len(truth), args.step))
    for k in [*indices, len(truth) - 1]:
        canvas = Image.new("RGB", (WIDTH, CAMERA_HEIGHT + LOWER), "white")
        canvas.paste(draw_camera(drive, result, k, 6), (0, 0))
        pose = result.poses[k]
        # The view follows the car from behind and above, with some delay.
        eye = se3.apply(pose, np.array([[0.0, 0.0, -17.0]]))[0] + (0.0, -17.0, 0.0)
        target = se3.apply(pose, np.array([[0.0, 0.0, 10.0]]))[0]
        wanted = np.concatenate([eye, target])
        view = wanted if view is None else view + 0.3 * (wanted - view)
        visible = born <= k
        lane = np.array([0.0, 1.5, 0.0])
        paths = [(truth[: k + 1, :3, 3] + lane, style.TRUTH, 5),
                 (result.poses[: k + 1, :3, 3] + lane, style.ORANGE, 4)]
        canvas.paste(
            draw_map(points[visible], colours[visible], look_at(view[:3], view[3:]),
                     (MAP_WIDTH, LOWER), paths),
            (0, CAMERA_HEIGHT),
        )
        canvas.paste(top.draw(truth[: k + 1], result.poses[: k + 1], points[visible]),
                     (MAP_WIDTH, CAMERA_HEIGHT))
        label(canvas, (10, 8), f"Left camera, frame {k + 1} of {len(truth)}. "
                               f"Blue: tracks in use, orange: rejected")
        label(canvas, (10, CAMERA_HEIGHT + 8), f"Map: {visible.sum():,} voxels of 0.2 m")
        label(canvas, (10, CAMERA_HEIGHT + LOWER - 28),
              f"{distance[k]:.0f} m driven, position error {error[k]:.2f} m")
        ImageDraw.Draw(canvas).line(
            [(0, CAMERA_HEIGHT), (WIDTH, CAMERA_HEIGHT)], fill="black"
        )
        frames.append(canvas)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    durations = [100] * (len(frames) - 1) + [1800]
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, quality=args.quality, method=4)
    frames[len(frames) * 2 // 3].save(args.out.with_suffix(".check.png"))
    print(f"{len(frames)} pictures, {args.out.stat().st_size / 1e6:.2f} MB, "
          f"{args.step:.0f} times the speed of the drive")


if __name__ == "__main__":
    main()
