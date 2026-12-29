"""Figures for README.md. All are diagrams or calculations: nothing here is measured.

uv run python docs/own-camera/figures.py [--png DIR]
"""

import argparse
import sys
from math import radians, tan
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "scripts")]

import style  # noqa: E402
from budget import MAX_DISPARITY, SIGMA_D, focal  # noqa: E402

style.use()

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

GREY, LIGHT, BLACK = "#d9d9d9", "#f2f2f2", "#000000"

# Design dimensions [mm]. BOARD, HOLES, LENS_D and LENS_L come from the B0332 datasheet.
BOARD, HOLES, LENS_D, LENS_L = 38.0, 34.0, 14.0, 15.9
BASE, NEAR_BASE = 120.0, 60.0
PLATE_W, PLATE_H, PLATE_T, BAR, STANDOFF, PCB_T = 164.0, 40.0, 3.0, 20.0, 5.0, 1.6

# name, image width [px], horizontal field of view [deg], baseline [m], colour
RIGS = (
    ("OAK-D Lite, 75 mm", 640, 73, 0.075, style.BLUE),
    ("RoAD.B, 55 mm", 1280, 70, 0.055, style.GREEN),
    ("Own bar, 120 mm", 1280, 70, 0.120, style.ORANGE),
)


def rect(ax, x, y, w, h, fill="white", **kw):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=BLACK,
                           linewidth=kw.pop("lw", 0.8), **kw))


def box(ax, x, y, w, h, label, fill="white", size=9):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=BLACK, linewidth=0.8))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size)


def arrow(ax, a, b, both=False, lw=0.8, colour=BLACK):
    ax.annotate("", xy=b, xytext=a, arrowprops={
        "arrowstyle": "<->" if both else "->", "color": colour, "linewidth": lw,
        "shrinkA": 0, "shrinkB": 0, "mutation_scale": 9})


def line(ax, xs, ys, **kw):
    ax.plot(xs, ys, color=kw.pop("color", BLACK), linewidth=kw.pop("lw", 0.5), **kw)


def hdim(ax, x0, x1, y, label, from_y):
    for x in (x0, x1):
        line(ax, [x, x], [from_y, y + (2 if y > from_y else -2)])
    arrow(ax, (x0, y), (x1, y), both=True, lw=0.6)
    ax.text((x0 + x1) / 2, y + 1.2, label, ha="center", va="bottom", fontsize=9)


def vdim(ax, y0, y1, x, label, from_x):
    for y in (y0, y1):
        line(ax, [from_x, x + (2 if x > from_x else -2)], [y, y])
    arrow(ax, (x, y0), (x, y1), both=True, lw=0.6)
    ax.text(x + 1.5, (y0 + y1) / 2, label, ha="left", va="center", fontsize=9)


def blank(figsize, xlim, ylim):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def bar_drawing():
    fig, (front, side) = plt.subplots(
        1, 2, figsize=(9.0, 3.6), gridspec_kw={"width_ratios": [222, 92], "wspace": 0.02})
    for ax, xlim in ((front, (-104, 118)), (side, (-27, 65))):
        ax.set_xlim(*xlim)
        ax.set_ylim(-48, 54)
        ax.set_aspect("equal")
        ax.axis("off")

    # Front view: the plate, the two boards, the second hole position, the extrusion behind.
    half = PLATE_W / 2
    rect(front, -half, -PLATE_H / 2, PLATE_W, PLATE_H, LIGHT)
    for cx in (-BASE / 2, BASE / 2):
        rect(front, cx - BOARD / 2, -BOARD / 2, BOARD, BOARD)
        for dx in (-HOLES / 2, HOLES / 2):
            for dy in (-HOLES / 2, HOLES / 2):
                front.add_patch(Circle((cx + dx, dy), 1.3, fill=False, linewidth=0.6))
        front.add_patch(Circle((cx, 0), LENS_D / 2, facecolor=GREY, edgecolor=BLACK, lw=0.8))
        front.add_patch(Circle((cx, 0), 3.5, facecolor="white", edgecolor=BLACK, lw=0.6))
    for cx in (-NEAR_BASE / 2, NEAR_BASE / 2):
        line(front, [cx, cx], [-7, 7], ls=(0, (4, 3)))
        front.add_patch(Circle((cx, 0), LENS_D / 2, fill=False, ls="--", lw=0.6))
    rect(front, -9, -7, 18, 14)
    front.text(0, 0, "IMU", ha="center", va="center", fontsize=8)
    for y in (-BAR / 2, BAR / 2):
        line(front, [-half, half], [y, y], ls=(0, (2, 3)), lw=0.4)

    hdim(front, -BASE / 2, BASE / 2, 30, "120 baseline", 0)
    hdim(front, -half, half, 42, "164 plate (boards: 158)", PLATE_H / 2)
    hdim(front, -NEAR_BASE / 2, NEAR_BASE / 2, -28, "60 second position", -7)
    hdim(front, -BASE / 2 - BOARD / 2, -BASE / 2 + BOARD / 2, -40, "38 board", -BOARD / 2)
    vdim(front, -PLATE_H / 2, PLATE_H / 2, 90, "40", half)
    front.text(30, -41, "(a) front view [mm]", fontsize=10)

    # Side view, seen from the left. z points to the right, towards the scene.
    z_bar, z_plate = 0.0, BAR
    z_pcb = z_plate + PLATE_T + STANDOFF
    z_face = z_pcb + PCB_T
    rect(side, z_bar, -BAR / 2, BAR, BAR, GREY)
    rect(side, 6, -3, 8, 6)
    rect(side, z_plate, -PLATE_H / 2, PLATE_T, PLATE_H, LIGHT)
    for y in (-HOLES / 2, HOLES / 2):
        rect(side, z_plate + PLATE_T, y - 2, STANDOFF, 4)
    rect(side, z_pcb, -BOARD / 2, PCB_T, BOARD)
    rect(side, z_face, -LENS_D / 2, LENS_L, LENS_D, GREY)

    vdim(side, -BAR / 2, BAR / 2, -8, "", z_bar)
    side.text(-10, 0, "20", ha="right", va="center", fontsize=9)
    hdim(side, z_bar, z_plate, 30, "20", PLATE_H / 2)
    hdim(side, z_face, z_face + LENS_L, 30, "15.9 lens", LENS_D / 2)
    for text, xy, at in (
        ("2020 extrusion", (4, -9), (-24, -26)),
        ("3 mm plate", (z_plate + 1.5, -19), (-8, -34)),
        ("5 mm standoff", (z_pcb - 2.5, -18), (38, -27)),
        ("camera board", (z_pcb + 0.8, -12), (40, -17)),
    ):
        side.annotate(text, xy=xy, xytext=at, fontsize=8.5, va="center",
                      arrowprops={"arrowstyle": "-", "linewidth": 0.5})
    side.text(-24, -44, "(b) side view [mm]", fontsize=10)
    return fig


def wiring():
    fig, ax = blank((9.0, 5.6), (0, 100), (0, 62))
    box(ax, 2, 46, 20, 9, "Left camera\nOV9281 USB", LIGHT)
    box(ax, 2, 24, 20, 9, "Right camera\nOV9281 USB", LIGHT)
    box(ax, 40, 35, 16, 9, "Level shifter\n(if necessary)")
    box(ax, 66, 34, 20, 11, "Raspberry Pi\nPico 2\n(one clock)", LIGHT)
    box(ax, 40, 22, 16, 8, "IMU\nISM330DHCX")
    box(ax, 66, 2, 30, 9, "Laptop, later Jetson Orin Nano", LIGHT)

    # Trigger: one Pico output, the same wire length to each camera.
    arrow(ax, (66, 40), (56, 40))
    line(ax, [40, 31], [40, 40], lw=0.8)
    line(ax, [31, 31], [28.5, 50.5], lw=0.8)
    arrow(ax, (31, 50.5), (22, 50.5))
    arrow(ax, (31, 28.5), (22, 28.5))
    ax.text(61, 41, "trigger", ha="center", va="bottom", fontsize=8.5)
    ax.text(32, 46, "equal wire\nlengths", ha="left", va="center", fontsize=8.5)

    # IMU bus and data-ready.
    line(ax, [56, 70], [28, 28], lw=0.8)
    arrow(ax, (70, 28), (70, 34))
    line(ax, [56, 74], [24, 24], lw=0.8)
    arrow(ax, (74, 24), (74, 34))
    ax.text(57, 28.6, "SPI or I2C", fontsize=8.5, va="bottom")
    ax.text(57, 23.4, "data-ready pin", fontsize=8.5, va="top")

    # USB.
    line(ax, [2, 0.8, 0.8], [53, 53, 8], lw=1.4)
    arrow(ax, (0.8, 8), (66, 8), lw=1.4)
    line(ax, [12, 12], [24, 5], lw=1.4)
    arrow(ax, (12, 5), (66, 5), lw=1.4)
    arrow(ax, (82, 34), (82, 11), lw=1.4)
    ax.text(38, 9, "USB 2: images", fontsize=8.5, va="bottom")
    ax.text(83, 22, "USB: pulse\ntimes, IMU\nsamples", fontsize=8.5, va="center")
    ax.text(1, 60, "(a) connections, stage 3 (diagram)", fontsize=10)
    return fig


def timing():
    fig, ax = plt.subplots(figsize=(9.0, 2.4))
    ax.set_xlim(-17, 100)
    ax.set_ylim(-0.8, 3.6)
    ax.axis("off")
    starts, width, exposure = (10, 60), 2, 16
    t = np.array([0.0, *(v for s in starts for v in (s, s, s + width, s + width)), 100.0])
    level = np.array([0, *([0, 1, 1, 0] * len(starts)), 0])
    ax.plot(t, 2.4 + 0.6 * level, color=BLACK, lw=0.9)
    for n, s in enumerate(starts):
        rect(ax, s, 1.2, exposure, 0.6, GREY)
        mid = s + exposure / 2
        line(ax, [mid, mid], [1.05, 1.95], color=style.ORANGE, lw=1.6)
        ax.text(mid, 0.95, "image time = pulse + exposure / 2", ha="center", va="top",
                fontsize=8.5)
        ax.text(s + exposure + 1, 1.5, f"frame {n + 1}", fontsize=8.5, va="center")
    for x in np.arange(2, 100, 4.2):
        line(ax, [x, x], [-0.5, -0.05], lw=0.9)
    for y, label in ((2.7, "trigger"), (1.5, "exposure, both"), (-0.28, "IMU samples")):
        ax.text(-1.5, y, label, ha="right", va="center", fontsize=9)
    ax.text(-17, 3.45, "(b) time line on the Pico clock (not to scale)", fontsize=10)
    return fig


def depth_error():
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for name, width, fov, base, colour in RIGS:
        f = focal(width, fov)
        near = f * base / MAX_DISPARITY
        z = np.geomspace(near, 20, 200)
        ax.loglog(z, 100 * z**2 * SIGMA_D / (f * base), color=colour, lw=1.4,
                  label=f"{name}: noise, from {near:.2f} m")
        ax.plot(z[0], 100 * z[0] ** 2 * SIGMA_D / (f * base), "o", color=colour, ms=4)
    z = np.geomspace(0.86, 20, 100)
    ax.loglog(z, 100 * z**2 * radians(0.01) / 0.120, "--", color=style.ORANGE,
              label="Own bar: bias from 0.01° yaw error")
    ax.set_xticks([0.2, 0.5, 1, 2, 5, 10, 20], ["0.2", "0.5", "1", "2", "5", "10", "20"])
    ax.set_yticks([0.1, 1, 10, 100], ["0.1", "1", "10", "100"])
    ax.set_xlabel("distance Z [m]")
    ax.set_ylabel("depth error [cm]")
    ax.minorticks_off()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    return fig


def field_of_view():
    fig, (top, share) = plt.subplots(
        1, 2, figsize=(9.0, 3.9), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.28})
    base, depth, slope = 0.120, 1.5, tan(radians(70) / 2)
    left, right, apex = -base / 2, base / 2, (base / 2) / slope
    edge = depth * slope
    top.add_patch(Polygon([(0, apex), (right - edge, depth), (left + edge, depth)],
                          facecolor=GREY, edgecolor="none"))
    for x in (left, right):
        top.plot([x - edge, x, x + edge], [depth, 0, depth], color=BLACK, lw=0.8)
        top.plot(x, 0, "s", color=BLACK, ms=4)
    near = focal(1280, 70) * base / MAX_DISPARITY
    top.axhline(near, color=BLACK, ls="--", lw=0.8)
    top.text(0.72, near - 0.05, f"nearest\nmatch\n{near:.2f} m", va="top", fontsize=8.5)
    top.text(0, 1.3, "seen by\nboth", ha="center", va="center", fontsize=9)
    top.set_xlim(-1.15, 1.15)
    top.set_ylim(-0.05, depth)
    top.set_aspect("equal")
    top.set_xlabel("x [m]\n(a) own bar from above: 70°, 120 mm")
    top.set_ylabel("Z [m]")

    for name, width, fov, b, colour in RIGS:
        near = focal(width, fov) * b / MAX_DISPARITY
        z = np.geomspace(near, 5, 200)
        common = 100 * (1 - b / (2 * z * tan(radians(fov) / 2)))
        share.plot(z, common, color=colour, lw=1.4, label=name)
        share.plot(z[0], common[0], "o", color=colour, ms=4)
    share.set_xlim(0, 5)
    share.set_ylim(70, 100)
    share.set_xlabel("distance Z [m]\n(b) part of the left image that the right camera sees")
    share.set_ylabel("overlap [%]")
    share.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5)
    return fig


def stages():
    fig, ax = blank((9.0, 4.0), (-11, 100), (0, 44))
    centres = (10, 30, 50, 70, 90)

    def camera(x, y, w, h, lenses, r):
        rect(ax, x - w / 2, y - h / 2, w, h, LIGHT)
        for dx in lenses:
            ax.add_patch(Circle((x + dx, y), r, facecolor=GREY, edgecolor=BLACK, lw=0.8))

    y = 27
    camera(10, y, 11, 4, (-4, 4), 1.1)
    camera(30, y, 10, 4, (-3.2, 3.2), 1.2)
    for x in (50, 70):
        rect(ax, x - 8.5, y - 1, 17, 2, GREY)
        for dx in (-6.2, 6.2):
            camera(x + dx, y, 4.4, 4.4, (0,), 1.2)
    rect(ax, 68.6, y - 1.4, 2.8, 2.8)
    box(ax, 66.5, 18.5, 7, 4, "Pico", size=8)
    line(ax, [70, 70], [22.5, y - 1.4], lw=0.8)
    rect(ax, 84, 21, 12, 7, LIGHT)
    for k in range(7):
        line(ax, [85.2 + 1.6 * k] * 2, [23, 28], lw=0.8)
    ax.text(90, 19.8, "Jetson", ha="center", va="top", fontsize=8.5)
    camera(90, 33, 11, 3, (-4, 4), 1.0)

    titles = ("0. OAK-D Lite\n(you have it)", "1. RoAD.B\nmodule", "2. Own bar,\ntwo boards",
              "3. Trigger\nand IMU", "4. Jetson and\ndrone")
    costs = ("US$0", "US$79.99", "US$99.98", "US$19.95\n+ C$6.95", "US$450\nor more")
    totals = ("US$0", "US$79.99", "US$179.97", "US$199.92\n+ C$6.95", "not in the\ncore total")
    for x, title, cost, total in zip(centres, titles, costs, totals, strict=True):
        ax.text(x, 43, title, ha="center", va="top", fontsize=9.5)
        ax.text(x, 14.5, cost, ha="center", va="top", fontsize=10)
        ax.text(x, 6, total, ha="center", va="top", fontsize=9)
    for x in centres[:-1]:
        arrow(ax, (x + 8.8, 37), (x + 11.2, 37))
    line(ax, [-11, 100], [16, 16])
    line(ax, [-11, 100], [8, 8])
    ax.text(-11, 14.5, "stage cost", fontsize=8, va="top")
    ax.text(-11, 6, "total so far", fontsize=8, va="top")
    return fig


FIGURES = {
    "bar": bar_drawing, "wiring": wiring, "timing": timing,
    "depth_error": depth_error, "overlap": field_of_view, "stages": stages,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", type=Path, help="also write PNG copies here, to check them")
    args = parser.parse_args()
    out = HERE / "images"
    out.mkdir(exist_ok=True)
    for name, draw in FIGURES.items():
        fig = draw()
        fig.savefig(out / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
        if args.png:
            args.png.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.png / f"{name}.png", bbox_inches="tight", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    main()
