"""Depth error, near range and mount angle tables for README.md. figures.py imports it."""

from math import radians, tan

SIGMA_D = 0.25  # px, assumed disparity noise (not measured)
MAX_DISPARITY = 128  # px, default of parallax.stereo.match
DISTANCES = (0.5, 1.0, 2.0, 5.0, 10.0)  # m


def focal(width: int, hfov_deg: float) -> float:
    """Pinhole focal length in pixels from the image width and horizontal field of view."""
    return 0.5 * width / tan(radians(hfov_deg) / 2)


# name, focal length [px], baseline [m]
RIGS = (
    ("OAK-D Lite, 640x480", focal(640, 73), 0.075),
    ("RoAD.B, 640 px per eye", focal(640, 70), 0.055),
    ("RoAD.B, 1280 px per eye", focal(1280, 70), 0.055),
    ("Own bar, 1280 px, 120 mm", focal(1280, 70), 0.120),
    ("Own bar, 1280 px, 200 mm", focal(1280, 70), 0.200),
)


def main() -> None:
    print("Depth noise, 1 sigma: Z^2 sigma_d / (f B)")
    print("rig | f [px] | " + " | ".join(f"{z:g} m" for z in DISTANCES) + " | Z min [m]")
    for name, f, b in RIGS:
        cells = " | ".join(f"{100 * z * z * SIGMA_D / (f * b):.2g} cm" for z in DISTANCES)
        print(f"{name} | {f:.0f} | {cells} | {f * b / MAX_DISPARITY:.2f}")

    print("\nDepth bias at 5 m from a relative yaw error: Z^2 dtheta / B")
    for angle in (0.01, 0.05):
        cells = ", ".join(f"B={1000 * b:.0f} mm: {100 * 25 * radians(angle) / b:.1f} cm"
                          for b in (0.055, 0.075, 0.12))
        print(f"{angle} deg: {cells}")

    print("\nYaw change of a 120 mm bar, 1 K across its thickness: alpha L dT / h")
    for name, alpha, h in (("aluminium, h=20 mm", 23e-6, 0.020), ("PLA, h=10 mm", 70e-6, 0.010)):
        print(f"{name}: {alpha * 0.12 / h / radians(1):.3f} deg")

    print("\nEnd slope from a 30 g camera at 60 mm from the clamp: F L^2 / (2 E I)")
    for name, e, i in (("2020 aluminium extrusion", 69e9, 7e-9), ("PLA 20x10 mm", 3e9, 1.67e-9)):
        print(f"{name}: {0.03 * 9.81 * 0.06**2 / (2 * e * i) / radians(1):.5f} deg")

    print("\nMotion blur at 100 deg/s, f=914 px: f omega t")
    for t in (0.001, 0.005):
        print(f"{1000 * t:g} ms: {914 * radians(100) * t:.1f} px")


if __name__ == "__main__":
    main()
