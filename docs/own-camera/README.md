# Design study: a stereo camera for parallax

**Not planned:** the camera build is dropped. parallax uses the OAK-D Lite. This study stays for reference.

parallax now gets its images from a world that it renders itself. This study tells how to replace
that world with images from a stereo camera that you build and measure.

**Status: a paper study.** Nothing is bought, built or measured. All depth errors below are
calculations.

[`figures.py`](figures.py) draws the figures (`uv run python docs/own-camera/figures.py`).

## Recommendation

1. Start at no cost. Record with the OAK-D Lite that you have, and measure ground truth.
2. Then buy one synchronized USB stereo module (US$79.99). It works on the laptop and needs no driver.
3. Then build your own bar with two global shutter modules, a measured baseline and a trigger.
4. Add the IMU and the common clock. Move to a Jetson Orin Nano last.

![Five stages as simple drawings, from the OAK-D Lite to the Jetson, with the cost of each stage and the total so far](images/stages.svg)

*Stages and prices (diagram, not to scale). Prices are from the shop pages, without tax or shipping.*

The OAK-D Lite already has a synchronized global shutter pair and an IMU. Your own camera does not
win on convenience. It gives a longer baseline, more pixels, and work that you can show: optics,
mechanics, timing and calibration.

## Sensor options

The prices and stock states come from the shop pages on the day of this study. Check them again
before an order. Tax and shipping are not included.

| Part | Sensor | Price | Stock on the page | Interface | Trigger input |
|---|---|---|---|---|---|
| [Arducam RoAD.B stereo, 55 mm][roadb] | 2 x 1280x800 mono | US$79.99 | "Add to Cart", no stock line | USB 2 (UVC), one frame for both eyes | Port listed, details not published on the page |
| [Arducam OV9281 USB board][ov9281usb] | OV9281 mono | US$49.99 | "Add to Cart", no stock line | USB 2 (UVC) | Yes |
| [Waveshare OV9281 USB (A)][wsusb] | OV9281 mono, 120° | US$26.99 | In stock | USB 2 (UVC), MJPG only | Not listed |
| [InnoMaker OV9281][inno9281] | OV9281 mono | US$34.99 | In stock | MIPI CSI-2 | Yes, isolated |
| [InnoMaker IMX296][inno296] | IMX296 mono, 1456x1088 | US$69.00 | In stock | MIPI CSI-2 | Yes |
| [Raspberry Pi GS camera][pigs] | IMX296 colour | C$72.45 | Out of stock | MIPI CSI-2 | Yes (solder pad) |
| [Waveshare AR0144 stereo, 52 mm][ar0144] | AR0144 | not read | Backorder | USB 2 (UVC) | Not listed |
| [Luxonis OAK-D Lite][oakshop] (you have one) | 2 x OV7251 | US$269 | In stock | USB | Internal |

For the RoAD.B, the page gives these values: 70° horizontal field of view, 2.8 mm M12 lens, 3 µm
pixels, 86.5 x 31.4 x 20.2 mm, 68.7 g, maximum 1.2 W. Uncompressed video is 1280x400 at 30 frames
per second (fps) for the two eyes together. 2560x800 needs MJPG at 30 fps, or YUYV at 10 fps. The
page does not say if the small modes scale the image or crop it.

The OV9281 is the choice for your own bar. It is mono, it has a global shutter and a trigger, and
USB and MIPI boards exist. The IMX296 gives more pixels, but each eye then needs a CSI port and a
driver.

## Hardware synchronization

A global shutter exposes all rows at one time. The two cameras must also expose at the same time. At
100°/s, a 5 ms difference moves the image by 8 px at a focal length of 914 px.

- **Stage 1 (RoAD.B):** the maker states that the two sensors are synchronized in hardware. Test this
  with a fast counter in front of the two lenses, for example LEDs that the microcontroller steps.
- **Stage 3 (own bar):** one microcontroller output drives the trigger inputs of the two cameras.
  Use wires of equal length.

![Block diagram: the Pico 2 sends the trigger through a level shifter to both cameras, reads the IMU, and sends times to the laptop](images/wiring.svg)

![Time line: each trigger pulse starts one exposure of both cameras, and IMU samples run on the same clock](images/timing.svg)

*Wiring and timing of stage 3 (design, not built). The image time is the middle of the exposure.*

Arducam describes an external trigger mode for its OV9281 USB boards, set through `v4l2-ctl`
controls. The trigger voltage for the USB board is **not confirmed**. Some Arducam boards use 1.8 V.
Read the documentation of the board before you connect a 3.3 V output. The dimension drawing in the
[data sheet][ds] of this board does not show the trigger contacts. Find them before you buy the second
board.

## IMU and time synchronization

| IMU | Price | Stock |
|---|---|---|
| [Adafruit ISM330DHCX][ism] | US$19.95 | In stock |
| [Adafruit ICM-20948][icm] | US$19.95 | In stock |
| [Adafruit LSM6DSOX][lsm] | US$11.95 | Out of stock |

Use the ISM330DHCX on a [Raspberry Pi Pico 2][pico] (C$6.95, in stock) or on a board that you have.
Put the IMU on the camera bar, not on a cable end.

- The Pico reads the IMU when the data-ready pin changes, and stamps the sample with its own clock.
- The Pico makes the camera trigger and stamps each pulse with the same clock.
- A counter goes with each pulse. The laptop pairs frame n with pulse n and finds lost frames from
  the gaps in the arrival times.
- The image time is the pulse time plus half the exposure time. Keep the exposure fixed.

If the RoAD.B trigger port does not work, let an infrared LED on the Pico flash a coded pattern into
the two views. The module has no infrared filter. The pattern gives the offset between frames and the
Pico clock. Kalibr can then refine the constant offset.

## Baseline and depth error

For focal length f in pixels and baseline B, depth is Z = f B / d. A disparity noise σ_d gives
σ_Z = Z² σ_d / (f B). The table assumes σ_d = 0.25 px, which is not measured. Z min uses the maximum
disparity of 128 px in `parallax.stereo.match`. [`budget.py`](budget.py) reproduces all numbers in
this section and in the mount section.

| Rig | f [px] | 1 m | 2 m | 5 m | 10 m | Z min |
|---|---|---|---|---|---|---|
| OAK-D Lite, 640x480, 75 mm | 432 | 0.77 cm | 3.1 cm | 19 cm | 77 cm | 0.25 m |
| RoAD.B, 640 px per eye if scaled | 457 | 0.99 cm | 4.0 cm | 25 cm | 99 cm | 0.20 m |
| RoAD.B, 1280 px per eye | 914 | 0.50 cm | 2.0 cm | 12 cm | 50 cm | 0.39 m |
| Own bar, 1280 px, 120 mm | 914 | 0.23 cm | 0.91 cm | 5.7 cm | 23 cm | 0.86 m |
| Own bar, 1280 px, 200 mm | 914 | 0.14 cm | 0.55 cm | 3.4 cm | 14 cm | 1.43 m |

![Depth error against distance on logarithmic axes: the 120 mm bar has the lowest noise but the farthest near limit](images/depth_error.svg)

*Calculated 1σ depth noise (solid, σ_d = 0.25 px, assumed) and the bias from a 0.01° yaw error
(dashed). Each line starts at Z min.*

Use **120 mm** for the own bar. It decreases the noise at 5 m to less than one third of the OAK-D
Lite value. Make the bar with a second hole position at 60 mm for close work indoors.

The boards are 38 x 38 mm, so the bar is 158 mm wide across the boards. It does **not** fit across the
150 mm payload bay of tern. For tern, use a baseline of 110 mm or less, or mount the bar outside the
bay.

![View from above of the two fields of view, and the image overlap against distance](images/overlap.svg)

*Fields of view (calculated from the data sheet angles, without lens distortion). The dots mark Z min
for a maximum disparity of 128 px.*

A rotation error between the two cameras causes a bias that noise averaging does not remove. A yaw
error δθ gives a depth error of Z² δθ / B. At 5 m and B = 120 mm, 0.01° gives 3.6 cm and 0.05° gives
18 cm. The mount thus matters as much as the baseline.

## Lens

Use a low-distortion M12 lens with approximately 70° horizontal field of view. The RoAD.B and the
Arducam USB board include one. A 120° lens sees more texture during fast rotation, but it halves f,
so the depth noise doubles. It also needs a fisheye model if the distortion is large.

Focus the two lenses on a target at approximately 2 m, then lock the threads with a small amount of
glue. Calibrate only after that. A lens that turns makes the calibration invalid.

Exposure limits motion blur. At 100°/s and f = 914 px, 1 ms gives 1.6 px and 5 ms gives 8 px.

## Mount stiffness

| Case | Angle change (calculated) |
|---|---|
| 120 mm aluminium bar, 20 mm thick, 1 K across the thickness | 0.008° |
| 120 mm PLA bar, 10 mm thick, 1 K across the thickness | 0.048° |
| 2020 aluminium extrusion, 30 g camera 60 mm from the clamp, 1 g | 0.00006° |
| PLA bar 20 x 10 mm, same load | 0.006° |

The material values are typical values, not measurements of your parts.

![Front and side drawing of the camera bar: two 38 mm boards at a 120 mm baseline on a plate and a 2020 extrusion](images/bar.svg)

*Design drawing of the own bar (not built). Board, hole and lens sizes are from the
[Arducam data sheet][ds]. Plate, standoff and extrusion sizes are choices. Measure your parts before
you drill.*

- Use one aluminium extrusion or a carbon tube as the structure.
- Screw a flat 3 mm aluminium plate to it. The 34 mm hole pattern of a board does not fit on a 20 mm
  extrusion face.
- Screw each camera board to the plate with four M2.5 screws on standoffs.
- Print only the parts that protect or locate: covers, cable clamps, the tripod adapter.
- Print those parts in ABS or ASA on the Voron 2.4 if they go in the sun.
- Do not let a cable pull on a camera board.
- Keep warm parts away from one side of the bar.

## Interface: laptop first, Jetson later

**Laptop.** UVC cameras need no driver. A capture program (Python with OpenCV, `v4l2` controls) writes
the layout of `parallax.recording`. Record first and process later: the odometry does not run at
the camera rate now. For the OAK-D Lite, [the recorder](RECORDING.md) does this. A UVC camera needs
its own capture code and calibration, then the same `Writer`.

Two USB cameras can exceed one USB 2 bus in uncompressed modes. Put them on two controllers, or use
a lower rate. MJPG compression can decrease the match quality: measure it on a static scene.

**Jetson Orin Nano.** The same USB cameras and the same Pico move to the Jetson without a new driver.
A later MIPI version uses the two CSI connectors and the InnoMaker or Arducam boards, and it needs a
driver that matches the JetPack release. Do that only if USB limits the rate. On the day of this
study, [Seeed listed a developer kit bundle][seeed] at US$450.30 and [Waveshare a kit][wsorin] at
US$634.99. The Jetson is not in the total below.

## Comparison with your OAK-D Lite

| Property | OAK-D Lite | RoAD.B | Own bar (stage 3) |
|---|---|---|---|
| Stereo pixels per eye | 640x480 | 1280x800 | 1280x800 |
| Baseline | 75 mm | 55 mm | 120 mm |
| Horizontal field of view | 73° | 70° | 70° |
| Global shutter, synchronized | yes | yes (maker's statement) | yes, you must test it |
| IMU | BMI270 on board | none | ISM330DHCX on your Pico |
| Calibration from the factory | yes | none listed | none |
| Depth on the camera | yes | no | no |
| Cost for you | 0 | US$79.99 | see the total |

Luxonis states that Kickstarter units have no IMU. Check that yours sends IMU data. The
[Luxonis page][oakdocs] gives the OAK-D Lite values. `aero/rinnegan` already has a capture path and
a calibration note for it.

## Calibration procedure

1. Print a ChArUco or AprilGrid board. Glue it to a flat rigid plate. Measure the square size.
2. Set the focus, lock it, and set a fixed exposure.
3. Record 50 or more views. Include the image corners, tilts and two distances.
4. Calibrate each camera, then the pair (OpenCV or Kalibr in a container).
5. Rectify. Measure the vertical error of matched corners on views that the fit did not use.
6. Record the IMU at rest for some hours. Get the noise values from an Allan variance.
7. Move the board view through all axes. Get the camera to IMU transform and time offset (Kalibr).
8. Store the result with the date of the recording and the camera serial number.

Targets, not measurements: reprojection error below 0.3 px RMS, vertical error below 0.25 px.
Calibrate again after a knock. Before each data session, record one board at a known distance as a
check.

## Ground truth

| Method | What it checks | Range | Cost |
|---|---|---|---|
| Board at distances that you measure with a tape or laser meter | Depth bias and noise | 0.5 to 10 m | 0 if you have the meter |
| Voron 2.4 toolhead moves a small tag, camera on a separate tripod | Small changes in 3D position | under 1 m, 300 mm travel | 0 |
| AprilTags on the floor at surveyed positions (your carpark method) | Trajectory | one room | print only |
| Start and end in one physical jig | End point error of a long loop | any | 0 |
| Motion capture (for example Vicon), if a lab gives access | Full trajectory | lab volume | not known |

For the Voron method, keep the heaters off. You mount the tag, check the clearance and start each
move. The tag position in the camera frame needs a fit of one rigid transform. Report the errors
that remain after the fit.

## Stages

| Stage | What you do by hand | What software does | Exit test |
|---|---|---|---|
| 0. OAK-D Lite, US$0 | Confirm that carpark does not need it. Print the board. Measure distances. Walk a loop. | Capture and convert, rectify, run parallax | Depth error table and loop end error from real images |
| 1. RoAD.B | Order it. Put it on a tripod or a stiff plate. Calibrate. Record. | UVC capture, synchronization test | Measured σ_d. Same tests as stage 0, side by side |
| 2. Own bar | Order two boards. Cut or choose the bar. Mount, focus, lock. | Two-stream capture, stereo calibration | Calibration stable after one day and one warm-up |
| 3. Trigger and IMU | Read the board voltage. Wire and solder. Check with a scope or logic analyzer. | Pico firmware, time stamps, Kalibr | Trigger skew and camera to IMU offset measured |
| 4. Jetson and drone | Get the Jetson. Make the mount. Do all flight work. | Port the capture, run the CUDA front end | Recording on the move with no lost frame |

Stage 0 decides if stages 2 and 3 are worth the work. If stage 0 shows that the matcher or the
calibration limits the error, repair that first.

## Use on a small drone

A 120 mm bar helps at low height: landing, obstacles and indoor odometry. It does not help tern in
cruise. At 50 m, the noise for f = 914 px and σ_d = 0.25 px is approximately 5.7 m, before any yaw
bias. A survey camera that moves forward gets a much longer baseline from two successive images.

Add the mass of the boards, bar, Pico and computer to the 0.5 kg payload budget. The RoAD.B alone is
68.7 g. Vibration of a VTOL airframe can move the mount and add noise to the IMU: test it on the
ground first.

## Risks

| Risk | Effect | Action |
|---|---|---|
| RoAD.B trigger port is not usable | No common clock at stage 1 | LED pattern; stage 3 uses other boards |
| Trigger voltage is wrong | Damaged board | Read the board documentation and measure first |
| USB trigger mode drops frames or is slow | Low rate at stage 3 | Test one board before you buy the second |
| Calibration drifts | Depth bias | One-part bar, check view in each session |
| USB bandwidth | Lost frames | Two controllers, lower rate |
| Shop stock changes | Delay | The parts have equivalents in the sensor table |
| Own camera gives no better result than the OAK-D Lite | Time lost | The stage 0 baseline makes this visible early |

## Cost

| Item | Stage | Price |
|---|---|---|
| RoAD.B stereo module | 1 | US$79.99 |
| 2 x Arducam OV9281 USB board | 2 | US$99.98 |
| ISM330DHCX board | 3 | US$19.95 |
| Raspberry Pi Pico 2 | 3 | C$6.95 |
| **Stages 1 to 3** | | **US$199.92 + C$6.95** |

At an **assumed** rate of 1.40 CAD for 1 USD, the total is approximately C$287, before tax, shipping
and duty. Not priced: bar, screws, wires, level shifter, USB cables, tripod, calibration plate and
filament. You can have most of these. The Jetson (stage 4) costs US$450 or more if you buy one.

[ds]: https://www.uctronics.com/download/Amazon/B0332_OV9281_Global_Shutter_UVC_Camera_Datasheet.pdf
[roadb]: https://www.uctronics.com/arducam-road-b-1mp-mono-global-shutter-synchronized-stereo-camera-55mm-baseline-usb2-kit-with-enclosure.html
[ov9281usb]: https://www.uctronics.com/arducam-120fps-global-shutter-usb-camera-board-1mp-720p-ov9281-uvc-webcam-module-with-low-distortion-m12-lens.html
[wsusb]: https://www.waveshare.com/ov9281-1mp-usb-camera-a.htm
[inno9281]: https://www.inno-maker.com/product/cam-mipi9281raw-v2/
[inno296]: https://www.inno-maker.com/product/cam-mipi296raw-trigger/
[pigs]: https://www.pishop.ca/product/raspberry-pi-global-shutter-camera/
[ar0144]: https://www.waveshare.com/ar0144-stereo-usb-camera-a.htm
[oakshop]: https://shop.luxonis.com/products/oak-d-lite-1
[oakdocs]: https://docs.luxonis.com/hardware/products/OAK-D%20Lite
[ism]: https://www.adafruit.com/product/4502
[icm]: https://www.adafruit.com/product/4554
[lsm]: https://www.adafruit.com/product/4438
[pico]: https://www.pishop.ca/product/raspberry-pi-pico-2/
[seeed]: https://www.seeedstudio.com/NVIDIAr-Jetson-Orintm-Nano-Developer-Kit-p-5617.html
[wsorin]: https://www.waveshare.com/jetson-orin-nano-super-developer-kit.htm
