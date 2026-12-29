# Record a closed loop with the OAK-D Lite

The camera starts and ends at the same position. The true end error is then zero. The distance that
stereotrail calculates between the first pose and the last pose is the error of the odometry.

**Status:** the tests use synthetic files. Nobody ran the recorder with the camera.

## Caution: private content

Do not record faces, papers, screens, photographs, mail or a view from a window that shows where you
live. Remove these items or turn them away before you record. A recording stays on your computer.
`data/` is in `.gitignore`: do not use `git add -f` on it and do not copy images into `docs/`.

## Prepare

1. Put all lamps on. The exposure is short (5 ms), so a dim room gives dark images.
2. Keep objects with texture in view at 0.5 to 5 m: books without private titles, furniture, rugs.
3. Make a start position on a table. Tape two books in a corner shape, so that the camera can only
   go back in one position and one direction.
4. Connect the camera with a long USB cable, or carry the laptop.

## Record

```sh
cd /home/archriso/software/github/stereotrail
uv run --extra oak stereotrail record --out data/loop1 --seconds 90
```

1. Put the camera against the two books before the 5 s delay ends. Do not touch it.
2. When the program shows `RECORDING`, wait 3 s.
3. Lift the camera and walk one loop through the room. Point it forward and keep it level.
4. Move slowly: less than 0.5 m/s, and turn less than 30 degrees each second.
5. When the program shows `10 s left`, put the camera against the books again. Do not touch it.

Do not do these things:

- Do not point at a blank wall, a mirror, a window or a lamp.
- Do not let people or animals move in the view.
- Do not cover a lens with your fingers.
- Do not turn quickly on one spot.

## Measure the end error

```sh
uv run stereotrail --data data/loop1 run --out out/loop1.npz
```

The first line after the note is the result with bundle adjustment. The second line is the result
without later corrections. Each line shows the end distance, its percentage of the estimated path,
and the end angle. The runner does not use loop closure, because that would use the answer.

- The path length is an estimate. Compare it with the distance that you walked.
- If the output shows lost frames, or many missed pairs, record again.
- Measure how accurately the camera goes back into the corner, for example with a ruler. An error
  below that value has no meaning.
- Record three loops. One loop does not show the spread.

A small end error does not show that the full path is correct: errors can cancel in a loop.

## What a recording holds

`src/stereotrail/recording.py` tells the layout: rectified images, `times.csv`, `imu.csv` (if the
camera has an IMU), and `calibration.json` with the factory values. The odometry does not use the
IMU now.
