"""The recorder and the loader on synthetic files. No camera is necessary."""

import json
import sys

import numpy as np
import pytest

from stereotrail import cli, metrics, recording, se3
from stereotrail.sequence import Sequence

pytest.importorskip("cv2")

WIDTH, HEIGHT, FOCAL, BASELINE = 640, 240, 350.0, 0.5


def calibration(distortion=0.0, size=(WIDTH, HEIGHT)):
    k = np.array([[FOCAL, 0, 319.5], [0, FOCAL, 119.5], [0, 0, 1]])
    d = np.zeros(14)
    d[0] = distortion
    return recording.Calibration(size, k, d, k, d, np.eye(3), np.array([-BASELINE, 0, 0]))


def events(frames, rate=20.0, right_offset=1e-5):
    for n, (left, right) in enumerate(frames):
        t = 100.0 + n / rate
        yield "left", t, left
        yield "gyro", t + 0.001, (0.0, 0.1, 0.0)
        yield "right", t + right_offset, right


def write(path, frames, seconds=1e9, delay=0.0, **kwargs):
    writer = recording.Writer(path, calibration(), 20.0, {"imu": "test"})
    summary = recording.record(events(frames, **kwargs), writer, seconds, delay, say=str)
    writer.close()
    return summary


def test_rectification_keeps_an_aligned_pair_and_its_model():
    rectify = recording.Rectifier(calibration())
    assert rectify.camera.baseline == pytest.approx(BASELINE)
    assert rectify.camera.fx == pytest.approx(FOCAL, rel=1e-3)
    image = np.random.default_rng(0).integers(0, 255, (HEIGHT, WIDTH), np.uint8)
    left, right = rectify(image, image)
    np.testing.assert_array_equal(left, right)
    assert np.abs(left[5:-5, 5:-5].astype(int) - image[5:-5, 5:-5]).mean() < 1


def test_rectified_rows_agree_for_a_rotated_and_distorted_pair():
    cv2 = pytest.importorskip("cv2")
    c = calibration(distortion=-0.1)
    c.R = se3.exp(np.array([0, 0, 0, 0.02, -0.01, 0.015]))[:3, :3]
    rectify = recording.Rectifier(c)
    point = np.array([[0.4, -0.2, 3.0]])
    rows = []
    for k, d, r, p, x in (
        (c.left_K, c.left_distortion, "R1", "P1", point),
        (c.right_K, c.right_distortion, "R2", "P2", point @ c.R.T + c.t),
    ):
        raw = cv2.projectPoints(x, np.zeros(3), np.zeros(3), k, d)[0]
        flat = cv2.undistortPoints(raw, k, d, R=rectify.matrices[r], P=rectify.matrices[p])
        rows.append(flat[0, 0, 1])
    assert rows[0] == pytest.approx(rows[1], abs=0.05)


def test_swapped_cameras_are_an_error():
    c = calibration()
    c.t = -c.t
    with pytest.raises(ValueError, match="swapped"):
        recording.Rectifier(c)


def test_pairer_drops_a_frame_without_partner():
    pairer = recording.Pairer(0.01)
    assert pairer.add("left", 1.0, "a") is None
    assert pairer.add("right", 1.05, "b") is None  # the right frame of 1.0 is lost
    assert pairer.add("left", 1.0501, "c") == (1.0501, "c", 1.05, "b")


def test_record_applies_the_delay_the_length_and_counts_missed_pairs(tmp_path):
    blank = np.full((HEIGHT, WIDTH), 90, np.uint8)
    all_events = [e for e in events([(blank, blank)] * 40) if not (e[0] == "right" and
                  abs(e[1] - 101.0) < 0.001)]  # lose one right frame at 1.0 s
    writer = recording.Writer(tmp_path / "r", calibration(), 20.0)
    summary = recording.record(all_events, writer, seconds=1.0, delay=0.5, say=str)
    writer.close()
    assert (summary.frames, summary.missed) == (20, 1)
    assert summary.imu_samples == 21
    assert len(list((tmp_path / "r" / "right").iterdir())) == 20
    assert len((tmp_path / "r" / "times.csv").read_text().splitlines()) == 21


def test_the_writer_does_not_overwrite(tmp_path):
    blank = np.zeros((HEIGHT, WIDTH), np.uint8)
    write(tmp_path / "r", [(blank, blank)])
    with pytest.raises(FileExistsError):
        recording.Writer(tmp_path / "r", calibration(), 20.0)


def test_a_recording_loads_and_the_runner_reports_the_end_error(
    pairs, tmp_path, monkeypatch, capsys
):
    _, _, rendered = pairs
    gray = [
        (np.round(left @ [0.299, 0.587, 0.114]).astype(np.uint8), np.asarray(right, np.uint8))
        for left, right, _ in rendered
    ]
    loop = gray + gray[::-1]  # forward and back: the end is the start
    folder = tmp_path / "r"
    write(folder, loop)
    drive = Sequence(folder)
    assert drive.poses is None
    assert len(drive) == 4
    assert drive.images(0)[0].shape == (HEIGHT, WIDTH)
    stored = json.loads((folder / "calibration.json").read_text())
    assert stored["device"] == {"imu": "test"}
    assert (folder / "imu.csv").read_text().startswith("t,sensor,x,y,z\n")

    out = tmp_path / "run.npz"
    monkeypatch.setattr(sys, "argv", ["stereotrail", "--data", str(folder), "run",
                                      "--out", str(out)])
    cli.main()
    assert "end error" in capsys.readouterr().out
    distance, angle, length = metrics.end_error(np.load(out)["poses"])
    assert length > 1.0  # one step forward and one back
    assert distance < 0.1
    assert np.degrees(angle) < 0.5


def test_depthai_calibration_is_read_in_metres():
    dai = pytest.importorskip("depthai")
    from stereotrail import oak

    handler = dai.CalibrationHandler()
    left, right = dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C
    k = [[430.0, 0, 320], [0, 430.0, 240], [0, 0, 1]]
    for socket in (left, right):
        handler.setCameraIntrinsics(socket, k, 640, 480)
        handler.setDistortionCoefficients(socket, [0.0] * 14)
        handler.setCameraType(socket, dai.CameraModel.Perspective)
    handler.setCameraExtrinsics(left, right, np.eye(3).tolist(), [-7.5, 0, 0], [-7.5, 0, 0])
    found = oak.read_calibration(handler)
    np.testing.assert_allclose(found.t, [-0.075, 0, 0])
    assert recording.Rectifier(found).camera.baseline == pytest.approx(0.075)
