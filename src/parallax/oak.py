"""OAK-D Lite through depthai 3 (the `oak` extra): the two mono cameras and the IMU.

depthai is imported when a camera opens, so the rest of the package works without it.
All times come from the clock of the camera.
"""

import time

import numpy as np

from .recording import Calibration

SIZE = (640, 480)  # full image of the OV7251 sensor
IMU_HZ = 200
SILENCE = 5.0  # [s] without a frame before the recording stops


def read_calibration(handler, size: tuple[int, int] = SIZE) -> Calibration:
    """The pair from a depthai CalibrationHandler. CAM_B is left, CAM_C is right."""
    import depthai as dai

    left, right = dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C
    values = {}
    for name, socket in (("left", left), ("right", right)):
        if handler.getDistortionModel(socket) != dai.CameraModel.Perspective:
            raise NotImplementedError("only the perspective lens model works")
        values[f"{name}_K"] = np.array(handler.getCameraIntrinsics(socket, *size), float)
        distortion = list(handler.getDistortionCoefficients(socket))[:14]
        values[f"{name}_distortion"] = np.array(distortion, float)
    extrinsics = np.array(handler.getCameraExtrinsics(left, right), float)
    # depthai gives centimetres.
    return Calibration(size=size, R=extrinsics[:3, :3], t=extrinsics[:3, 3] / 100, **values)


class Oak:
    """Open the camera. `events()` gives the events that `recording.record` reads."""

    def __init__(self, fps: float, exposure_us: int = 5000, iso: int = 800):
        try:
            import depthai as dai
        except ImportError as error:
            raise ImportError("the recorder needs depthai: uv sync --extra oak") from error
        self.dai = dai
        self.pipeline = dai.Pipeline()
        self.queues = {}
        for side, socket in (("left", "CAM_B"), ("right", "CAM_C")):
            camera = self.pipeline.create(dai.node.Camera).build(
                getattr(dai.CameraBoardSocket, socket)
            )
            if exposure_us:
                camera.initialControl.setManualExposure(int(exposure_us), int(iso))
            # The raw image: the host does the rectification with the factory values.
            output = camera.requestOutput(
                SIZE, dai.ImgFrame.Type.GRAY8, fps=float(fps), enableUndistortion=False
            )
            self.queues[side] = output.createOutputQueue(maxSize=30, blocking=False)

        device = self.pipeline.getDefaultDevice()
        handler = device.readCalibration()
        self.calibration = read_calibration(handler)
        imu_name = device.getConnectedIMU()
        self.info = {"imu": imu_name, "factory": handler.eepromToJson(),
                     "exposure_us": exposure_us, "iso": iso}
        self.imu_queue = None
        if imu_name and imu_name.upper() != "NONE":
            imu = self.pipeline.create(dai.node.IMU)
            imu.enableIMUSensor(
                [dai.IMUSensor.ACCELEROMETER_RAW, dai.IMUSensor.GYROSCOPE_RAW], IMU_HZ
            )
            imu.setBatchReportThreshold(1)
            imu.setMaxBatchReports(10)
            self.imu_queue = imu.out.createOutputQueue(maxSize=200, blocking=False)
            try:
                matrix = handler.getImuToCameraExtrinsics(dai.CameraBoardSocket.CAM_B)
                self.info["imu_to_left_cm"] = matrix
            except RuntimeError:
                self.info["imu_to_left_cm"] = None
        self.pipeline.start()

    def events(self):
        middle = self.dai.CameraExposureOffset.MIDDLE
        seen = {"imu": None}
        heard = time.monotonic()
        while True:
            idle = True
            for side, queue in self.queues.items():
                for frame in queue.tryGetAll():
                    idle, heard = False, time.monotonic()
                    stamp = frame.getTimestampDevice(middle).total_seconds()
                    yield side, stamp, np.asarray(frame.getCvFrame())
            for message in self.imu_queue.tryGetAll() if self.imu_queue else ():
                for packet in message.packets:
                    for kind, report in (("accel", packet.acceleroMeter),
                                         ("gyro", packet.gyroscope)):
                        stamp = report.getTimestampDevice().total_seconds()
                        if stamp != seen.get(kind):
                            seen[kind] = stamp
                            yield kind, stamp, (report.x, report.y, report.z)
            if idle:
                if time.monotonic() - heard > SILENCE:
                    raise RuntimeError("no frame from the camera: check the USB cable")
                time.sleep(0.002)

    def close(self) -> None:
        self.pipeline.stop()
