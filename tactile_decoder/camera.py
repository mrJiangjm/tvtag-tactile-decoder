"""Linux GelSight camera discovery and original Mini crop/resize."""

from pathlib import Path

import cv2


def list_cameras():
    cameras = []
    for entry in sorted(Path("/sys/class/video4linux").glob("video*")):
        name_file = entry / "name"
        if name_file.exists():
            cameras.append((int(entry.name[5:]), name_file.read_text().strip()))
    return cameras


def resize_crop_mini(frame):
    h, w = frame.shape[:2]
    bx, by = int(h / 7), int(w / 7)
    return cv2.resize(frame[bx + 2 : h - bx, by : w - by], (320, 240))


class Camera:
    def __init__(self, index=None, name="GelSight"):
        cameras = list_cameras()
        candidates = (
            [index] if index is not None else [i for i, n in cameras if name.lower() in n.lower()]
        )
        self.capture = None
        for candidate in candidates:
            cap = cv2.VideoCapture(candidate, cv2.CAP_V4L2)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok and frame is not None:
                    self.capture = cap
                    self.index = candidate
                    break
            cap.release()
        if self.capture is None:
            raise RuntimeError(
                "Cannot open GelSight camera. Connect the device, run --list-cameras, then select --camera INDEX."
            )
        # Flush startup frames, as in the original acquisition code.
        try:
            for _ in range(10):
                self.read()
        except Exception:
            self.close()
            raise

    def read(self):
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError(
                "Camera read failed; check the USB connection and whether another application is using it"
            )
        return resize_crop_mini(frame)

    def close(self):
        if self.capture is not None:
            self.capture.release()
