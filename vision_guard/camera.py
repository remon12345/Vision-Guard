"""Frame sources: live webcam (threaded, reconnecting) and video files."""

import threading
import time
from pathlib import Path

import cv2


class LiveReader:
    """Keep only the newest frame of a live source and reconnect on failure."""

    finished = False  # a live source never ends on its own

    def __init__(self, source, name="Camera", max_failures=10, retry_delay=2.0):
        self.source = source
        self.name = name
        self.max_failures = max_failures
        self.retry_delay = retry_delay
        self._lock = threading.Lock()
        self._frame = None
        self._stop = threading.Event()
        self._cap = self._open()
        if not self._cap.isOpened():
            self._cap.release()
            raise RuntimeError(f"[{name}] cannot open the video source")
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _update(self):
        failures = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if ok and frame is not None:
                failures = 0
                with self._lock:
                    self._frame = frame
                continue

            failures += 1
            if failures >= self.max_failures:
                print(f"[{self.name}] no frames, reconnecting")
                # Do not keep processing a stale picture while disconnected.
                with self._lock:
                    self._frame = None
                self._cap.release()
                self._stop.wait(self.retry_delay)
                self._cap = self._open()
                failures = 0
            else:
                time.sleep(0.2)

    def read(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def release(self):
        self._stop.set()
        self._thread.join(timeout=2)
        if not self._thread.is_alive():
            self._cap.release()


class FileReader:
    """Read every frame of a video file, then report ``finished``."""

    def __init__(self, path):
        self.finished = False
        self._cap = cv2.VideoCapture(str(path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video file: {path}")

    def read(self):
        ok, frame = self._cap.read()
        if not ok:
            self.finished = True
            return None
        return frame

    def release(self):
        self._cap.release()


def open_source(source, name="Camera"):
    """Open a webcam index or an existing local video file."""
    text = str(source)
    if text.isdigit():
        return LiveReader(int(text), name)
    if Path(text).is_file():
        return FileReader(text)
    raise ValueError("Source must be a webcam index or an existing local video file")
