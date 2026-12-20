"""Send confirmed violations to the backend without blocking the video loop."""

import base64
import queue
import threading
import time
from datetime import timezone

import cv2
import requests


def encode_snapshot(image, max_width=640, quality=50):
    """Downscale and JPEG-encode a snapshot as base64. Returns None on failure."""
    height, width = image.shape[:2]
    if width > max_width:
        scale = max_width / width
        image = cv2.resize(image, (int(width * scale), int(height * scale)))
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return None
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def build_payload(worker_id, camera_id, violation_type, confidence, image_b64, detected_at):
    """JSON body of POST /api/Violations. A naive ``detected_at`` is local time."""
    return {
        "workerId": worker_id,
        "cameraId": camera_id,
        "violationType": violation_type,
        "evidenceImageUrl": f"data:image/jpeg;base64,{image_b64}",
        "confidenceScore": int(confidence * 100),
        "detectedAt": detected_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z"),
    }


class BackendClient:
    """Queue plus one worker thread. Disabled when URL or token is missing."""

    def __init__(self, url="", token="", maxsize=200, attempts=3):
        self.url = url
        self.token = token
        self.attempts = attempts
        self.enabled = bool(url and token)
        self._queue = queue.Queue(maxsize=maxsize)
        self._thread = None
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        else:
            print("Backend disabled (api_url or api_token empty); saving locally only")

    def submit(self, payload):
        if not self.enabled:
            return False
        try:
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            print("API queue full, violation dropped")
            return False

    def _run(self):
        while True:
            payload = self._queue.get()
            if payload is None:
                return
            try:
                self._post(payload)
            except Exception as error:  # keep the sender alive
                print(f"API error: {error}")

    def _post(self, payload):
        headers = {"accept": "*/*", "Authorization": f"Bearer {self.token}"}
        for attempt in range(1, self.attempts + 1):
            try:
                response = requests.post(self.url, json=payload, headers=headers, timeout=15)
                print(f"API {response.status_code} [{payload['violationType']}] "
                      f"{response.text[:80]}")
                return
            except requests.exceptions.Timeout:
                print(f"API timeout (attempt {attempt}/{self.attempts})")
            except requests.exceptions.ConnectionError:
                print(f"API connection error (attempt {attempt}/{self.attempts})")
                time.sleep(2)
        print(f"API unreachable, violation dropped [{payload['violationType']}]")

    def close(self, timeout=30):
        """Send what is queued, then stop. Call once, after all cameras stop."""
        if self._thread is None:
            return
        try:
            self._queue.put(None, timeout=timeout)
        except queue.Full:
            return
        self._thread.join(timeout=timeout)
