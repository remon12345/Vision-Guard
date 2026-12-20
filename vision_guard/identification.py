"""Worker identification from a scanner that types like a keyboard.

The scanner sends the worker's numeric ID followed by Enter. Keystrokes are
read from the focused OpenCV window.
"""

ENTER_KEYS = (10, 13)


class WorkerCheckIn:
    """Assign scanned IDs, first in first out, to new person tracks."""

    def __init__(self):
        self.pending = []
        self.assigned = {}  # tracker_id -> worker_id
        self._buffer = []

    def handle_key(self, key):
        """Consume one ``cv2.waitKey`` code."""
        if key in ENTER_KEYS:
            if self._buffer:
                worker_id = int("".join(self._buffer))
                self._buffer.clear()
                self.pending.append(worker_id)
                print(f"Scanned worker {worker_id}; waiting for a person to assign")
        elif ord("0") <= key <= ord("9"):
            self._buffer.append(chr(key))

    def lookup(self, track_id):
        """Return the worker for a track, assigning the next pending scan."""
        if track_id not in self.assigned and self.pending:
            self.assigned[track_id] = self.pending.pop(0)
            print(f"Worker {self.assigned[track_id]} checked in (track {track_id})")
        return self.assigned.get(track_id)
