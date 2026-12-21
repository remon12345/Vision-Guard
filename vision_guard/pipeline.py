"""Two-stage pipeline: track people, then detect PPE inside each person crop."""

import threading
import time
from datetime import datetime
from pathlib import Path

import cv2

from . import drawing
from .backend import build_payload, encode_snapshot
from .camera import open_source
from .identification import WorkerCheckIn
from .rules import PPE_OK_CLASSES, TemporalFilter, apply_nms, crop_person, spatial_verify


def load_models(settings):
    """Load one person model and one PPE model and check the class names.

    Each camera needs its own pair: Ultralytics keeps tracker state inside the
    model object, so sharing it would mix track IDs between cameras.
    """
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("Vision Guard requires an NVIDIA CUDA GPU; CPU fallback is disabled")

    for path in (settings.person_weights, settings.ppe_weights):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Model weights not found: {path} (see models/README.md)")

    person_model = YOLO(settings.person_weights)
    ppe_model = YOLO(settings.ppe_weights)

    if "Person" not in person_model.names.values():
        raise ValueError("The person model has no 'Person' class")
    missing = set(settings.spatial_rules) - set(ppe_model.names.values())
    if missing:
        raise ValueError(f"The PPE model lacks these classes: {sorted(missing)}")
    return person_model, ppe_model


class CameraPipeline:
    """All per-camera state: models, temporal filter and check-ins."""

    def __init__(self, settings, camera, person_model, ppe_model, backend):
        self.settings = settings
        self.camera = camera
        self.person_model = person_model
        self.ppe_model = ppe_model
        self.backend = backend
        self.person_class = next(
            index for index, name in person_model.names.items() if name == "Person")
        self.filter = TemporalFilter(
            settings.temporal_threshold,
            settings.sustained_seconds,
            settings.cooldown_seconds,
        )
        self.check_in = WorkerCheckIn() if settings.identification_mode == "scan" else None

    # ── detection ────────────────────────────────────────────────────────
    def detect_ppe(self, frame, person_xyxy):
        """Return (violations, worn_items) in frame coordinates, or None."""
        settings = self.settings
        crop, offset = crop_person(frame, person_xyxy, settings.crop_padding)
        if crop is None:
            return None

        height, width = crop.shape[:2]
        min_width, min_height = settings.min_crop_size
        max_width, max_height = settings.max_crop_size
        if height < min_height or width < min_width:
            return None

        scale_x = scale_y = 1.0
        if height > max_height or width > max_width:
            scale = min(max_width / width, max_height / height)
            crop = cv2.resize(crop, (int(width * scale), int(height * scale)))
            scale_x, scale_y = width / crop.shape[1], height / crop.shape[0]

        result = self.ppe_model(
            crop, conf=settings.ppe_conf, imgsz=settings.ppe_imgsz,
            device=0, verbose=False)[0]

        violations, worn = [], []
        for detection in (result.boxes if result.boxes is not None else []):
            name = self.ppe_model.names[int(detection.cls[0])]
            conf = float(detection.conf[0])
            x1, y1, x2, y2 = detection.xyxy[0].tolist()
            frame_box = [
                x1 * scale_x + offset[0], y1 * scale_y + offset[1],
                x2 * scale_x + offset[0], y2 * scale_y + offset[1],
            ]
            if name in PPE_OK_CLASSES:
                worn.append((name, conf, frame_box))
            rule = settings.spatial_rules.get(name)
            if rule and spatial_verify(frame_box, person_xyxy, rule):
                violations.append((name, conf, frame_box))

        return apply_nms(violations, settings.nms_iou), apply_nms(worn, settings.nms_iou)

    # ── one processed frame ──────────────────────────────────────────────
    def process_frame(self, frame, now=None):
        """Detect, filter, draw and report. Returns the annotated frame."""
        now = now or datetime.now()
        display = frame.copy()

        results = self.person_model.track(
            frame, persist=True, classes=[self.person_class],
            conf=self.settings.person_conf, imgsz=self.settings.person_imgsz,
            device=0, verbose=False)[0]

        if results.boxes is None or len(results.boxes) == 0:
            drawing.text(display, f"No persons | {now:%H:%M:%S}",
                         (10, display.shape[0] - 12), drawing.WHITE)
            return display

        active_ids = set()
        for person in results.boxes:
            if person.id is None:
                continue
            track_id = int(person.id[0])
            active_ids.add(track_id)
            self._process_person(frame, display, track_id, person.xyxy[0].tolist(), now)

        self.filter.prune(active_ids)
        self._draw_status(display, len(active_ids), now)
        return display

    def _draw_status(self, display, person_count, now):
        """Temporal filter progress per track, plus a bottom status bar."""
        y = 30
        for track_id, counts in self.filter.counts.items():
            for name, count in counts.items():
                if count <= 0:
                    continue
                since = self.filter.confirmed_since[track_id][name]
                if count < self.filter.temporal_threshold:
                    state = f"{count}/{self.filter.temporal_threshold} frames [{name}]"
                elif since is None:
                    state = f"? [{name}]"
                elif self.filter.sent[track_id][name]:
                    state = f"SENT [{name}]"
                elif now.timestamp() - since < self.filter.sustained_seconds:
                    state = (f"{int(now.timestamp() - since)}s/"
                             f"{self.filter.sustained_seconds}s [{name}]")
                else:
                    state = f"READY [{name}]"
                drawing.text(display, f"Track {track_id}: {state}", (10, y),
                             drawing.YELLOW, background=drawing.BLACK)
                y += 25

        bar = f"[{self.camera.name}] Persons: {person_count} | {now:%H:%M:%S}"
        if self.check_in is not None:
            bar += (f" | Checked in: {len(self.check_in.assigned)}"
                    f" | Pending scans: {len(self.check_in.pending)}")
        drawing.text(display, bar, (10, display.shape[0] - 10),
                     drawing.WHITE, background=drawing.BLACK)

    def _process_person(self, frame, display, track_id, person_xyxy, now):
        drawing.box(display, person_xyxy, drawing.BLUE, f"ID:{track_id}")

        worker_id = self.settings.default_worker_id
        if self.check_in is not None:
            worker_id = self.check_in.lookup(track_id)
            below = (int(person_xyxy[0]) + 2, int(person_xyxy[3]) + 18)
            if worker_id is None:
                drawing.text(display, "NOT CHECKED IN - scan ID", below, drawing.RED)
                return  # no PPE checks until the person is identified
            drawing.text(display, f"Worker: {worker_id}", below, drawing.GREEN)

        try:
            detections = self.detect_ppe(frame, person_xyxy)
        except Exception as error:
            print(f"[{self.camera.name}] PPE detection error: {error}")
            return
        if detections is None:
            return
        violations, worn = detections

        for name, conf, xyxy in worn:
            drawing.box(display, xyxy, drawing.GREEN, f"OK {name} {conf:.0%}")

        seconds = now.timestamp()
        confirmed, ready = self.filter.update(track_id, violations, seconds)
        for name, _, xyxy in confirmed:
            elapsed = seconds - self.filter.confirmed_since[track_id][name]
            drawing.box(
                display, xyxy, drawing.RED,
                f"VIOLATION {name} [{int(elapsed)}s/{self.settings.sustained_seconds}s]",
                text_color=drawing.WHITE)

        if ready and self.filter.acquire_send_slot(track_id, seconds):
            self._report(display, track_id, worker_id, ready, now)

    def _report(self, display, track_id, worker_id, ready, now):
        """Save an evidence snapshot and queue one API call per violation type."""
        names = [violation[0] for violation in ready]
        snapshot = display.copy()
        stamp = f"{now:%Y-%m-%d_%H-%M-%S}"
        drawing.text(snapshot, f"VIOLATION: {', '.join(names)}", (10, 30), drawing.RED, 0.8)
        drawing.text(
            snapshot,
            f"Cam:{self.camera.id} Worker:{worker_id} Track:{track_id} {stamp}",
            (10, 60), drawing.RED, 0.6)

        path = Path(self.settings.save_dir) / (
            f"cam{self.camera.id}_worker{worker_id}_track{track_id}_{stamp}.jpg")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), snapshot):
            print(f"Failed to save snapshot: {path}")
            return
        print(f"[{self.camera.name}] VIOLATION {names} worker={worker_id} -> {path}")

        image_b64 = encode_snapshot(snapshot)
        if image_b64 is None:
            print("Failed to encode snapshot; not sent")
            return
        for name, conf, _ in ready:
            self.backend.submit(build_payload(
                worker_id, self.camera.id, name, conf, image_b64, now))
            self.filter.mark_sent(track_id, name)

    # ── video loop ───────────────────────────────────────────────────────
    def run(self, stop_event=None):
        """Process the camera until Q, window close, end of file or stop_event."""
        stop_event = stop_event or threading.Event()
        reader = open_source(self.camera.source, self.camera.name)
        window = f"Vision Guard - {self.camera.name} ({self.camera.id})"
        shown, frame_count, last_display = False, 0, None
        print(f"[{self.camera.name}] running; press Q in the video window to stop")
        try:
            while not stop_event.is_set():
                frame = reader.read()
                if frame is None:
                    if reader.finished:
                        break
                    time.sleep(0.03)
                else:
                    frame_count += 1
                    if frame_count % self.settings.frame_skip == 0:
                        try:
                            last_display = self.process_frame(frame)
                        except Exception as error:
                            print(f"[{self.camera.name}] frame error: {error}")
                    cv2.imshow(window, frame if last_display is None else last_display)
                    shown = True

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if self.check_in is not None:
                    self.check_in.handle_key(key)
                if shown and cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            reader.release()
            if shown:
                try:
                    cv2.destroyWindow(window)
                except cv2.error:
                    pass
