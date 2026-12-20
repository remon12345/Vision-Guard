"""Violation rule engine: cropping, spatial verification and temporal filtering.

This module has no model or camera dependency, so it can be unit tested alone.
"""

from collections import defaultdict

PPE_OK_CLASSES = {"Hardhat", "Mask", "Safety Vest"}


def crop_person(frame, xyxy, padding=8):
    """Return the padded person crop and its (x, y) offset, or (None, None)."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = map(int, xyxy)
    x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
    x2, y2 = min(width, x2 + padding), min(height, y2 + padding)

    if x2 <= x1 or y2 <= y1:
        return None, None
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None, None
    return crop, (x1, y1)


def spatial_verify(box_xyxy, person_xyxy, rule):
    """Check that a detection sits where that item belongs on a person.

    The test uses the vertical centre of the box relative to the person height:
    ``top`` keeps the upper ``fraction``, ``bottom`` the lower ``fraction`` and
    ``middle`` a band of height ``fraction`` centred on the body.
    """
    _, person_top, _, person_bottom = map(int, person_xyxy)
    person_height = person_bottom - person_top
    if person_height <= 0:
        return False

    _, box_top, _, box_bottom = map(int, box_xyxy)
    centre = ((box_top + box_bottom) / 2 - person_top) / person_height

    region, fraction = rule["region"], rule["fraction"]
    if region == "top":
        return centre < fraction
    if region == "bottom":
        return centre > (1 - fraction)
    return (0.5 - fraction / 2) < centre < (0.5 + fraction / 2)


def apply_nms(detections, iou_threshold=0.5):
    """Class-wise non-maximum suppression over (class_name, conf, box) tuples."""
    if not detections:
        return []

    import torch
    from torchvision.ops import nms

    by_class = {}
    for class_name, conf, box in detections:
        by_class.setdefault(class_name, []).append((conf, box))

    kept = []
    for class_name, items in by_class.items():
        confs = torch.tensor([item[0] for item in items])
        boxes = torch.tensor([item[1] for item in items])
        for index in nms(boxes.float(), confs.float(), iou_threshold):
            kept.append((class_name, float(confs[index]), boxes[index].tolist()))
    return kept


class TemporalFilter:
    """Per-track, per-violation state that suppresses one-off detections.

    1. A counter rises by 1 on each processed frame with the violation and
       falls by 2 (not below 0) on each processed frame without it.
    2. A violation is *confirmed* when it is seen in the current frame and its
       counter is at least ``temporal_threshold``.
    3. It is *ready* after staying confirmed for ``sustained_seconds``. Any
       frame where it is not confirmed restarts that timer.
    4. Each track sends at most once per ``cooldown_seconds``.
    """

    def __init__(self, temporal_threshold=8, sustained_seconds=5, cooldown_seconds=5):
        self.temporal_threshold = temporal_threshold
        self.sustained_seconds = sustained_seconds
        self.cooldown_seconds = cooldown_seconds
        self.counts = defaultdict(lambda: defaultdict(int))
        self.confirmed_since = defaultdict(lambda: defaultdict(lambda: None))
        self.sent = defaultdict(lambda: defaultdict(bool))
        self.last_sent = defaultdict(float)

    def update(self, track_id, violations, now):
        """Feed one frame. ``violations`` are (name, conf, box); ``now`` is seconds.

        Returns ``(confirmed, ready)``, both lists of the same tuples.
        """
        detected = {violation[0] for violation in violations}
        for name in detected:
            self.counts[track_id][name] += 1
        for name in list(self.counts[track_id]):
            if name not in detected:
                self.counts[track_id][name] = max(0, self.counts[track_id][name] - 2)

        confirmed = [v for v in violations
                     if self.counts[track_id][v[0]] >= self.temporal_threshold]
        confirmed_names = {v[0] for v in confirmed}

        for name in confirmed_names:
            if self.confirmed_since[track_id][name] is None:
                self.confirmed_since[track_id][name] = now
        for name in list(self.confirmed_since[track_id]):
            if name not in confirmed_names:
                self.confirmed_since[track_id][name] = None
                self.sent[track_id][name] = False

        ready = [
            v for v in confirmed
            if now - self.confirmed_since[track_id][v[0]] >= self.sustained_seconds
            and not self.sent[track_id][v[0]]
        ]
        return confirmed, ready

    def acquire_send_slot(self, track_id, now):
        """Return True and start the cooldown if this track may send now."""
        if now - self.last_sent[track_id] <= self.cooldown_seconds:
            return False
        self.last_sent[track_id] = now
        return True

    def mark_sent(self, track_id, name):
        self.sent[track_id][name] = True

    def prune(self, active_ids):
        """Drop state for tracks that are no longer visible."""
        for track_id in list(self.counts):
            if track_id not in active_ids:
                del self.counts[track_id]
                self.confirmed_since.pop(track_id, None)
                self.sent.pop(track_id, None)
                self.last_sent.pop(track_id, None)
