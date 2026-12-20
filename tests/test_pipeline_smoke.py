"""End-to-end smoke test of CameraPipeline with stub models (no weights needed)."""
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")

from vision_guard.config import Camera, Settings
from vision_guard.pipeline import CameraPipeline


class T:  # tensor-like wrapper: x[0] -> object with tolist()/float()
    def __init__(self, v): self.v = v
    def __getitem__(self, i): return self
    def tolist(self): return self.v
    def __float__(self): return float(self.v)
    def __int__(self): return int(self.v)


def box(cls=None, conf=None, xyxy=None, id_=None):
    return SimpleNamespace(cls=T(cls), conf=T(conf), xyxy=T(xyxy), id=None if id_ is None else T(id_))


class PersonModel:
    names = {5: "Person"}
    def track(self, frame, **kw):
        return [SimpleNamespace(boxes=[box(xyxy=[50, 20, 150, 220], id_=1)])]


class PPEModel:
    names = {2: "NO-Hardhat"}
    def __call__(self, crop, **kw):  # a "no hardhat" box near the top of the person crop
        return [SimpleNamespace(boxes=[box(cls=2, conf=0.9, xyxy=[30, 5, 80, 40])])]


class Backend:
    def __init__(self): self.sent = []
    def submit(self, payload): self.sent.append(payload)


def test_violation_flows_to_snapshot_and_backend(tmp_path):
    settings = Settings(save_dir=str(tmp_path), temporal_threshold=3, sustained_seconds=1,
                        cooldown_seconds=5, spatial_rules={"NO-Hardhat": {"region": "top", "fraction": 0.5}})
    backend = Backend()
    pipe = CameraPipeline(settings, Camera(7, "0", "T"), PersonModel(), PPEModel(), backend)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    start = datetime(2026, 1, 1, 12, 0, 0)
    for i in range(8):
        out = pipe.process_frame(frame, start + timedelta(seconds=i * 0.4))
    assert out.shape == frame.shape
    assert len(backend.sent) == 1
    assert backend.sent[0]["violationType"] == "NO-Hardhat" and backend.sent[0]["cameraId"] == 7
    assert len(list(tmp_path.glob("cam7_worker1_track1_*.jpg"))) == 1


def test_scan_mode_blocks_until_checked_in(tmp_path):
    settings = Settings(save_dir=str(tmp_path), identification_mode="scan", temporal_threshold=1,
                        sustained_seconds=0, spatial_rules={"NO-Hardhat": {"region": "top", "fraction": 0.5}})
    backend = Backend()
    pipe = CameraPipeline(settings, Camera(1, "0", "T"), PersonModel(), PPEModel(), backend)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    now = datetime(2026, 1, 1)
    pipe.process_frame(frame, now)
    pipe.process_frame(frame, now + timedelta(seconds=1))
    assert backend.sent == []                       # nobody scanned yet
    for ch in "42":
        pipe.check_in.handle_key(ord(ch))
    pipe.check_in.handle_key(13)
    for i in range(3):
        pipe.process_frame(frame, now + timedelta(seconds=10 + i))
    assert backend.sent and backend.sent[0]["workerId"] == 42
