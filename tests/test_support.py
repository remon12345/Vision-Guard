from datetime import datetime, timezone

import pytest

from vision_guard.backend import BackendClient, build_payload
from vision_guard.config import load_settings
from vision_guard.identification import WorkerCheckIn


def feed_digits(check_in, text):
    for ch in text:
        check_in.handle_key(ord(ch))
    check_in.handle_key(13)


def test_checkin_assigns_scans_in_order():
    c = WorkerCheckIn()
    feed_digits(c, "12")
    feed_digits(c, "7")
    assert c.lookup(5) == 12
    assert c.lookup(6) == 7
    assert c.lookup(5) == 12          # stable on re-entry
    assert c.lookup(9) is None        # nobody pending


def test_checkin_ignores_non_digits_and_empty_enter():
    c = WorkerCheckIn()
    c.handle_key(13)
    c.handle_key(ord("a"))
    c.handle_key(255)
    assert c.pending == []


def test_payload_format():
    when = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    p = build_payload(3, 2, "NO-Mask", 0.876, "QUJD", when)
    assert p == {
        "workerId": 3, "cameraId": 2, "violationType": "NO-Mask",
        "evidenceImageUrl": "data:image/jpeg;base64,QUJD",
        "confidenceScore": 87, "detectedAt": "2026-01-02T03:04:05.000Z",
    }


def test_backend_disabled_without_credentials():
    client = BackendClient("", "")
    assert not client.enabled and client.submit({}) is False
    client.close()


def test_config_defaults_and_env_expansion(tmp_path, monkeypatch):
    assert load_settings().temporal_threshold == 8
    monkeypatch.setenv("VG_API_TOKEN", "dummy-value")
    f = tmp_path / "c.yaml"
    f.write_text("api_token: ${VG_API_TOKEN}\nidentification_mode: scan\n"
                 "cameras:\n  - {id: 4, source: '0', name: A}\n")
    s = load_settings(f)
    assert s.api_token == "dummy-value" and s.cameras[0].id == 4 and s.identification_mode == "scan"


def test_config_rejects_unknown_keys_and_bad_mode(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("temporal_treshold: 3\n")
    with pytest.raises(ValueError):
        load_settings(f)
    f.write_text("identification_mode: qr\n")
    with pytest.raises(ValueError):
        load_settings(f)


def test_shipped_configs_load(monkeypatch):
    from pathlib import Path
    for name in ("default.yaml",):
        assert load_settings(Path(__file__).parent.parent / "config" / name).cameras


def test_inspect_weights_reports_and_detects_identical_files(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "inspect_weights", str(__import__("pathlib").Path(__file__).parent.parent / "scripts" / "inspect_weights.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    ckpt = {"date": "2026-01-02T03:04:05", "version": "8.4.10", "epoch": -1,
            "train_args": {"data": "x/data.yaml", "epochs": 100, "imgsz": 640},
            "train_metrics": {"metrics/mAP50(B)": 0.7071, "fitness": 0.5}, "model": None}
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    torch.save(ckpt, a)
    b.write_bytes(a.read_bytes())

    info = module.describe(a)
    assert info["train_epochs"] == 100 and info["metrics/mAP50(B)"] == 0.7071
    assert info["saved_at"] == "2026-01-02T03:04:05" and "fitness" not in info

    module.main([str(a), str(b)])
    assert "Identical files" in capsys.readouterr().out


def test_video_file_reader_reads_all_frames_then_finishes(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from vision_guard.camera import FileReader, open_source

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for value in range(5):
        writer.write(np.full((48, 64, 3), value * 40, dtype=np.uint8))
    writer.release()

    reader = open_source(str(path))
    assert isinstance(reader, FileReader)
    frames = 0
    while reader.read() is not None:
        frames += 1
    assert frames == 5 and reader.finished
    reader.release()
    with pytest.raises(RuntimeError):
        FileReader(tmp_path / "missing.avi")


def test_rejects_nonlocal_source():
    pytest.importorskip("cv2")
    from vision_guard.camera import open_source
    with pytest.raises(ValueError):
        open_source("https://example.com/stream")


def test_rejects_multiple_sources(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("cameras:\n  - {id: 1, source: '0'}\n  - {id: 2, source: '1'}\n")
    with pytest.raises(ValueError):
        load_settings(path)
