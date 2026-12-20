import pytest

from vision_guard.rules import TemporalFilter, apply_nms, crop_person, spatial_verify

PERSON = [100, 100, 200, 300]  # height 200
HEAD_RULE = {"region": "top", "fraction": 0.5}
VEST_RULE = {"region": "middle", "fraction": 0.7}


def test_spatial_top_accepts_head_rejects_legs():
    assert spatial_verify([120, 100, 180, 140], PERSON, HEAD_RULE)
    assert not spatial_verify([120, 240, 180, 290], PERSON, HEAD_RULE)


def test_spatial_middle_band():
    assert spatial_verify([110, 150, 190, 250], PERSON, VEST_RULE)      # centre 0.5
    assert not spatial_verify([110, 100, 190, 110], PERSON, VEST_RULE)  # centre 0.05


def test_spatial_bottom_and_degenerate_person():
    assert spatial_verify([110, 260, 190, 300], PERSON, {"region": "bottom", "fraction": 0.3})
    assert not spatial_verify([0, 0, 1, 1], [0, 10, 5, 10], HEAD_RULE)


def test_crop_person_padding_and_clipping():
    np = pytest.importorskip("numpy")
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    crop, offset = crop_person(frame, [2, 2, 50, 50], padding=8)
    assert offset == (0, 0) and crop.shape[:2] == (58, 58)
    assert crop_person(frame, [60, 60, 60, 60], padding=0) == (None, None)


def test_nms_keeps_best_overlap_per_class_and_separates_classes():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    dets = [("A", 0.9, [0, 0, 10, 10]), ("A", 0.6, [1, 1, 10, 10]), ("B", 0.5, [0, 0, 10, 10])]
    kept = apply_nms(dets, 0.5)
    assert sorted((k[0], round(k[1], 1)) for k in kept) == [("A", 0.9), ("B", 0.5)]
    assert apply_nms([]) == []


def make_filter():
    return TemporalFilter(temporal_threshold=3, sustained_seconds=5, cooldown_seconds=5)


V = [("NO-Hardhat", 0.8, [0, 0, 1, 1])]


def feed(f, frames, start=0.0, step=0.1, track=1, violations=V):
    out = None
    for i in range(frames):
        out = f.update(track, violations, start + i * step)
    return out


def test_not_confirmed_before_threshold():
    confirmed, ready = feed(make_filter(), 2)
    assert confirmed == [] and ready == []


def test_confirmed_at_threshold_but_not_ready():
    confirmed, ready = feed(make_filter(), 3)
    assert len(confirmed) == 1 and ready == []


def test_ready_after_sustained_time():
    f = make_filter()
    feed(f, 3)                           # confirmed at t=0.2
    _, ready = f.update(1, V, 5.3)
    assert len(ready) == 1


def test_sent_violation_is_not_ready_again_until_it_clears():
    f = make_filter()
    feed(f, 3)
    _, ready = f.update(1, V, 5.3)
    f.mark_sent(1, ready[0][0])
    assert f.update(1, V, 6.0)[1] == []
    for t in (7, 8, 9):                  # counter falls by 2 per clear frame, reaching 0
        f.update(1, [], t)
    assert f.sent[1]["NO-Hardhat"] is False


def test_single_missed_frame_resets_the_sustained_timer():
    f = make_filter()
    feed(f, 4)                           # counter 4, confirmed
    f.update(1, [], 1.0)                 # counter 2 -> below threshold -> timer reset
    assert f.confirmed_since[1]["NO-Hardhat"] is None
    _, ready = f.update(1, V, 9.0)       # counter 3, confirmed again, new timer
    assert ready == []


def test_cooldown_per_track():
    f = make_filter()
    assert f.acquire_send_slot(1, 100.0)
    assert not f.acquire_send_slot(1, 103.0)
    assert f.acquire_send_slot(2, 103.0)
    assert f.acquire_send_slot(1, 105.5)


def test_prune_removes_lost_tracks():
    f = make_filter()
    feed(f, 3, track=1)
    feed(f, 3, track=2)
    f.prune({2})
    assert 1 not in f.counts and 2 in f.counts
