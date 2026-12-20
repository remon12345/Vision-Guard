"""Settings loaded from a YAML file, with ${ENV_VAR} expansion for secrets."""

import os
import re
from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

_ENV_PATTERN = re.compile(r"\$\{(\w+)\}")


@dataclass
class Camera:
    id: int
    source: str
    name: str = "Camera"


@dataclass
class Settings:
    """Defaults match the values used in the project notebooks."""

    person_weights: str = "models/best.pt"
    ppe_weights: str = "models/best.pt"

    person_conf: float = 0.50
    ppe_conf: float = 0.45
    person_imgsz: int = 640
    ppe_imgsz: int = 320
    nms_iou: float = 0.50

    frame_skip: int = 2
    crop_padding: int = 8
    max_crop_size: tuple = (416, 416)
    min_crop_size: tuple = (30, 30)

    temporal_threshold: int = 8
    sustained_seconds: float = 5
    cooldown_seconds: float = 5
    spatial_rules: dict = field(default_factory=lambda: {
        "NO-Hardhat": {"region": "top", "fraction": 0.50},
        "NO-Mask": {"region": "top", "fraction": 0.55},
        "NO-Safety Vest": {"region": "middle", "fraction": 0.70},
    })

    # "static": every violation uses default_worker_id.
    # "scan": a person is checked for PPE only after a scanned ID is assigned.
    identification_mode: str = "static"
    default_worker_id: int = 1

    api_url: str = field(default_factory=lambda: os.environ.get("VG_API_URL", ""))
    api_token: str = field(default_factory=lambda: os.environ.get("VG_API_TOKEN", ""))
    save_dir: str = "violations"
    cameras: list = field(default_factory=lambda: [Camera(1, "0", "Webcam")])


def _expand(value):
    """Recursively replace ${VAR} with the environment value (empty if unset)."""
    if isinstance(value, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), ""), value)
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return value


def load_settings(path=None) -> Settings:
    """Read a YAML config. Unknown keys raise so that typos are not ignored."""
    if path is None:
        return Settings()

    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    data = _expand(raw)

    unknown = set(data) - {f.name for f in fields(Settings)}
    if unknown:
        raise ValueError(f"Unknown setting(s) in {path}: {sorted(unknown)}")

    if "cameras" in data:
        data["cameras"] = [Camera(**camera) for camera in data["cameras"]]
    for key in ("max_crop_size", "min_crop_size"):
        if key in data:
            data[key] = tuple(data[key])

    settings = Settings(**data)
    if settings.identification_mode not in ("static", "scan"):
        raise ValueError("identification_mode must be 'static' or 'scan'")
    if len(settings.cameras) != 1:
        raise ValueError("Exactly one input source must be configured")
    return settings
