"""Print identifying information for one or more YOLO checkpoints.

Use it to decide which ``best.pt`` is which. Files with the same SHA-256 are the
same model. The checkpoint also records when it was saved and the training
arguments (dataset file, epochs, image size, ...).

Only run it on files you trust: loading a ``.pt`` file unpickles Python objects.
"""

import argparse
import hashlib
import time
from pathlib import Path


def sha256(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def describe(path):
    """Return a dict of facts about one checkpoint file."""
    import torch
    import ultralytics  # noqa: F401  (needed to unpickle the model classes)

    path = Path(path)
    info = {
        "file": str(path),
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "file_modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(path.stat().st_mtime)),
        "sha256": sha256(path),
    }
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        info["note"] = "not an Ultralytics checkpoint dictionary"
        return info

    info["saved_at"] = checkpoint.get("date")
    info["ultralytics_version"] = checkpoint.get("version")
    info["epoch"] = checkpoint.get("epoch")

    args = checkpoint.get("train_args") or {}
    for key in ("model", "data", "epochs", "imgsz", "batch", "name", "project"):
        if key in args:
            info[f"train_{key}"] = args[key]

    model = checkpoint.get("ema") or checkpoint.get("model")
    names = getattr(model, "names", None)
    if names:
        info["classes"] = list(names.values()) if isinstance(names, dict) else list(names)

    metrics = checkpoint.get("train_metrics") or {}
    for key, value in metrics.items():
        if "mAP" in key or "precision" in key or "recall" in key:
            info[key] = round(float(value), 4)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", nargs="+", help="one or more .pt files")
    args = parser.parse_args(argv)

    infos = []
    for path in args.weights:
        try:
            infos.append(describe(path))
        except Exception as error:
            print(f"\n{path}\n  cannot read: {error}")
            continue
        print()
        for key, value in infos[-1].items():
            print(f"{key:>22}: {value}")

    by_hash = {}
    for info in infos:
        by_hash.setdefault(info["sha256"], []).append(info["file"])
    for files in by_hash.values():
        if len(files) > 1:
            print("\nIdentical files:", ", ".join(files))


if __name__ == "__main__":
    main()
