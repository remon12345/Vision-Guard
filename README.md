# Vision Guard - Real-Time PPE Violation Detection

Detects workers who are missing a hard hat, face mask or safety vest in webcam
or video input, and reports confirmed violations with a snapshot to a backend
API. Graduation project; the computer vision pipeline, violation verification,
scanner check-in and backend client are in this repository.

> **Status:** research prototype. This repository contains a webcam/video-file
> pipeline and backend client. Real weights and backend connectivity have not
> been validated in this release. Not a validated safety system.

## Problem and motivation

Manual PPE checks on a site are slow and inconsistent. A frame-by-frame
detector would raise too many false alerts (a hard hat hidden for one frame is
not a violation), so Vision Guard adds **spatial verification** and **temporal
filtering** on top of the detector so that an alert needs a detection in the
right place that persists over time.

## Features

* Two-stage pipeline: person tracking, then PPE detection on each person crop.
* Spatial verification: a "no hard hat" box must sit on the head area, a "no vest"
  box on the torso, and so on.
* Temporal filtering: per-person frame counter, 5 s sustained timer and cooldown.
* Evidence snapshot saved locally and posted to a REST backend in a background
  thread.
* Webcam or video-file input (the video-file reader is covered by a unit test).
* Optional worker check-in using a keyboard-emulating ID scanner (numeric ID followed by Enter).
* YAML configuration; secrets come from environment variables.

## Classes and violation conditions

The model has 7 classes: `Hardhat`, `Mask`, `NO-Hardhat`, `NO-Mask`,
`NO-Safety Vest`, `Person`, `Safety Vest`.

| Violation | Detected class | Must be located |
|---|---|---|
| Missing helmet | `NO-Hardhat` | upper 50% of the person box |
| Missing mask | `NO-Mask` | upper 55% |
| Missing vest | `NO-Safety Vest` | central band, 70% of the height |

A person can have several violations at once; each produces its own API record.
`Hardhat`, `Mask` and `Safety Vest` are only drawn as green "OK" boxes and are
not used for decisions.

## Demo gallery

The following images show sample PPE-detection outputs and example violation
evidence snapshots from the project. They are illustrative demonstrations,
not a substitute for evaluation on a representative held-out dataset.

| Example | Preview |
|---|---|
| PPE input example | ![PPE input example](assets/images/source-example.jpg) |
| PPE example 2 | ![PPE example 2](assets/images/ppe-example-2.jpg) |
| Detection output 1 | ![Detection output 1](assets/images/detection-example-1.jpg) |
| Detection output 2 | ![Detection output 2](assets/images/detection-example-2.jpg) |
| Violation evidence 1 | ![Violation evidence 1](assets/images/violation-evidence-1.jpg) |
| Violation evidence 2 | ![Violation evidence 2](assets/images/violation-evidence-2.jpg) |

## Architecture

```mermaid
flowchart LR
    CAM["Webcam / video file"] --> PD["Person detection + tracking"]
    PD --> CR["Person crop"] --> PPE["PPE detection"]
    PPE --> SV["Spatial verification"] --> TF["Temporal filter"]
    TF --> EV["Snapshot"] --> API["Backend client"]
    API -.-> BE[".NET backend + dashboard<br/>(not in this repository)"]
    SC["Worker ID scanner check-in<br/>(optional)"] -.-> PD
```

See [docs/architecture.md](docs/architecture.md) for the per-component status,
[docs/technical_overview.md](docs/technical_overview.md) for the rules,
model details and limitations, and [docs/backend_api.md](docs/backend_api.md)
for the request format.

## Model

The original training experiment used YOLOv8m. Training notebooks are
not distributed in this repository version. The default pipeline uses the same weights for
person tracking and PPE detection. See the [technical overview](docs/technical_overview.md).
The dataset and weights are not included.

## Results

No final-model metrics are reported here. The identity of the checkpoint used
in the pipeline has not been confirmed against the training run. Evaluate the
chosen checkpoint on a documented split before reporting results. No
end-to-end alert accuracy or false-alert rate has been measured.

## Repository layout

```text
Vision-Guard/
├── vision_guard/          pipeline code (python -m vision_guard)
│   ├── rules.py           crop, spatial verification, temporal filter, NMS
│   ├── pipeline.py        per-camera two-stage pipeline
│   ├── camera.py          webcam and video-file readers
│   ├── backend.py         snapshot encoding and API client
│   ├── identification.py  scanner check-in
│   └── config.py          YAML settings
├── config/                default.yaml, data.example.yaml
├── scripts/               train.py, evaluate.py, inspect_weights.py
├── tests/                 unit and stub-model tests
├── docs/                  architecture and technical overview
├── models/                put best.pt here (not committed)
└── assets/images/
```

Development notebooks are intentionally excluded from this repository version.
The package provides the reusable pipeline implementation.

## Installation

Python 3.10 was used for the project.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
# GPU (the project trained on CUDA 11.8); pick the index URL for your CUDA version:
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

An NVIDIA CUDA-capable GPU is required. Inference and training explicitly use CUDA device 0; CPU fallback is disabled. Then place the trained weights at `models/best.pt`
(see [models/README.md](models/README.md)).

## Configuration

Settings live in a YAML file ([config/default.yaml](config/default.yaml)).
Secrets are read from environment variables, never from the file:

```bash
export VG_API_URL="https://your-backend.example.com/api/Violations"
export VG_API_TOKEN="<jwt>"
```

Without `VG_API_URL` and `VG_API_TOKEN` the backend is disabled and snapshots
are only saved to `violations/`. The single input source is set in the `cameras`
section of the YAML file; `source: "0"` is the first webcam. Only webcam
indices and existing local video files are supported.

Set `identification_mode: scan` to enable scanner check-in. Click the OpenCV
video window and scan the worker's numeric ID; the scanner must behave like a
keyboard and send Enter after the digits. The ID is queued and assigned to the
next new person track (FIFO). In this mode, PPE processing is skipped for a
person until a scanned ID has been assigned to that track. The default
`identification_mode: static` does not require a scanner and uses
`default_worker_id` for reported violations.

This optional input is a keyboard-emulating scanner, not computer vision. The project does not detect worker IDs or badges from camera frames and does not perform face recognition. The scanner input is not matched to a person by image position; with
multiple people entering together, FIFO assignment can associate an ID with
the wrong track. Use test or anonymized worker IDs in public demonstrations and
avoid publishing real worker identifiers or personal information.

## Usage

```bash
python -m vision_guard                                   # webcam, default config
python -m vision_guard --source path/to/video.mp4        # a video file
python -m vision_guard --config config/my_site.yaml      # your own config
```

Press `Q` in the video window to stop. Other entry points:

```bash
python scripts/train.py --data path/to/data.yaml          # config/data.example.yaml shows the layout
python scripts/evaluate.py --weights models/best.pt --data path/to/data.yaml
python scripts/inspect_weights.py models/best.pt         # hash, save date, training args, classes
python -m pytest tests                                    # no weights or camera needed
```

## Testing

`python -m pytest tests` runs tests covering the spatial rules, temporal
filter, NMS, cropping, check-in, API payload, configuration and a complete
frame-to-snapshot-to-API flow with stub models. They do not load real weights
or open cameras.

## Limitations

* The dataset is not distributed; final-checkpoint performance is unverified.
* No independent test split and no end-to-end evaluation.
* Thresholds and spatial rules were set by hand.
* Scan check-in assigns scans in order to new tracks (FIFO), which can mismatch
  with several people in view.
* The backend and dashboard are not part of this repository; only the client
  side is included.
* Not validated as a safety system; do not rely on it as one.

## Future improvements

Held-out test set and pipeline-level evaluation, data-driven threshold tuning,
position-based scan association, video evidence, persistent retry queue.

## Technologies

Python, Ultralytics YOLOv8, PyTorch / torchvision, OpenCV, NumPy, Requests,
PyYAML, pytest; a .NET REST backend (external).

## License

No license has been selected yet, so by default all rights are reserved by the
authors. A license will be added before the code is intended for reuse. Note
that the project depends on Ultralytics, which has its own license terms.
