# Architecture

The package implements the following flow for a single webcam or local video
file. The backend and dashboard are external and are not included.

```mermaid
flowchart LR
    IN["Webcam / local video"] --> PD["Person detection and tracking"]
    PD --> CR["Person crop"] --> PPE["PPE detection"]
    PPE --> SV["Spatial verification"] --> TF["Temporal filter"]
    TF --> EV["Local snapshot"] --> API["Backend client"]
    API -.-> BE["External backend"]
    ID["Optional worker ID scanner check-in"] -.-> PD
```

## Component status

| Component | Status |
|---|---|
| Input | Webcam and local video file readers implemented; video file reader unit tested |
| Person tracking | Ultralytics `model.track(persist=True)` with the Person class |
| PPE detection | Model inference on person crops |
| Spatial and temporal filtering | Implemented in `rules.py`; unit tested |
| Worker check-in | Keyboard-emulating scanner sends numeric ID + Enter; FIFO assignment to new tracks; unit tested |
| Backend client | Asynchronous JSON submission; stub tests do not verify a live backend |
| Backend and dashboard | External, not included or tested in this release |

Tests use stub models. Real weights, live input and backend connectivity require
separate validation. See [technical overview](technical_overview.md) and
[backend API](backend_api.md).

## Worker ID scanner flow

When `identification_mode: scan` is selected, numeric keystrokes from a
keyboard-emulating scanner are buffered until Enter. The resulting worker ID
is queued and assigned to the next new person track. A track without an
assigned scan is shown as not checked in and is skipped by PPE inference.
The assignment is FIFO, not a visual association between a scanner and a
person. The scanner must have focus directed to the OpenCV video window.

This feature does not perform face recognition or detect/read badges from
video frames. Keep real worker IDs and personal information out of public
examples and screenshots.
