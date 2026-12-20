# Technical overview

## Model

| Item | Setting / evidence |
|---|---|
| Starting model | `yolov8m.pt` |
| Classes | Hardhat, Mask, NO-Hardhat, NO-Mask, NO-Safety Vest, Person, Safety Vest |
| Training example | 100 epochs, `imgsz=640`, `batch=8` (original experiment) |
| Weights | Not included; the default package uses the same checkpoint for both stages |

The package uses one weights file for person tracking and PPE detection. The actual checkpoint and dataset are not included.

## Evaluation status

The final pipeline checkpoint has not been identified. No performance metrics
are reported for it. Training settings in the table describe the original experiment, not a verified final deployment. Development notebooks are excluded from this release. Evaluate a trusted checkpoint on a documented split
before reporting results. No end-to-end alert metrics have been measured.

## Rule logic

1. People are detected with confidence >= 0.50 and tracked.
2. Each person is cropped with 8 px padding. Crops with either side under 30 px
   are skipped and crops larger than 416x416 are downscaled.
3. PPE is detected in the crop (`imgsz=320`, confidence >= 0.45). Boxes are mapped
   back to frame coordinates.
4. Only `NO-Hardhat`, `NO-Mask` and `NO-Safety Vest` can become violations, and
   only if their box centre is in the expected part of the person box:

   | Class | Region | Fraction |
   |---|---|---|
   | NO-Hardhat | top | centre in the upper 50% |
   | NO-Mask | top | upper 55% |
   | NO-Safety Vest | middle | a band 70% tall around the body centre |

5. Class-wise NMS (IoU 0.5) removes duplicate boxes.
6. Temporal filter, per track and per violation: counter +1 on a frame with the
   violation, -2 (floor 0) without it; confirmed at counter >= 8; must stay
   confirmed for 5 s; then one alert per track per cooldown (5 s). The counter
   counts *processed* frames, and with `frame_skip: 2` that is every second
   camera frame.
7. Items that become ready in the same frame share one snapshot and produce one
   API call each; items that become ready at different times are sent
   separately, subject to the per-track cooldown.

The values above describe the package defaults and rules.

The values were chosen by the author and were not tuned in any saved
experiment.

## Backend contract

`POST <api_url>` with `Authorization: Bearer <token>` and a JSON body:

```json
{
  "workerId": 1,
  "cameraId": 1,
  "violationType": "NO-Hardhat",
  "evidenceImageUrl": "data:image/jpeg;base64,...",
  "confidenceScore": 87,
  "detectedAt": "2026-01-01T10:00:00.000Z"
}
```

The snapshot is downscaled to 640 px wide, JPEG quality 50. Sending happens in
a background thread with a queue (50 in the notebooks, 200 in this package). Timeouts and connection errors are retried up to three times
with a 15 s timeout; an HTTP error response is not retried. If the URL or token is empty the client is disabled and snapshots are
only saved locally.

## Changes made while organising the repository

These behaviours differ from the notebook experiments:

| Change | Reason |
|---|---|
| `detectedAt` is converted to UTC | The notebooks wrote local time with a literal `Z`, which labels it as UTC. |
| Snapshot file name includes camera, worker and track | The notebooks used different names in each variant. |
| If the snapshot cannot be encoded, nothing is sent | Avoids posting an empty image. |

Other fix: `VIOLATION_CLASSES` in the prototype used names that never
matched the model.

## Known limitations

* **Fallback worker ID.** In the check-in notebook, the code that falls back to a
  default worker ID is unreachable, because people without a scan are skipped
  before it. `identification_mode: static` (default) uses one fixed ID for all
  violations. `scan` mode only checks people who have been matched to a scan.
* **Scanner check-in is keyboard input, not visual identification.** A
  keyboard-emulating scanner types a numeric worker ID followed by Enter. The
  application queues that ID and assigns it to the next new person track.
* **Scan assignment is first-in-first-out (FIFO).** The next scan is given to
  the next *new* track, not visually matched to the person who scanned. With
  several people entering together, an ID can be associated with the wrong
  track. A lost track that re-enters under a new ID needs a new scan.
* In `scan` mode, PPE inference is skipped for a person until a scanned ID is
  assigned to that track. In the default `static` mode, the configured
  `default_worker_id` is used and scanner check-in is not required.
* The scanner works only while the OpenCV window has keyboard focus.
* This feature does not perform face recognition or camera-based badge
  detection/reading. Do not publish real worker IDs or personal information.
* Only a single frame is evidence; no video clip.
* Final-checkpoint performance is unverified.
* Alerts for one person are limited by a per-track cooldown, so a new track ID
  after occlusion can cause a repeat alert.
* Real weights, live input and backend connectivity have not been tested in this release.
* The training run and pipeline checkpoint have not been matched.

## Future improvements

* Evaluate the full pipeline (alerts per hour, false alerts) on recorded video.
* Hold out a real test set and report its metrics.
* Tune the spatial rules and thresholds from data.
* Associate scans with people by position instead of order.
* Add video clips as evidence and a persistent retry queue for failed API calls.
