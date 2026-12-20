# Backend API contract

The .NET backend is not part of this repository. This page records only what the
client code sends.

## Request

`POST <api_url>`

| Header | Value |
|---|---|
| `Authorization` | `Bearer <JWT>` |
| `accept` | `*/*` |
| `Content-Type` | `application/json` (set by the HTTP client) |

Body, as built in `vision_guard/backend.py`:

| Field | Type | Meaning |
|---|---|---|
| `workerId` | integer | Worker ID assigned by scanner check-in in `scan` mode, or `default_worker_id` in `static` mode |
| `cameraId` | integer | `id` of the camera in the configuration |
| `violationType` | string | `NO-Hardhat`, `NO-Mask` or `NO-Safety Vest` |
| `evidenceImageUrl` | string | `data:image/jpeg;base64,...`, snapshot at most 640 px wide, JPEG quality 50 |
| `confidenceScore` | integer | Detector confidence x 100, truncated |
| `detectedAt` | string | UTC time, `YYYY-MM-DDTHH:MM:SS.000Z` |

One request is sent per violation type.

## Response

The client logs the HTTP status and a short response excerpt. The full response
schema and live backend behaviour have not been verified in this release.

## Client behaviour

* Sending is asynchronous; the video loop never waits for the network.
* Timeouts (15 s) and connection errors are retried up to 3 times; HTTP error
  responses are logged, not retried.
* A full queue or an unreachable backend drops the violation. The local
  snapshot in `save_dir` remains.
* If `api_url` or `api_token` is empty the client is disabled.
* Tokens are read from `VG_API_TOKEN`; no token is stored in the repository.

## Worker ID source

In `scan` mode, `workerId` comes from numeric input sent by a
keyboard-emulating scanner and is assigned FIFO to the next new person track.
This is not face recognition or visual badge reading. Use anonymized/test IDs
in public demos; do not expose real worker identifiers in screenshots, logs,
example payloads, or repository files.
