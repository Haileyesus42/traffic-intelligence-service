# Project 2 — Mock Meta Glasses Toolkit

A hardware-free simulator for the glasses side of the Umojee Vision Engine. It
lets us build and test the capture → permission → transmit → analyze flow before
physical Meta glasses and the Meta Wearables Device Access Toolkit (DAT) are
available.

It does **not** include the Meta SDK. The mock device implements the same
Device Abstraction Layer that a real DAT adapter will implement later.

## 1. Why this exists

Project 1 proves that an image + question can be analyzed by a vision model.
Project 2 answers the next engineering questions without hardware:

- What does a glasses device API look like?
- How do connection, permissions, battery and thermal status behave?
- How is an image plus metadata transmitted to the backend?
- How do we test the entire chain without glasses or a phone?

The important boundary is the **Device Abstraction Layer**: sessions and
transports depend on protocols, not on the mock class.

## 2. Architecture

```
        ┌──────────────────────────────┐
        │   GlassesSession             │
        │   connect → permission →     │
        │   capture → transmit → close │
        └──────────────┬───────────────┘
                       │
        ┌──────────────┴───────────────┐
        │                              │
┌───────▼────────┐            ┌────────▼──────────┐
│ WearableDevice │            │ FrameTransport    │
│ (protocol)     │            │ (protocol)        │
│  - connect     │            │  - transmit       │
│  - permission  │            └────────┬──────────┘
│  - status      │                     │
│  - capture     │          ┌──────────┴──────────┐
└───────┬────────┘          │                     │
        │            InMemoryVisionTransport  HttpVisionTransport
        │                     │                     │
┌───────▼────────┐            │                     ▼
│ MockGlasses    │            │          POST /api/v1/vision/analyze
│  - MockCamera  │            │          (image + question + device_metadata)
│  - permissions │            │
│  - battery     │            ▼
└────────────────┘      VisionEngine (Project 1)
```

`VisionFrameSource` is the capture-only part of the protocol — the direct Python
analogue of the planned `MockFrameSource` / `GlassesFrameSource` boundary in
`UMOJEE_VISION_PLAN.md`.

## 3. Components

| Module | Responsibility |
|---|---|
| `app/wearables/device.py` | `WearableDevice` and `VisionFrameSource` protocols (the DAL). |
| `app/wearables/models.py` | Enums/models: connection state, permissions, device info/status, frame metadata, session result. |
| `app/wearables/camera.py` | `MockCamera`: image-file frames or a synthetic frame; cycles frames; can simulate capture failure. |
| `app/wearables/mock_device.py` | `MockGlassesDevice`: connect/disconnect, permission prompts, status simulation, capture and battery/storage drain. |
| `app/wearables/transport.py` | `FrameTransport`; in-process engine transport and HTTP transport. |
| `app/wearables/session.py` | `GlassesSession` lifecycle and result assembly. |
| `app/wearables/errors.py` | Expected wearable failures (not connected, permission denied, camera/transmission errors). |
| `app/cli/glasses.py` | Terminal simulator using the same device/session/transport stack. |

## 4. Lifecycle

```
disconnected
    │ connect()
    ▼
connected
    │ request_permission(CAMERA)
    ▼
permission granted ──denied──► disconnect + PermissionDeniedError
    │ capture_frame()
    ▼
Frame(image bytes + FrameMetadata)
    │ transport.transmit(frame, question, context)
    ▼
VisionResult (from VisionEngine or the HTTP API)
    │ close()
    ▼
disconnected
```

The session disconnects if a required permission is denied or after the session
closes. A transport failure leaves the device connected until `close()` is
called; the CLI always closes in a `finally` block.

## 5. What is simulated

- **Connection/disconnection**: `ConnectionState.DISCONNECTED` ↔ `CONNECTED`.
- **Permissions**: `camera`, `location`, `microphone` with `not_requested`,
  `granted`, `denied` states.
- **Device status**: battery %, free storage, temperature, wearing state, firmware
  and permissions.
- **Capture**: `MockCamera` returns valid JPEG/PNG/WebP bytes with width, height,
  format and timestamp. Supplied files are cycled; otherwise a synthetic frame is
  generated.
- **Failure cases**: camera failure (`MockCamera.fail_capture`), empty battery,
  no free storage, capture while disconnected, and denied camera permission.
- **Transmission**: image + question + optional context + a compact device
  metadata string.
- **Battery/storage drain**: captures decrease simulated battery by one percent
  and storage by the frame size.

## 6. Transports and metadata

`FrameMetadata.to_context_text()` produces a compact string such as:

```text
Wearable capture metadata: device_id=mock-glasses-001; model=Mock Ray-Ban Meta; captured_at=2026-12-17T09:30:00+00:00; resolution=640x480; format=JPEG; size_bytes=15154; battery=85%; firmware=1.0.0
```

- **`InMemoryVisionTransport`** passes that metadata and any explicit context to
  `VisionEngine.analyze`.
- **`HttpVisionTransport`** posts multipart form data to the existing
  `/api/v1/vision/analyze` endpoint:
  - `image`
  - `question`
  - optional `context`
  - `device_metadata` (the metadata string above)

The API appends `device_metadata` to the location/explicit context before
calling the vision engine, and the result's `context_used` shows the combined
context. `device_metadata` is limited to 250 characters on the API side.

The HTTP transport never stores the image itself; the server processes it in
memory, matching Project 1's no-retention behavior.

## 7. Simulator CLI

```bash
# In-process, using the configured vision provider (may make a paid call)
python -m app.cli.glasses \
  --image "/path/to/photo.jpg" \
  --question "What is this place?"

# Through a running API
python -m app.cli.glasses \
  --image "/path/to/photo.jpg" \
  --question "What is this place?" \
  --api-url http://127.0.0.1:8001/api/v1/vision/analyze

# Simulate the user denying camera permission (no vision call)
python -m app.cli.glasses --deny-camera

# Use the synthetic camera frame (no image argument)
python -m app.cli.glasses --question "What is in this mock frame?"
```

The command prints the connection, simulated status, permission result, captured
metadata, model answer, model latency and disconnection.

## 8. Python use

```python
from app.config import get_settings
from app.vision.factory import build_engine
from app.wearables.camera import MockCamera
from app.wearables.mock_device import MockGlassesDevice
from app.wearables.models import Permission
from app.wearables.session import GlassesSession
from app.wearables.transport import InMemoryVisionTransport

device = MockGlassesDevice(
    camera=MockCamera(image_paths=["/path/to/photo.jpg"]),
    battery_percent=80,
)
transport = InMemoryVisionTransport(build_engine(get_settings()))

with GlassesSession(device, transport) as session:
    result = session.ask("What is this place?")
    print(result.vision_result.answer)
    print(result.frame_metadata.to_context_text())

# Simulate a user who denies the camera prompt
denied_device = MockGlassesDevice(auto_grant_permissions=False)
```

To change simulated device state:

```python
device.update_status(battery_percent=5, temperature_c=42.0, is_wearing=False)

camera = MockCamera()
device = MockGlassesDevice(camera=camera)
camera.fail_capture = True  # next capture raises CameraCaptureError
```

## 9. Replacing the mock with real Meta glasses

A real adapter must implement the same `WearableDevice` protocol. Mapping:

| Device Abstraction Layer | Future Meta DAT adapter |
|---|---|
| `connect()` / `disconnect()` | DAT registration/session connect and teardown |
| `request_permission(permission)` | DAT permission prompts for camera/location/microphone |
| `status()` | Device state: battery, wear, thermal, connection, permissions |
| `capture_frame()` | DAT photo capture / frame stream still |
| `FrameMetadata` | Device id/model, timestamp, resolution, capture metadata |
| `VisionFrameSource` | The capture-only boundary used by the session |

No session, transport or vision-engine rewrite is expected. The adapter will be
hardware-aware; everything above it remains the same.

## 10. Limitations

- Simulation only — no Bluetooth/Wi-Fi, audio, streaming video, Meta identity,
  Meta DAT, or real device permissions.
- Synchronous block-style API; no asynchronous capture or event stream.
- One frame per `ask()`; no continuous frame source.
- Memory/temperature values are simulated; no real sensor model.
- Camera permission is the only permission that currently gates capture.
- The HTTP transport targets the existing single-image `analyze` endpoint; it
  does not upload to object storage or use a queue.
- Frames are held in memory for the request and not persisted.

## 11. Tests

Mocked cameras and transports mean ordinary tests spend no API credits:

- `tests/test_mock_camera.py` — synthetic/file frames, cycling, invalid images,
  camera failure.
- `tests/test_mock_glasses.py` — DAL compliance, connection, permissions,
  capture metadata, battery/storage drain, status updates.
- `tests/test_glasses_transport.py` — in-memory context composition, multipart
  HTTP request shape, API errors, unreachable service, invalid responses.
- `tests/test_glasses_session.py` — full lifecycle, permission-denial handling,
  ask-before-start.
- `tests/test_glasses_cli.py` — simulator output, permission denial, missing
  image path.
