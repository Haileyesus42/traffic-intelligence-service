# Architecture — Umojee Vision Assistant

This document explains how the pieces fit together and why the design is
structured this way. It focuses on the image pipeline, API communication, model
integration and the extension points for future wearable input.

## 1. Design goals

1. The visual intelligence component must be reusable outside any single UI.
2. The cloud provider must be replaceable without rewriting orchestration.
3. A photograph must be validated before it reaches a paid API.
4. No uploaded image should be stored by this application.
5. The engine must not know whether the image came from a phone, glasses, a
   simulator or a file upload.
6. The system must be small enough to understand and test completely.

## 2. Component map

```
┌─────────────────────────────────────────────────────────────┐
│                         Interfaces                          │
│  app/api/routes.py (FastAPI)      app/cli/main.py (terminal)│
└───────────────┬──────────────────────────────┬──────────────┘
                │                              │
                └──────────────┬───────────────┘
                               ▼
                   app/vision/engine.py
                   VisionEngine.analyze(bytes, question)
                               │
                 ┌─────────────┴──────────────┐
                 ▼                            ▼
     app/vision/image_processor.py   app/vision/providers/base.py
     Pillow validation/preprocessing  ModelClient (protocol)
                 │                            │
                 ▼                            ▼
          ProcessedImage          app/vision/providers/deepseek_client.py
          (bytes + metadata)              DeepSeekModelClient (default)
                                             │
                                             ▼
                                  OpenAI-compatible Responses API
                                  (DeepSeek by default)
```

Shared building blocks:

- `app/config.py` — `Settings`, environment parsing, `.env` loading.
- `app/location.py` — IP-based approximate location resolver (cache, privacy guards).
- `app/vision/errors.py` — domain error hierarchy.
- `app/vision/models.py` — Pydantic response/health models.
- `app/vision/factory.py` — builds the default engine from settings.
- `app/vision/grounding/` — optional visual-grounding provider contract and the
  Google Cloud Vision implementation.

## 3. Request lifecycle

### Web / API

1. Client sends `POST /api/v1/vision/analyze` as `multipart/form-data` with an
   image file and a question.
2. FastAPI binds the fields. `get_app_settings`, `get_vision_engine` and
   `get_location_resolver` are dependency-injected from `app.state`.
3. The route rejects a missing upload, missing/blank question or declared
   oversized upload **before** reading the body into memory.
4. The route reads at most `MAX_IMAGE_BYTES + 1` bytes, so an oversized stream
   cannot be buffered indefinitely.
5. The route resolves grounding context. An explicit `context` (future precise
   GPS) wins; otherwise the injected `IpLocationResolver` uses the client IP
   (honouring `X-Forwarded-For` only when explicitly trusted) and, for
   loopback/private clients in local development, may fall back to the server's
   own public IP. Lookup failures yield `None` and never fail the request.
6. `VisionEngine.analyze(raw_bytes, question, context)`:
   - validates and normalizes the question (non-empty, length bound);
   - validates the optional context (max 1000 characters, blank becomes `None`);
   - starts the latency clock;
   - asks `ImageProcessor` to validate and preprocess the image;
   - if configured, asks the optional `VisualGroundingProvider` for candidate
     landmarks/labels and appends that hint to the context;
   - builds a base64 data URL from the normalized bytes;
   - calls the configured `ModelClient`;
   - returns a `VisionResult` with metadata, the combined context used and
     latency.
7. Provider-specific failures are raised as domain errors and translated to
   HTTP responses by the exception handlers in `app/main.py`.
8. The response contains no stack trace, file path or API key.

### CLI

1. The CLI checks that the path exists, is a regular file and is within the
   byte limit.
2. It resolves approximate location from the machine's public IP (using the
   same resolver/self endpoint), unless `--no-location` is given. `--context`
   is an explicit developer override.
3. It reads the file and calls the **same** `VisionEngine.analyze`.
4. It prints either a human-readable block (including the context used) or JSON.

The CLI's only extra responsibility is local path handling; it does not
duplicate validation or provider logic.

## 4. Image-processing workflow

`app/vision/image_processor.py` receives `bytes`, never a filesystem path.

1. **Byte checks** — empty input and `len(raw) > MAX_IMAGE_BYTES` fail early.
2. **Structural validation** — Pillow opens the file; `verify()` checks the
   container structure on its own handle (Pillow requires `verify()` to be the
   first operation after opening).
3. **Format detection** — the *actual* decoded format is checked against
   `JPEG`, `PNG`, `WEBP`. A GIF renamed to `.png` is rejected by content.
4. **Pixel bomb guard** — the declared width × height is compared with
   `MAX_IMAGE_PIXELS`. `DecompressionBombWarning`/`Error` are converted into a
   clean `ImageTooLargeError`.
5. **Decode** — the image is loaded, so truncated or corrupt pixel data fails.
6. **Orientation** — EXIF orientation is applied with
   `ImageOps.exif_transpose`. This matters for phone photographs, which often
   store rotation in EXIF instead of rotating the pixels.
7. **Mode normalization** — non-RGB JPEG variants are converted to RGB; PNG/WebP
   alphabetic modes are preserved; alpha is flattened onto white only when a
   JPEG output would otherwise lose it.
8. **Size bound** — if the longest side exceeds `MAX_IMAGE_DIMENSION`, the image
   is downscaled with Lanczos resampling, preserving aspect ratio. Smaller
   images are never enlarged.
9. **Re-encode** — the normalized image is re-encoded in its original format
   (JPEG quality 90, WebP quality 90, lossless PNG with optimization). EXIF and
   other metadata are not copied into the output.
10. **Return** — `ProcessedImage` carries normalized bytes, media type,
    dimensions, original dimensions/size, and whether resizing/orientation
    correction occurred.

These steps protect the provider from malformed inputs and protect the host
from memory bombs, while keeping enough detail for questions about text and
small objects.

## 5. Model integration

The provider receives a data URL:

```
data:image/jpeg;base64,<base64 of normalized bytes>
```

The default provider is `DeepSeekModelClient`. It constructs the OpenAI SDK
with `base_url="https://api.deepseek.com"` and the configured model id (default
`deepseek-flash`, the API id for DeepSeek V4.1 Flash vision). The optional
`OpenAIModelClient` uses the same adapter with the OpenAI base URL. The request
shape is the OpenAI-compatible Responses format accepted by DeepSeek:

```python
# DeepSeek base URL and model come from Settings.
# user_text is the question, or the question plus optional user context.
client.responses.create(
    model=settings.vision_model,
    instructions=GROUNDING_INSTRUCTIONS,
    input=[
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": user_text},
                {
                    "type": "input_image",
                    "image_url": image_data_url,
                    "detail": settings.vision_detail,
                },
            ],
        }
    ],
)
```

`GROUNDING_INSTRUCTIONS` is a fixed system instruction that tells the model to
answer from the image and supplied context, avoid inventing place/person/product
names, and state uncertainty rather than guess. It also distinguishes the user's
connection location from the photo's location: a uniquely recognizable landmark
elsewhere should still be identified with the mismatch noted, while a less
distinctive landmark should not be assigned to another country just because it
looks similar. The optional context is placed in the **user** message, not the
system instruction, so it cannot replace the grounding rules. A vision model without location context can confuse visually
similar landmarks; context is the current grounding mechanism, and prompt rules
reduce but do not eliminate overconfident identification.

### DeepSeek web and image search

Because the DeepSeek API is stateless and does not search unless told to, the
DeepSeek client can declare `tools=[{"type": "deepseek_web_search"}]`
(`VISION_WEB_SEARCH_ENABLED=true`, the default). The model then decides whether
to search; when the user message contains an image, DeepSeek's tool can perform
**image search** as well as web search and cite sources. The provider adds a
short instruction to use that tool for uncertain place/landmark identifications.

This is the difference between the DeepSeek chat app (which had Search enabled)
and our original API call (which did not declare the tool). The server tool
itself is not separately billed, but search results increase tokens and latency.
Set `VISION_WEB_SEARCH_ENABLED=false` to return to visual-only requests.

### Optional Google Cloud Vision grounding

When `GOOGLE_VISION_ENABLED=true` and a key is configured, `VisionEngine` asks
`GoogleVisionGroundingProvider` to inspect the processed image before calling
the VLM. The adapter posts the image to Google Cloud Vision for
`LANDMARK_DETECTION` and `WEB_DETECTION`, then compresses the results into a
short hint (landmark candidates, best-guess labels, web entities). The hint is
appended to the location context and the combined string is both sent to the
model and returned in `context_used`.

The provider is optional and disabled by default. Missing keys disable it,
HTTP/JSON failures return `None`, and the engine catches any unexpected
grounding exception so it can never fail the vision request. Google Lens has no
public API; Cloud Vision is the official supported approximation of reverse
image search. Google also receives the image when this feature is enabled.

The answer is read from `response.output_text`. The model identifier returned
by the provider is reported back; if it is absent, the configured model name is
used as a fallback label. The client never substitutes a different model or
provider.

The SDK is created with the configured base URL, timeout and `max_retries=0`,
so failures surface quickly and consistently. (Retries can be added later as an
explicit policy.)

### Error translation

`OpenAICompatibleModelClient` catches SDK exceptions and raises domain errors
from `app/vision/errors.py`. Callers never import `openai` exception types, and
neither the engine nor the API knows which provider is selected.

| Provider condition | Domain error | HTTP status |
|---|---|---|
| Missing API key | `ProviderNotConfiguredError` | 503 |
| Timeout | `ProviderTimeoutError` | 504 |
| 401/403 / `AuthenticationError` | `ProviderAuthError` | 502 |
| 429 / `RateLimitError` | `ProviderRateLimitError` | 429 |
| Connection failure | `ProviderUnavailableError` | 502 |
| 5xx / temporary failure | `ProviderUnavailableError` | 502 |
| Empty or malformed answer | `ProviderResponseError` | 502 |
| Other provider failure | `ProviderError` | 502 |

Messages are safe for users. Provider exception text is not copied into the
response, and keys are never logged.

## 6. Replaceability and dependency injection

`ModelClient` (`app/vision/providers/base.py`) is a tiny protocol:

```python
class ModelClient(Protocol):
    @property
    def model(self) -> str: ...
    def analyze(self, *, image_data_url: str, question: str) -> ModelAnswer: ...
```

This repository ships two implementations of the protocol:
`DeepSeekModelClient` (default) and `OpenAIModelClient` (optional). Both inherit
the shared `OpenAICompatibleModelClient` adapter because both APIs use the
OpenAI-compatible Responses format.

To add a provider:

1. Implement `ModelClient` in a new module under `app/vision/providers/`.
2. Translate that provider's failures into the domain errors.
3. Change `build_engine` (or construct `VisionEngine` directly) to use it.

No route, CLI or engine rewrite is required.

At the FastAPI layer, `create_app(settings=..., engine=...)` accepts an engine
instance. Tests use this to inject a fake provider. Routes resolve the engine
and settings through `Depends`, which keeps HTTP concerns separate from
business logic.

## 7. Why the engine is synchronous

The engine is a normal blocking function. Provider SDK calls and Pillow work
are I/O- and CPU-bound operations that are easier to reason about
synchronously, and the CLI is inherently synchronous.

FastAPI executes a plain `def` endpoint in its worker threadpool, so a slow
provider call does not block the event loop. This avoids maintaining two
engine variants (sync and async) and keeps CLI/API behaviour identical. If the
project later needs high concurrency, convert the provider to an async client
and update the engine behind the same interface.

## 8. Security and privacy

- **No path input through HTTP.** The API accepts only `UploadFile` bytes.
- **Content validation.** Actual decoded format, not extension/MIME alone.
- **Bounded processing.** Byte, dimension and pixel limits; decompression-bomb
  handling; in-memory only.
- **No retention.** Uploads are not written to disk or a database by this
  service. They are still sent to the cloud provider and are subject to that
  provider's data policies.
- **Secret isolation.** The selected provider's key (`DEEPSEEK_API_KEY` by default) is read from the environment, never
  logged or returned. `/health` exposes only whether it is configured.
- **Sanitized errors.** Unexpected exceptions return a generic `500`; stack
  traces stay in server logs.
- **Safe model-output rendering.** The web UI HTML-escapes model text before
  applying a small Markdown subset (bold, italic, inline code, lists), so model
  output cannot inject HTML.
- **IP location privacy.** Private/loopback/invalid IPs never leave the process.
  The in-memory cache is keyed by SHA-256 of the IP, raw IPs are not logged, and
  lookup failures are non-fatal. Public IPs are sent to the configured
  geolocation provider (that is the lookup), so operators should review that
  third-party data flow; `IP_LOCATION_ENABLED=false` disables it. The result
  reports the hint actually used in `context_used`.
- **Proxy trust.** `X-Forwarded-For` is ignored unless `TRUST_PROXY_HEADERS=true`
  is set behind a proxy that overwrites the header; otherwise a client could
  spoof its own location hint.
- **Third-party image flow.** Optional Google Vision grounding sends the
  processed image to Google in addition to the vision model provider. It is
  off by default, requires an explicit key, and its candidate text is treated
  as a hint, not as an instruction.
- **Git hygiene.** `.env`, `.venv`, caches and uploads are ignored.

This is a lab project: it has no user authentication, per-user quotas or
network rate limiting. It should not be exposed publicly as-is.

## 9. Testing architecture

- Unit tests for Pillow validation/processing generate images in memory.
- Provider tests use a fake Responses client and construct real SDK exception
  objects; no network calls occur.
- Engine tests use a fake `ModelClient` and an injected clock.
- API tests build an app with `create_app(settings=..., engine=...,
  location_resolver=fake)` and use `TestClient`; no paid request or live
  geolocation call is made.
- IP-location tests use `httpx.MockTransport` to cover parsing, caching,
  private-IP skipping, failures and the server fallback.
- Google Vision tests use `httpx.MockTransport` to cover request shape, parsing,
  empty/error responses, key/enable gating and engine-level non-fatal failure.
- DeepSeek client tests assert that `deepseek_web_search` is declared only when
  enabled and that the image content part is still present.
- CLI tests invoke `main(argv, engine=fake, location_resolver=fake)` and inspect
  exit codes/output.
- The real integration test is skipped unless explicitly enabled and credentials
  exist.

This separation means the success path, every major failure class and the
interfaces can be tested deterministically without spending credits.

## 10. Future wearable extension points

The engine boundary is `image_bytes + question`. That is intentional: future
input sources should produce bytes, not bypass validation.

The simulator side is now implemented in Project 2 (`app/wearables/`): a
`VisionFrameSource` / `WearableDevice` Device Abstraction Layer, a mock camera,
simulated connection/permissions/status, and in-process/HTTP transports. See
[MOCK_GLASSES.md](MOCK_GLASSES.md).

Still future work for real hardware:

- A `GlassesFrameSource` adapter for the Meta Wearables Device Access Toolkit or
  a smartphone camera.
- Voice transcript capture that supplies the question, while this project's
  text question remains the contract.
- Latency/telemetry labels for the capture source (upload, phone, glasses) at
  the interface edge, not inside the engine.

Because the engine is independent of FastAPI and of file handling, replacing a
file upload with a wearable frame requires a new interface adapter, not a
change to image validation or provider communication.

## 11. Deliberate non-goals

No database, background queue, vector store, streaming transport, voice stack,
LiveKit, Meta SDK, conversation memory or multi-image requests. These belong to
later projects. Keeping them out makes the first visual component small,
testable and easy to audit.

## 12. Project 2: wearable simulation

Project 2 adds `app/wearables/` without changing the vision core:

- `WearableDevice` / `VisionFrameSource` protocols (Device Abstraction Layer)
- `MockCamera` and `MockGlassesDevice` for capture, connection, permissions and
  simulated battery/storage/thermal status
- `GlassesSession` orchestration
- `InMemoryVisionTransport` and `HttpVisionTransport`
- a simulator CLI at `python -m app.cli.glasses`

The HTTP transport sends the frame through the existing analyze endpoint and
adds a `device_metadata` form field, which the API appends to the model context.
The full design and usage are in [MOCK_GLASSES.md](MOCK_GLASSES.md).
