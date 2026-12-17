# Bahir Dar Traffic Intelligence & Enforcement

> **Stage 1 production backend:** The camera-registry API and PostgreSQL foundation live in [`backend/`](backend/) and are documented in [backend/README.md](backend/README.md). The repository directory retains its historical internal name `umojee-vision-lab`; the legacy Vision Assistant and Mock Glasses Toolkit sections remain below for reference.
>
> ```bash
> # from the repository root
> source .venv/bin/activate
> pip install -r backend/requirements.txt
> alembic -c backend/alembic.ini upgrade head
> uvicorn backend.app.main:app --host 127.0.0.1 --port 8010
> ```
>
> The Stage 1 backend provides PostgreSQL-backed camera registration, updates, deactivation, filtering, pagination, database health checks and encrypted RTSP credential handling. Existing Vision Assistant behavior in this README is unchanged.

The legacy sections below document two practice projects for the **Umojee Vision Engine**:

- **Project 1 — Umojee Vision Assistant** (this README): a small, self-contained
  AI visual assistant. Select a photograph, ask a natural-language question, and
  receive an answer from a cloud Vision Language Model.
- **Project 2 — Mock Meta Glasses Toolkit** ([docs/MOCK_GLASSES.md](docs/MOCK_GLASSES.md)):
  a hardware-free glasses simulator with camera capture, connection/permission
  state, device status, and frame/metadata transmission through a Device
  Abstraction Layer.

The default cloud vision model is **DeepSeek V4.1 Flash** (API model id
`deepseek-flash`). The provider is pluggable, and an optional OpenAI provider is
included behind the same interface.

The vision component is deliberately independent of Meta Smart Glasses, the
Umojee mobile app, LiveKit, voice recognition and the AI Concierge. It exists
to prove the visual-intelligence component in isolation before it is integrated
into `mmoja_backend`. Project 2 simulates the glasses side without using any
Meta SDK or physical hardware.

---

## 1. What it does

- Upload or select a JPEG, PNG or WebP image through a web page or the CLI.
- Ask any natural-language question about the image.
- Infer approximate location automatically from the client IP (no user-entered context).
- Use DeepSeek's built-in web/image search tool to verify place and landmark identifications.
- Optionally use Google Cloud Vision landmark/web detection as an extra visual hint (disabled by default).
- Send the processed image and question to the DeepSeek **Responses API** using
  the vision-capable `deepseek-flash` model.
- Return a structured result: answer, model identifier, processing latency and
  image metadata.
- Validate image content (not just the file extension) and bound its size.
- Handle missing credentials, timeouts, rate limits, network failures and
  provider errors with safe, meaningful messages.

It does **not** store uploaded photographs, use a database, run background
queues, or integrate with wearable hardware.

---

## 2. Architecture

```
        USER
         │
   ┌─────┴──────┐
   │            │
  CLI         WEB UI
   │            │
   └─────┬──────┘
         │
      FASTAPI
         │
   VISION ENGINE  ── ImageProcessor (Pillow)
         │
   MODEL CLIENT  ── DeepSeekModelClient (default)
         │            └─ OpenAICompatibleModelClient
         │
    DEEPSEEK API
         │
   VISION MODEL
         │
  STRUCTURED RESULT
         │
   CLI or WEB RESPONSE
```

The **VisionEngine** never imports FastAPI, HTML or a CLI. Both interfaces call
the same engine, so behaviour and validation are identical.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 3. Component responsibilities

| Component | File | Responsibility |
|---|---|---|
| Configuration | `app/config.py` | Read and validate environment settings, including provider selection. Secrets never leave this module. |
| Domain errors | `app/vision/errors.py` | Provider-independent error types mapped to HTTP statuses. |
| Response models | `app/vision/models.py` | Pydantic result, image metadata and health models. |
| Image processor | `app/vision/image_processor.py` | Content validation, orientation correction, mode normalization, downscaling and re-encoding. |
| Provider contract | `app/vision/providers/base.py` | `ModelClient` protocol and `ModelAnswer` value object. |
| OpenAI-compatible adapter | `app/vision/providers/openai_compatible.py` | Shared Responses API call, base64 image input and SDK-error translation. |
| DeepSeek adapter | `app/vision/providers/deepseek_client.py` | Default provider: DeepSeek base URL and `deepseek-flash` model. |
| OpenAI adapter (optional) | `app/vision/providers/openai_client.py` | Optional provider using the same adapter. |
| Vision engine | `app/vision/engine.py` | Validate question, preprocess image, call provider, measure latency, return structured result. |
| IP location | `app/location.py` | Infer a coarse location hint from the client IP for grounding; private IPs are skipped and results are cached by hashed IP. |
| Visual grounding contract | `app/vision/grounding/base.py` | Optional `VisualGroundingProvider` protocol. |
| Google Vision grounding | `app/vision/grounding/google_vision.py` | Optional Google Cloud Vision Landmark + Web Detection adapter; disabled unless enabled and keyed. |
| Engine factory | `app/vision/factory.py` | Wire the selected provider from configuration (shared by API and CLI). |
| API routes | `app/api/routes.py` | Upload handling, question validation, dependency injection. |
| Application | `app/main.py` | FastAPI app, health endpoint, error handlers, static web UI. |
| CLI | `app/cli/main.py` | Terminal interface using the same `VisionEngine`. |
| Web UI | `static/` | Vanilla HTML/CSS/JS upload, preview, analyze and reset flow. |
| Server entry | `run.py` | Starts Uvicorn using environment settings. |

---

## 4. Installation on Linux

Requirements: Python 3.11+ (developed and tested on Python 3.12) and network
access to install dependencies and reach the DeepSeek API.

```bash
cd umojee-vision-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set DEEPSEEK_API_KEY (see below)
```

Pillow wheels usually include WebP support. If your platform lacks it, install a
Pillow build with WebP enabled.

The `openai` package in `requirements.txt` is the official OpenAI Python SDK. It
is used here because DeepSeek exposes an OpenAI-compatible Responses API at
`https://api.deepseek.com`; it does not mean requests go to OpenAI.

---

## 5. Environment configuration

Copy `.env.example` to `.env`. Never commit `.env`; it is listed in
`.gitignore`.

| Variable | Default | Purpose |
|---|---|---|
| `VISION_PROVIDER` | `deepseek` | `deepseek` or `openai`. |
| `DEEPSEEK_API_KEY` | *(empty)* | Required for the default provider. Never logged or returned. |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | DeepSeek API base URL. |
| `OPENAI_API_KEY` | *(empty)* | Optional; only for `VISION_PROVIDER=openai`. |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | Optional; only for `VISION_PROVIDER=openai`. |
| `VISION_MODEL` | *(provider default)* | Optional model override. DeepSeek default: `deepseek-flash`. OpenAI default: `gpt-6.3-astra`. |
| `VISION_DETAIL` | `auto` | Image detail level: `auto`, `low`, `high` or `original` (provider-dependent). |
| `VISION_WEB_SEARCH_ENABLED` | `true` | DeepSeek only: declare `deepseek_web_search` (web + image search). Set `false` to disable. |
| `VISION_TIMEOUT_SECONDS` | `60` | Provider request timeout. |
| `MAX_IMAGE_BYTES` | `10485760` (10 MiB) | Maximum accepted upload size. |
| `MAX_IMAGE_DIMENSION` | `2048` | Longest side after downscaling. |
| `MAX_IMAGE_PIXELS` | `40000000` | Decoded-pixel safety limit. |
| `IP_LOCATION_ENABLED` | `true` | Infer approximate location from the client IP. |
| `IP_LOCATION_ENDPOINT` | `https://ipwho.is/{ip}` | HTTPS geolocation endpoint; must contain `{ip}`. |
| `IP_LOCATION_TIMEOUT_SECONDS` | `3` | Location lookup timeout. |
| `IP_LOCATION_CACHE_TTL_SECONDS` | `21600` | In-memory cache TTL, keyed by hashed IP. |
| `IP_LOCATION_FALLBACK_TO_SERVER` | `true` | Local/private clients fall back to the server's public IP location (for localhost development). |
| `IP_LOCATION_SELF_ENDPOINT` | `https://ipwho.is/` | Endpoint that locates the caller without an IP argument. |
| `TRUST_PROXY_HEADERS` | `false` | Honour `X-Forwarded-For`; enable only behind a trusted proxy that overwrites it. |
| `GOOGLE_VISION_ENABLED` | `false` | Enable optional Google Cloud Vision visual grounding. |
| `GOOGLE_CLOUD_VISION_API_KEY` | *(empty)* | Google Cloud API key with the Vision API enabled. Never logged. |
| `GOOGLE_VISION_ENDPOINT` | `https://vision.googleapis.com/v1/images:annotate` | Vision annotate endpoint. |
| `GOOGLE_VISION_TIMEOUT_SECONDS` | `5` | Visual-grounding lookup timeout. |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server bind settings for `run.py`. |
| `RUN_REAL_VISION_TEST` | `0` | Set to `1` to opt into the paid integration test. |

### Model identifier note

DeepSeek V4.1 Flash is exposed by the API under the model id **`deepseek-flash`**.
The literal string `deepseek-v4.1` is not the documented API id. The vision guide
states that `deepseek-flash` accepts images; `deepseek-v4-pro` is also listed for
text/tool use. Set `VISION_MODEL` if you need a different vision-capable id.

The application never silently switches models or providers. The app starts even
when the selected provider's key is missing. `/health` reports
`model_configured: false`, and `/analyze` returns a clear `503`.

Reference documentation:

- [DeepSeek Vision guide](https://api-docs.deepseek.com/guides/vision/)
- [DeepSeek Responses API guide](https://api-docs.deepseek.com/guides/responses_api/)
- [DeepSeek Responses API reference](https://api-docs.deepseek.com/api/create-response/)

---

## 6. Run the FastAPI server

```bash
source .venv/bin/activate
python run.py
```

Open:

- Web interface: <http://127.0.0.1:8000/>
- Health check: <http://127.0.0.1:8000/health>
- Interactive API docs: <http://127.0.0.1:8000/docs>

You can also run with Uvicorn directly:

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### API contract

`POST /api/v1/vision/analyze` — `multipart/form-data`

| Field | Type | Required |
|---|---|---|
| `image` | JPEG, PNG or WebP file | Yes |
| `question` | text (max 2000 characters) | Yes |
| `context` | optional explicit grounding override, max 1000 characters (for example precise GPS from a future phone app) | No |
| `device_metadata` | optional wearable capture metadata text (max 250 characters), appended to the model context | No |

Successful response (`200`):

```json
{
  "status": "success",
  "answer": "The sign says ...",
  "model": "deepseek-flash",
  "latency_ms": 1234,
  "context_used": "Approximate location of the user's current connection inferred from the request IP: Addis Ababa, Ethiopia. This is a coarse guess and the photo may be from somewhere else (for example a travel photo). Use it only as a location hint.",
  "image": {
    "format": "PNG",
    "width": 1024,
    "height": 768,
    "size_bytes": 512345,
    "original_format": "PNG",
    "original_width": 1024,
    "original_height": 768,
    "original_size_bytes": 600000,
    "resized": false,
    "orientation_corrected": false
  }
}
```

Error response:

```json
{ "status": "error", "code": "invalid_image", "message": "The file is not a valid image." }
```

| Status | When |
|---|---|
| `400` | Empty/missing question, invalid image content, missing image |
| `413` | Upload exceeds `MAX_IMAGE_BYTES`, or pixel/dimension safety limit |
| `415` | Valid image but unsupported format |
| `422` | Malformed request fields |
| `429` | Provider rate limit |
| `500` | Unexpected error (sanitized; no stack trace) |
| `502` | Provider rejected credentials or failed upstream |
| `503` | Provider not configured / temporarily unavailable |
| `504` | Provider timeout |

`GET /health` returns liveness, the selected provider/model and whether a key is
configured. It never calls the paid API.

When no explicit `context` is sent, the API infers a coarse location from the
request's client IP and includes the hint it used in `context_used`. If location
is disabled or lookup fails, the request still succeeds with `context_used: null`.
An explicit `context` always wins; that field exists for future precise GPS
input from a phone/glasses client, not for end users to fill in.

---

## 7. Use the CLI

The CLI uses the same `VisionEngine` as the API.

```bash
python -m app.cli.main \
  --image /path/to/photo.jpg \
  --question "What is in this image?"
```

The CLI also infers approximate location from the machine's public IP when
available. `--context` remains an optional precise override for developer
testing:

```bash
python -m app.cli.main \
  --image photo.webp \
  --question "What is this place?" \
  --context "Precise location from GPS"
```

Omit `--question` to be prompted interactively:

```bash
python -m app.cli.main --image /path/to/photo.png
```

Print the full structured result as JSON:

```bash
python -m app.cli.main --image photo.webp --question "Read the sign." --json
```

Exit codes: `0` success, `1` analysis/read error, `2` missing or invalid path.

---

## 8. Use the web interface

1. Open <http://127.0.0.1:8000/> (or the `PORT` you configured).
2. Choose or drag a JPEG/PNG/WebP image. A preview appears.
3. Type a question.
4. Press **Analyze image**.
5. Read the answer, model, latency, image details and the automatic location
   hint (shown as **Context** in the result). Simple Markdown (bold text, bullet
   and numbered lists) is rendered safely; all model text is HTML-escaped before
   any formatting is applied.
6. Press **Clear** to reset the form and preview.

There is no location/context input: approximate location is inferred server-side
from the connection and shown in the result metadata.

The page is responsive and works on desktop and mobile widths. It uses no
frontend framework and calls the same API described above. The browser checks
the file type and 10 MB limit for quick feedback; the server enforces the real
limits.

---

## 9. Run the automated tests

All ordinary tests use fake/mocked providers and spend **no API credits**.

```bash
source .venv/bin/activate
pytest
```

Current suite: 155 tests pass, 1 opt-in integration test is skipped. Coverage
includes image validation, provider error mapping, DeepSeek provider selection
and web/image-search tool declaration, config parsing, context handling,
IP-location lookup/caching/privacy, Google Vision grounding parsing/errors,
engine behaviour, API status codes, the CLI, health, static assets, and the
Project 2 mock glasses device/camera/transport/session/CLI.

Test files:

- `tests/test_image_processor.py`
- `tests/test_provider.py`
- `tests/test_deepseek_provider.py`
- `tests/test_config.py`
- `tests/test_engine.py`
- `tests/test_api.py`
- `tests/test_cli.py`
- `tests/test_google_vision.py`
- `tests/test_mock_camera.py`
- `tests/test_mock_glasses.py`
- `tests/test_glasses_transport.py`
- `tests/test_glasses_session.py`
- `tests/test_glasses_cli.py`
- `tests/test_integration_vision.py` (opt-in)

---

## 10. Run the optional real API test

This test makes a real paid request. Only run it when you intend to spend
credits and have a valid key for the selected provider in `.env` or the
environment.

```bash
source .venv/bin/activate
RUN_REAL_VISION_TEST=1 pytest -m integration -q
```

The test is skipped unless both `RUN_REAL_VISION_TEST=1` and the selected
provider's key (DeepSeek by default) are present. It never prints the key.

---

## 11. How API costs are incurred

- Every successful call to `/api/v1/vision/analyze` or the CLI sends one image
  plus your question to the configured model. The provider bills image input as
  tokens, plus text input and output tokens.
- Health checks, startup, unit tests and the skipped integration test make no
  paid calls.
- There is **no** response cache, so asking the same question twice costs twice.
- DeepSeek resizes images for inference and caps image token cost per image;
  larger source images, higher `VISION_DETAIL` levels and longer questions can
  still change total cost. The exact rates live on the provider's pricing page.
- If Google Vision grounding is enabled, each analysis sends the image to Google
  Cloud Vision for two features (Landmark Detection + Web Detection). Current
  pricing lists the first 1,000 units per feature per month as free, then about
  $1.50/1,000 for Landmark Detection and $3.50/1,000 for Web Detection
  ([Cloud Vision pricing](https://cloud.google.com/vision/pricing)). That is a
  small per-image cost but it is a second billable provider.
- DeepSeek's server-side `deepseek_web_search` tool (including image search) is
  not separately billed; only the extra model tokens from search results and
  the final answer are billed. It does add latency. Set
  `VISION_WEB_SEARCH_ENABLED=false` to turn it off.
- Image dimensions, the model, the detail level, optional visual search and
  optional Google Vision grounding are the main cost levers.

---

## 12. Location grounding and answer quality

The product must not ask a glasses wearer to type context. The API therefore
resolves a coarse location automatically:

1. If an explicit `context` was sent by a trusted client (future GPS), use it.
2. Otherwise take the client IP (optionally honouring `X-Forwarded-For` when
   `TRUST_PROXY_HEADERS=true` behind a trusted proxy).
3. Public IPs are looked up via the configured HTTPS geolocation endpoint
   (default `ipwho.is`). Private/loopback IPs are never sent; in local
   development the server can fall back to its own public IP location
   (`IP_LOCATION_FALLBACK_TO_SERVER=true`) so localhost testing still works.
4. The resulting short hint is sent to the vision model as context, and the
   response includes `context_used` so the caller can see what was used.

Privacy: no raw IP is logged; the in-memory cache is keyed by a SHA-256 hash of
the IP; non-public addresses never leave the process; lookup failures are
non-fatal. The geolocation provider does receive the public IP, so operators
must decide whether that third-party request is acceptable. Set
`IP_LOCATION_ENABLED=false` to disable the feature entirely.

### DeepSeek web and image search

The DeepSeek chat app has a **Search** toggle. The API does not search
automatically just because you send an image: the client must declare the
`deepseek_web_search` server tool. DeepSeek's docs state that with
`deepseek-flash`, this tool also performs **image search when the message
contains an image** — the same "Relevant images found" behaviour visible in the
chat app.

When `VISION_WEB_SEARCH_ENABLED=true` (the default), our DeepSeek provider
declares `tools=[{"type": "deepseek_web_search"}]` and adds an instruction to
verify uncertain place/landmark identifications and cite sources. The model
decides whether to search. If the user disables the feature
(`VISION_WEB_SEARCH_ENABLED=false`), the request is visual-only again.

The server search/image search itself is not separately billed; only model
tokens are billed. Search results and citations add tokens and latency. This is
the reason the same API key can produce a better place identification in the
chat app: the chat app had Search turned on, while our original API request had
not declared the tool. Reference: [DeepSeek Web Tools](https://api-docs.deepseek.com/guides/web_tools/).

### Optional Google Cloud Vision grounding

With `GOOGLE_VISION_ENABLED=true` and `GOOGLE_CLOUD_VISION_API_KEY` set, the
processed image is also sent to Google Cloud Vision for **Landmark Detection**
and **Web Detection**. The returned landmark names, best-guess labels and web
entities are reduced to a compact hint and appended to `context_used`; DeepSeek
still writes the final answer. The provider is disabled by default and any
failure is non-fatal (analysis continues without it).

This is the official, supported way to approximate reverse image search.
Google Lens itself has no public API; third-party wrappers are unofficial and
should not be relied on for production. Enabling Google grounding means frames
go to two cloud providers (Google and DeepSeek), so review privacy and billing
before turning it on.

The provider also receives a fixed system instruction to answer only from the
image and supplied context, avoid inventing place/person/product names, and say
when it is uncertain. It is told that location context is the user's
**connection** location, not necessarily the photo's location. A uniquely
recognizable landmark in another country should still be identified, with the
mismatch noted; a less distinctive natural landmark should not be named merely
because it looks similar. For example, an Eiffel Tower photo uploaded from
Ethiopia should still be identified as Paris (with a mismatch note), while a
generic waterfall should not be assigned to a different country without strong
evidence. User context is placed in the user message, not the system
instruction.

This matters for travel: a vision model looking only at pixels can confuse
visually similar landmarks. The same waterfall image was misidentified as a
different African waterfall without location context. IP geolocation is still
coarse (city/country, not GPS) and can be wrong on mobile carriers/VPNs; for
production travel use, combine it with precise device location and Places/
retrieval data. Prompting reduces overconfident guesses but does not eliminate
them.

The web UI renders a small safe subset of Markdown because models commonly
reply with `**bold**` and bullet lists. It escapes all text first, then applies
only bold/italic/code and list formatting, so model output cannot inject HTML.

## 13. Current limitations

- One image per request and no conversation history.
- No streaming responses; the HTTP request waits for the full answer.
- DeepSeek is the default provider. An OpenAI provider is included as an
  alternative behind the same interface; no other provider is included.
- No authentication/rate limiting on the API — it is a local practice project.
  Do not expose it directly to the public internet.
- No persistent storage, analytics or user accounts.
- No Meta Smart Glasses, Meta Wearables Device Access Toolkit, LiveKit, voice,
  video streaming or AI Concierge integration by design.
- Animated/APNG/WebP animations are not treated specially; only the decoded
  still image is analyzed.
- Provider model names change over time; use `VISION_MODEL` to select a
  vision-capable id if the default changes.
- Text extraction/translation is emergent model behaviour, not a dedicated OCR
  pipeline.
- Place/landmark identification from pixels alone is not guaranteed. Web/image
  search is enabled by default with DeepSeek and greatly improves this, but it
  still depends on the model's choice to search. IP geolocation is coarse and
  may be wrong on mobile carriers/VPNs; precise device location and
  Places/retrieval grounding belong to later projects.
- The default IP geolocation provider is a third-party service; its availability
  and terms are outside this project's control.
- Google Cloud Vision grounding is optional, disabled by default, and requires a
  Google Cloud project with billing and the Vision API enabled. It sends the
  image to Google in addition to the vision model provider.

---

## 14. Future wearable integration

`VisionEngine.analyze(image_bytes, question)` has no knowledge of where the
bytes came from. A future smartphone camera, Meta Wearables Device Access
Toolkit frame, simulated wearable or another manufacturer can produce bytes and
call the same engine. No layer above the image processor assumes a file upload.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the extension points.

---

## 15. Project 2 — Mock Meta Glasses Toolkit

The toolkit lives in `app/wearables/` and is documented in
[docs/MOCK_GLASSES.md](docs/MOCK_GLASSES.md).

It provides:

- **Device Abstraction Layer** — `WearableDevice` and `VisionFrameSource`
  protocols. A real Meta DAT adapter can implement the same boundary later.
- **`MockGlassesDevice`** — connect/disconnect, permission requests (camera,
  location, microphone), battery/storage/thermal/wearing status, and capture.
- **`MockCamera`** — cycles through supplied images or generates a synthetic
  frame; can simulate camera failure.
- **Transports** — `InMemoryVisionTransport` (calls `VisionEngine`) and
  `HttpVisionTransport` (posts image + device metadata to the running API).
- **`GlassesSession`** — connect → permission → capture → transmit → disconnect.
- **Simulator CLI** — `python -m app.cli.glasses`.

Quick simulator run:

```bash
# In-process (uses the configured DeepSeek key and may make a paid call)
python -m app.cli.glasses --image "/path/to/photo.jpg" --question "What is this place?"

# Send to an already-running API instead
python -m app.cli.glasses   --image "/path/to/photo.jpg"   --question "What is this place?"   --api-url http://127.0.0.1:8001/api/v1/vision/analyze

# Simulate a denied camera permission (no vision call)
python -m app.cli.glasses --deny-camera
```

Project 2 tests use mocked cameras/transports and spend no API credits. The
toolkit does not include the Meta Wearables Device Access Toolkit; the mock is
the adapter used until hardware and the real SDK are available.

---

This repository is a standalone git project. `mmoja_backend` is not modified by
this project.
