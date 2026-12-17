# Umojee Vision Assistant

Project 1 of the **Umojee Vision Engine**: a small, self-contained AI visual
assistant. A user selects a photograph, asks a natural-language question about
it, and receives an answer from a cloud Vision Language Model.

This repository is deliberately independent of Meta Smart Glasses, the Umojee
mobile app, LiveKit, voice recognition and the AI Concierge. It exists to prove
the visual-intelligence component in isolation before it is integrated into
`mmoja_backend`.

---

## 1. What it does

- Upload or select a JPEG, PNG or WebP image through a web page or the CLI.
- Ask any natural-language question about the image.
- Send the processed image and question to the OpenAI **Responses API** using a
  vision-capable model.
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
   MODEL CLIENT  ── OpenAIModelClient
         │
     OPENAI API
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
| Configuration | `app/config.py` | Read and validate environment settings. Secrets never leave this module. |
| Domain errors | `app/vision/errors.py` | Provider-independent error types mapped to HTTP statuses. |
| Response models | `app/vision/models.py` | Pydantic result, image metadata and health models. |
| Image processor | `app/vision/image_processor.py` | Content validation, orientation correction, mode normalization, downscaling and re-encoding. |
| Provider contract | `app/vision/providers/base.py` | `ModelClient` protocol and `ModelAnswer` value object. |
| OpenAI adapter | `app/vision/providers/openai_client.py` | Responses API call, base64 image input and SDK-error translation. |
| Vision engine | `app/vision/engine.py` | Validate question, preprocess image, call provider, measure latency, return structured result. |
| Engine factory | `app/vision/factory.py` | Wire the default engine from configuration (shared by API and CLI). |
| API routes | `app/api/routes.py` | Upload handling, question validation, dependency injection. |
| Application | `app/main.py` | FastAPI app, health endpoint, error handlers, static web UI. |
| CLI | `app/cli/main.py` | Terminal interface using the same `VisionEngine`. |
| Web UI | `static/` | Vanilla HTML/CSS/JS upload, preview, analyze and reset flow. |
| Server entry | `run.py` | Starts Uvicorn using environment settings. |

---

## 4. Installation on Linux

Requirements: Python 3.11+ (developed and tested on Python 3.12) and network
access to install dependencies and reach the OpenAI API.

```bash
cd umojee-vision-lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set OPENAI_API_KEY (see below)
```

Pillow wheels usually include WebP support. If your platform lacks it, install a
Pillow build with WebP enabled.

---

## 5. Environment configuration

Copy `.env.example` to `.env`. Never commit `.env`; it is listed in
`.gitignore`.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | *(empty)* | Required for real inference. Never logged or returned. |
| `OPENAI_VISION_MODEL` | `gpt-6.3-astra` | Vision-capable model used with the Responses API. |
| `OPENAI_VISION_DETAIL` | `auto` | Image detail level: `auto`, `low`, `high` or `original` (model-dependent). |
| `OPENAI_TIMEOUT_SECONDS` | `60` | Provider request timeout. |
| `MAX_IMAGE_BYTES` | `10485760` (10 MiB) | Maximum accepted upload size. |
| `MAX_IMAGE_DIMENSION` | `2048` | Longest side after downscaling. |
| `MAX_IMAGE_PIXELS` | `40000000` | Decoded-pixel safety limit. |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Server bind settings for `run.py`. |
| `RUN_REAL_OPENAI_TEST` | `0` | Set to `1` to opt into the paid integration test. |

The default model name comes from the current official vision guide; model
names change over time. If your account uses a different vision-capable model,
set `OPENAI_VISION_MODEL` accordingly. The application never silently switches
models or providers.

The app starts even when `OPENAI_API_KEY` is missing. `/health` reports
`model_configured: false`, and `/analyze` returns a clear `503`.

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

Successful response (`200`):

```json
{
  "status": "success",
  "answer": "The sign says ...",
  "model": "gpt-6.3-astra",
  "latency_ms": 1234,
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

`GET /health` returns liveness and whether a key is configured. It never calls
the paid API.

---

## 7. Use the CLI

The CLI uses the same `VisionEngine` as the API.

```bash
python -m app.cli.main \
  --image /path/to/photo.jpg \
  --question "What is in this image?"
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

1. Open <http://127.0.0.1:8000/>.
2. Choose or drag a JPEG/PNG/WebP image. A preview appears.
3. Type a question.
4. Press **Analyze image**.
5. Read the answer, model, latency and image details.
6. Press **Clear** to reset the form and preview.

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

Current suite: 62 tests pass, 1 opt-in integration test is skipped. Coverage
includes image validation, provider error mapping, engine behaviour, API status
codes, the CLI, health and static assets.

Test files:

- `tests/test_image_processor.py`
- `tests/test_provider.py`
- `tests/test_engine.py`
- `tests/test_api.py`
- `tests/test_cli.py`
- `tests/test_integration_openai.py` (opt-in)

---

## 10. Run the optional real API test

This test makes a real paid request. Only run it when you intend to spend
credits and have a valid key in `.env` or the environment.

```bash
source .venv/bin/activate
RUN_REAL_OPENAI_TEST=1 pytest -m integration -q
```

The test is skipped unless both `RUN_REAL_OPENAI_TEST=1` and `OPENAI_API_KEY`
are present. It never prints the key.

---

## 11. How API costs are incurred

- Every successful call to `/api/v1/vision/analyze` or the CLI sends one image
  plus your question to the configured model. The provider bills image input as
  tokens, plus text input and output tokens.
- Health checks, startup, unit tests and the skipped integration test make no
  paid calls.
- There is **no** response cache, so asking the same question twice costs twice.
- Larger images and higher `OPENAI_VISION_DETAIL` levels can cost more. The
  application downscales images above `MAX_IMAGE_DIMENSION` (default 2048) and
  defaults to `detail=auto`, but you should review current provider pricing and
  the image-cost calculator before sending large volumes.
- Image dimensions, the model and the detail level are the main cost levers.

---

## 12. Current limitations

- One image per request and no conversation history.
- No streaming responses; the HTTP request waits for the full answer.
- Single-provider implementation (OpenAI). The interface is replaceable, but no
  other provider is included.
- No authentication/rate limiting on the API — it is a local practice project.
  Do not expose it directly to the public internet.
- No persistent storage, analytics or user accounts.
- No Meta Smart Glasses, Meta Wearables Device Access Toolkit, LiveKit, voice,
  video streaming or AI Concierge integration by design.
- Animated/APNG/WebP animations are not treated specially; only the decoded
  still image is analyzed.
- The default model name may need to be changed as provider model names evolve.
- Text extraction/translation is emergent model behaviour, not a dedicated OCR
  pipeline.

---

## 13. Future wearable integration

`VisionEngine.analyze(image_bytes, question)` has no knowledge of where the
bytes came from. A future smartphone camera, Meta Wearables Device Access
Toolkit frame, simulated wearable or another manufacturer can produce bytes and
call the same engine. No layer above the image processor assumes a file upload.
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the extension points.

This repository is a standalone git project. `mmoja_backend` is not modified by
this project.
