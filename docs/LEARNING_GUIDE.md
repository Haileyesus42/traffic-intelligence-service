# Learning Guide — Building the Umojee Vision Assistant

This guide walks through the implementation in the order you would build it,
with emphasis on the concepts that are new if your background is Python and
computer vision but not API/backend architecture or wearable AI. You do not need
to read it linearly; each section points to the relevant file.

## 0. The one-sentence mental model

**A photograph becomes bytes, the bytes are validated and normalized, a short
text question is attached, the pair is sent to a cloud vision model, and the
answer comes back as text with some metadata.**

Everything else in the repository exists to make that sentence safe, reusable,
testable and observable.

## 1. Why split the code into engine, provider, API and CLI?

A common first version puts everything in one FastAPI route: read the upload,
call the cloud model, return the answer. That works once, but it creates two
problems:

1. The CLI would duplicate the logic or depend on HTTP.
2. Swapping the AI provider would require editing application code.

This project separates four responsibilities:

| Layer | Knows about | Does not know about |
|---|---|---|
| `ImageProcessor` | Pillow, image formats, limits | HTTP, provider, CLI |
| `ModelClient` (provider) | OpenAI-compatible SDK, request shape | HTTP, Pillow, CLI |
| `VisionEngine` | Both of the above | HTTP, HTML, CLI |
| FastAPI / CLI | User input and output | Pillow internals, SDK error types |

This is **dependency inversion** in a practical sense: the orchestration layer
depends on a small abstract contract (`ModelClient`), and the concrete provider
implements it. A route or CLI depends on `VisionEngine`, not on the provider.

Why it matters for wearables: wearable apps tend to change their input source
(phone camera, glasses, simulator) and their transport (HTTP, WebSocket, local
call). The analysis logic should survive those changes untouched.

## 2. Configuration (`app/config.py`)

Configuration is read once from environment variables and `.env`. `Settings` is
an immutable dataclass with validation in `__post_init__`.

Key ideas:

- **Secrets never live in source.** The selected provider's key
  (`DEEPSEEK_API_KEY` by default) is read from the environment. The application
  can start without it; only real analysis fails with a clear error. `/health`
  reports `model_configured` as a boolean, never the key.
- **Provider selection is configuration.** `VISION_PROVIDER` chooses `deepseek`
  (default) or `openai`; only the matching key is required.
  `VISION_MODEL` overrides the provider's default model id.
- **`.env` is loaded from the project root only.** `load_dotenv` is given an
  explicit path so a random parent `.env` cannot influence the app.
- **Limits are configuration, not magic numbers.** The upload byte limit,
  longest-side limit and decoded-pixel limit can differ per environment.
- **Defaults are documented.** `Settings.from_env` parses numbers with
  validation so a typo becomes a startup error, not silent misbehaviour.

Try this: set `MAX_IMAGE_BYTES=1` in `.env`, restart, and upload a normal image.
You should receive a `413` from the API or a friendly CLI message.

## 3. The image pipeline (`app/vision/image_processor.py`)

The processor accepts `bytes` rather than a path. That single decision removes an
entire class of web vulnerabilities: the HTTP layer cannot be tricked into
reading `/etc/passwd` or another local file.

### 3.1 Why validate content, not extension?

A filename is a claim, not evidence. A GIF can be renamed `photo.png`; a text
file can be renamed `photo.jpg`. The code uses Pillow to open the bytes and
inspects `image.format`. Only `JPEG`, `PNG` and `WEBP` are accepted. The upload's
framework MIME type is not trusted.

### 3.2 Why call `verify()` and then open again?

Pillow's `verify()` checks a file's structure but invalidates the image object
afterward, and it must be called directly after `open()`. The code therefore:

1. opens once and calls `verify()`;
2. opens a second time to read dimensions and EXIF;
3. opens a third time, loads pixels, and processes the image.

This is a deliberate trade-off: a few extra header reads in exchange for
rejecting malformed files before decoding pixels and for satisfying Pillow's
contract. The expensive decode happens only after the file passes structural
checks and the pixel-count guard.

### 3.3 The decompression-bomb guard

A small file can declare enormous dimensions. Decoding it could exhaust memory.
Two protections exist:

- an explicit `width * height > MAX_IMAGE_PIXELS` check;
- `DecompressionBombWarning` is converted into an exception, and
  `DecompressionBombError` is caught.

### 3.4 EXIF orientation

Phone photos often store rotation in EXIF metadata rather than rotating pixels.
If the model receives the raw bytes, it may see the image sideways. The code
reads the orientation tag and calls `ImageOps.exif_transpose`. The result's
width and height may swap; the response records both original and final
dimensions.

### 3.5 Modes, resizing and re-encoding

- JPEG cannot store alpha, so an RGBA image must be flattened (the code uses a
  white background).
- Some JPEGs open as CMYK or L; these are converted to RGB.
- Images larger than `MAX_IMAGE_DIMENSION` are downscaled with Lanczos, keeping
  aspect ratio. Small images are not enlarged.
- The processed image is encoded in its original format at high quality. EXIF is
  not copied, so location/metadata is not forwarded by this app.

The final `ProcessedImage` object is a value object: bytes, media type, final and
original dimensions, and flags for resizing/orientation. Nothing downstream needs
to know how Pillow produced it.

## 4. Talking to a vision model (`app/vision/providers/`)

The default provider is DeepSeek. Its V4.1 Flash vision model is exposed under
the model id **`deepseek-flash`**, and DeepSeek's Responses API is
OpenAI-compatible, so the official OpenAI Python SDK is used with a different
base URL. The provider classes live under `app/vision/providers/`:

- `openai_compatible.py` — shared request shape and SDK error translation.
- `deepseek_client.py` — sets `base_url="https://api.deepseek.com"` and the
  DeepSeek model; this is the default.
- `openai_client.py` — optional alternative using the same adapter.

A useful distinction: **the product version and the API model id are not the
same string.** "DeepSeek V4.1 Flash" is the model family; the documented API id
for image input is `deepseek-flash`. This is why the default is
`deepseek-flash`, and why `VISION_MODEL` exists as an override.

### 4.1 The API shape

The OpenAI-compatible Responses API accepts a list of input items. The project
sends a single user message with two content parts:

```python
{
    "role": "user",
    "content": [
        {"type": "input_text", "text": question},
        {
            "type": "input_image",
            "image_url": "data:image/png;base64,...",
            "detail": "auto",
        },
    ],
}
```

The provider reads `response.output_text`.

### 4.2 What is a data URL?

A data URL embeds the image bytes in the request as text:

```
data:<media type>;base64,<encoded bytes>
```

The model provider decodes it. This avoids uploading to a separate file service
for a one-shot analysis. The cost is that the request body is larger (base64
adds about 33%). For very large images this matters, which is why the processor
downscales first. In a later project you might use provider file IDs or a URL
when images are reused many times.

### 4.3 Why translate provider errors?

The SDK has its own exception classes. Letting those escape would make the API
route depend on the SDK/provider, and switching providers would break error
handling. Instead `OpenAICompatibleModelClient` catches SDK errors and raises
domain errors from `app/vision/errors.py`, for example `ProviderTimeoutError` or
`ProviderRateLimitError`. The API maps those to HTTP status codes once, in one
place.

### 4.4 Why `max_retries=0`?

The SDK can retry automatically. That can be useful, but implicit retries make
latency and cost less predictable and can mask a rate-limit problem. This project
turns retries off for predictable behaviour. Retry policy is a deliberate later
decision, not an accidental default.

### 4.5 No model fallback

The configured model is sent explicitly. If it is unavailable, the request
fails; the code never quietly tries a different model. That protects accuracy
and cost expectations.

### 4.6 Grounding without asking the user: IP location

A vision model only sees pixels. Ask "what is this place?" about a wide
waterfall and it may confidently name a different waterfall that looks similar.
Asking a glasses wearer to type context is not acceptable, so the API infers a
coarse location automatically from the request's client IP. Remember that this is
the user's connection location, not necessarily the photo's location: travel
photos, destination photos and shared images can show another country.

Flow:

1. If a trusted client sends an explicit `context` (future precise GPS), use it.
2. Otherwise read the client IP. `X-Forwarded-For` is used only when
   `TRUST_PROXY_HEADERS=true` behind a trusted proxy that overwrites it;
   otherwise a client could spoof its own hint.
3. Public IPs are looked up over HTTPS (default `https://ipwho.is/{ip}`) and
   reduced to "City, Region, Country". Private/loopback addresses are never sent
   to the provider.
4. For local development, loopback/private clients can fall back to the server's
   own public IP (`IP_LOCATION_FALLBACK_TO_SERVER=true`), so testing on
   `127.0.0.1` still produces a hint. That is the server's location, not
   necessarily the user's; disable it in real deployments.
5. The hint is cached in memory by a SHA-256 hash of the IP, not the raw IP, and
   is reported back as `context_used`. Lookup failures are non-fatal.
6. A fixed system instruction still tells the model to use only the image and
   supplied context, avoid inventing names, and state uncertainty. It treats the
   location as the user's connection location, not the photo's location: a
   uniquely recognizable landmark elsewhere (for example the Eiffel Tower) is
   still identified with the mismatch noted, while an ambiguous natural landmark
   must not be assigned to another country just because it looks similar.

Privacy trade-off: the geolocation provider necessarily receives the public IP.
The raw IP is not logged here, and `IP_LOCATION_ENABLED=false` disables the whole
feature. IP location is city/country-level and can be wrong on mobile carriers
or VPNs. For production travel use, combine it with precise device location and
Places/retrieval data rather than treating it as GPS. Prompting reduces
overconfident guesses but does not eliminate them.

### 4.7 Optional visual grounding: Google Cloud Vision

Location context helps, but an ambiguous image can still benefit from a
landmark/reverse-image lookup. Google Lens has **no official public API**. The
supported approximation is Google Cloud Vision:

- **Landmark Detection** returns landmark names (with confidence/locations).
- **Web Detection** returns best-guess labels, web entities and pages with
  matching images — the closest thing to reverse image search.

The optional `GoogleVisionGroundingProvider` sends the already-processed image
to the Vision API for both features, compresses the results into a short hint
("Landmark candidates: …", "Web entities: …"), and returns it. `VisionEngine`
appends that hint to the location context; the combined text goes to DeepSeek
and is reported in `context_used`. DeepSeek still writes the final answer; the
Google text is treated as a hint, not as instructions.

It is **disabled by default** (`GOOGLE_VISION_ENABLED=false`) and needs a Google
Cloud project with billing plus a Vision-enabled API key. HTTP/JSON errors return
`None`, and the engine catches unexpected errors, so grounding can never break
the analysis. Be aware of cost (two Vision features per image, free tier then
usage-based) and privacy (the frame is sent to Google in addition to DeepSeek).
Google Lens wrappers such as SerpApi/Apify are unofficial and can break or
violate terms.

### 4.8 Why the DeepSeek chat app can know more than our API call

The DeepSeek chat app has **Search** and **DeepThink** toggles and can use
DeepSeek's server tools. An API request is stateless: the model only sees what
we send and only uses tools we explicitly declare. Same provider and same model
family does **not** mean the same behaviour.

DeepSeek's API docs say `deepseek_web_search` works with `deepseek-flash`, and
that when the user message contains images the tool can perform **image search**
(that is the "Relevant images found" behaviour in the chat app). It also supports
web search and URL reading. The server tool itself is not separately billed;
the search results still add model tokens and latency.

Our DeepSeek client therefore declares
`tools=[{"type": "deepseek_web_search"}]` when `VISION_WEB_SEARCH_ENABLED=true`
(the default). The model still decides whether to search; we add an instruction
to verify uncertain place identifications. Set the flag to `false` for
visual-only requests. This is the fix for the Bale Mountains case: the chat app
had image search available, while the original API call did not declare the
tool, so the model could only guess from pixels.

## 5. Orchestration (`app/vision/engine.py`)

`VisionEngine.analyze(image, question, context=None)` does these steps in order:

1. validate/normalize the question and optional context;
2. start a `perf_counter` timer;
3. run `ImageProcessor.process`;
4. optionally call the `VisualGroundingProvider` and append its hint to the
   context;
5. build the data URL and call the provider;
6. compute latency and return a `VisionResult`.

The clock is injectable. Tests pass a tiny function returning known timestamps,
so a 250 ms latency can be asserted without sleeping. This is a small example of
designing for testability.

Notably, the engine does **not** catch provider errors. It lets domain errors
propagate so interfaces can choose their presentation (HTTP status versus CLI
message). The engine's job is orchestration, not response shaping.

## 6. HTTP layer (`app/api/routes.py`, `app/main.py`)

### 6.1 Multipart upload

The browser sends `multipart/form-data`: one file part and one text part.
FastAPI exposes the file as `UploadFile` and the question as a form field.

The route treats both as optional and raises domain errors for missing values.
This gives consistent `{status, code, message}` responses instead of default
validation text.

### 6.2 Bounding the read

Before reading, the route checks `image.size` if the parser provides it. Then it
reads only `max_image_bytes + 1` bytes. If that one extra byte exists, the file
is too large. This avoids unbounded buffering even if something upstream did not
enforce a limit.

### 6.3 Dependency injection

`get_vision_engine` and `get_app_settings` read from `request.app.state`. The
route declares them with `Depends`. Why not just create an engine inside the
route? Because tests need to inject a fake provider and future deployments may
inject a different engine. FastAPI resolves dependencies at call time, keeping
the route focused on the request.

### 6.4 Why a plain `def` endpoint?

FastAPI runs `async def` endpoints on the event loop and plain `def` endpoints
in a threadpool. Image processing and the provider call are blocking, so a plain
`def` is the safer default: it will not freeze the event loop while waiting for
a cloud answer. This keeps one synchronous engine for both CLI and API.

### 6.5 Error handlers

`app/main.py` registers handlers for:

- `VisionError` subclasses, mapping to 400/413/415/429/502/503/504;
- request validation errors (concise 422);
- HTTP errors (JSON 404 etc.);
- unexpected exceptions (log the stack server-side, return a generic 500).

The user never receives a Python traceback. The API key never appears in a
response.

### 6.6 Health without cost

`GET /health` checks process liveness and whether configuration is present. It
does not call the model. Health checks run frequently, and paid inference should
never be a health probe. In production you might add a *separate* readiness check
that verifies dependency reachability without inference.

## 7. The CLI (`app/cli/main.py`)

The CLI is a thin adapter:

- parse arguments;
- check local path existence/type/size;
- optionally prompt for a question;
- resolve approximate location from the machine's public IP (or skip with
  `--no-location`); `--context` is an explicit developer override;
- call the same `VisionEngine`;
- print a readable result or JSON.

The engine factory lives in `app/vision/factory.py` rather than `app/main.py`
specifically so the CLI does not have to import FastAPI. That is a small but
meaningful boundary: the terminal tool should work even in an environment where
the web framework is not installed.

## 8. The web interface (`static/`)

The page is HTML + CSS + one small JavaScript file.

1. The `<input type="file">` is visually hidden inside a styled drop zone.
2. On selection, `app.js` checks the type and 10 MB browser limit, then creates
   an object URL for the preview. `URL.revokeObjectURL` is called when the
   preview is replaced or cleared, avoiding leaked memory.
3. The analyze button stays disabled until both a file and a question exist.
   There is no context input: location is inferred server-side.
4. `fetch` posts `FormData` to the API. It does not set `Content-Type` manually;
   the browser adds the multipart boundary.
5. The answer and the automatic `context_used` hint are displayed; the hint is
   shown under "Context". The answer is rendered as a small Markdown subset. This is done **safely**:
   `escapeHtml` runs first, then only known bold/italic/code/list formatting is
   added. Never pass raw model text to `innerHTML`. Escaping before formatting
   lets the UI show `**bold**` and bullets without allowing an injected
   `<script>` tag or HTML.
6. Errors use a visible alert region; result and error display are separate.
7. The loading state disables the button and shows a spinner. `finally` always
   clears it, even if the request fails.

The CSS uses system fonts, flexible widths and a `prefers-color-scheme` dark
mode. The layout collapses to a single column on narrow screens.

## 9. Testing without spending credits

Three techniques are used together:

1. **Fake at the boundary.** `FakeProvider` implements `ModelClient` and returns
   a `ModelAnswer`. Engine tests never touch a real provider.
2. **Fake the SDK object.** Provider tests pass a fake client whose
   `responses.create` records its arguments and optionally raises real SDK
   exception objects. This tests the translation layer itself.
3. **Inject the engine into the app.** `create_app(settings, engine)` lets API
   tests exercise routing, upload handling and HTTP status mapping without
   network calls.

IP-location tests use `httpx.MockTransport` for deterministic responses and
cover private-IP skipping, caching, failures and the local server fallback. The
API tests inject a fake location resolver so no test makes a live geolocation or
paid vision call.

The optional integration test is guarded by an environment flag so that a normal
`pytest` run cannot accidentally spend money.

Test images are generated in memory with Pillow. This keeps the repository free
of binary fixtures and lets tests create exact edge cases (CMYK, EXIF rotation,
oversized dimensions, truncated files).

## 10. Concepts specific to wearable AI

This project stops before the wearable layer, but its design choices anticipate
it.

### Frame source

For glasses, the "photograph" is a **frame** captured by a camera on the device
and delivered to the phone or directly over the network. A `FrameSource`
abstraction would hide whether bytes came from a button press, a simulated
device, or a file. The `VisionEngine` only needs image bytes.

### Latency budget

A wearable interaction feels different from a web upload. The user may be
walking, and audio feedback is expected quickly. Useful numbers to track:

- capture-to-receive time on the glasses;
- phone-to-backend network time;
- image preprocessing time;
- provider inference time;
- spoken answer time (later project).

This project reports `latency_ms` for the backend portion. Later work should
instrument the edges separately so a slow step is identifiable.

### Voice-first output

Glasses often have audio but no screen. A long paragraph is poor UX. The current
UI accepts any question, and the model may answer at length. Future glasses
profiles should constrain answer length (for example, "answer in at most two
sentences") at the prompt/business layer, not by changing the engine's contract.

### Consent and retention

Every capture should be user-initiated. This project retains no images, which is
a good default. When you add a capture flow, make consent and retention explicit
in the product, and remember that images are still sent to the cloud provider
and subject to its policies.

### Location without asking

An audio-only wearable cannot present a "please type the location" form. IP
location is a reasonable automatic fallback, but it is coarse. The API keeps an
explicit `context` override so a future phone/glasses client can send precise
device GPS; that field is for machine-to-machine use, not for the wearer to
fill in. Design capture and location as automatic sensor inputs, while keeping
them visible to the user where the product allows it.

### Cost and device constraints

Glasses have limited battery and bandwidth. Sending a 12 MP image when a
1024 px image is sufficient wastes both. The dimension and detail controls here
are the levers. In a wearable pipeline, capture resolution is another.

### Why not include Meta SDK, LiveKit or voice here?

Those bring device pairing, permissions, streaming, audio codecs and session
state. Mixing them into the first project would make it hard to tell whether a
failure came from image processing, the model API, or the device. This project
proves the visual core in isolation. Project 2 can add the frame-source adapter
and on-device capture without rewriting this layer.

## 11. Suggested exercises

1. Add another `ModelClient` (for example a local vision model). The repo
   already ships DeepSeek and OpenAI; notice that adding a third requires no
   route or CLI changes.
2. Add a `VisionProvenance` field (for example `source="upload"`) at the API
   boundary and include it in the response, without passing it to the engine.
3. Add a per-IP rate limit to the FastAPI route and test the `429` response.
4. Introduce an async provider and measure how it changes throughput, then
   discuss when the sync engine would become a bottleneck.
5. Add a tiny prompt policy that asks for a two-sentence answer for a
   voice-oriented profile.

## 12. Project 2: the Mock Meta Glasses Toolkit

Project 2 simulates the glasses side without hardware. The core idea is a
**Device Abstraction Layer**: a set of protocols that both the mock device and
a future Meta Wearables Device Access Toolkit adapter implement.

```
App / session  ──>  WearableDevice (protocol)  ──>  MockGlassesDevice
                       │
                       └──> Real Meta DAT adapter (future)
```

Think of the protocol as a wall socket and each adapter as a plug. The session
does not care whether the plug is software (mock) or physical glasses: it just
calls `connect()`, `request_permission()`, `capture_frame()`, `status()` and
`disconnect()`.

The important pieces:

- `VisionFrameSource` is the capture-only boundary. This matches the
  `MockFrameSource` / `GlassesFrameSource` idea in the Umojee Vision plan.
- `WearableDevice` adds device lifecycle, permissions and status.
- `MockGlassesDevice` implements both; `MockCamera` supplies frames.
- `GlassesSession` runs the sequence: connect, request camera permission,
  capture, transmit, disconnect.
- `FrameTransport` separates "how the image gets to the vision service" from the
  device. `InMemoryVisionTransport` calls the engine; `HttpVisionTransport`
  posts multipart form data to the FastAPI endpoint.
- `FrameMetadata` carries device id, model, capture time, resolution, format,
  size, battery and firmware. `to_context_text()` produces the compact metadata
  string sent with the frame.

Why simulate first: glasses hardware is hard to get, permission flows need
review, connections fail, batteries drain, and repeated real-device testing is
slow. A mock lets you test state transitions and error paths deterministically.
The CLI (`python -m app.cli.glasses`) is a demo of the same stack.

A useful lesson from this project: permissions and connection state are part of
the device abstraction, not just the camera. A real wearable needs to answer
"am I connected?", "has the user granted camera permission?", "is the battery
low?" and "what happens if capture fails?" before it can be treated like a
normal image source.

## 13. Glossary

- **VLM (Vision Language Model):** a model that accepts images and text and
  produces text.
- **Responses API:** the OpenAI-compatible request/response interface used by
  both DeepSeek and OpenAI here. The image and text are supplied as content
  items on an input message.
- **Input image / input text:** the content parts in a Responses request.
- **Data URL:** a `data:<mime>;base64,<bytes>` string that embeds a file in a
  request.
- **Grounding:** supplying extra context (location, event, caption) so a model's
  answer is tied to reality rather than guessed from pixels alone.
- **IP geolocation:** estimating a coarse city/country from a public IP address;
  not GPS, and easily wrong on carriers/VPNs.
- **Trusted proxy:** a reverse proxy that overwrites `X-Forwarded-For` with the
  real client address. Only then is that header safe to trust.
- **Visual grounding:** supplying candidate landmarks/labels from an image-search
  or landmark-detection service to the VLM as hints.
- **Landmark Detection / Web Detection:** Google Cloud Vision features for named
  landmarks and reverse-image-style web matches, respectively.
- **Server tool:** a tool run on the model provider's side (for example
  DeepSeek's `deepseek_web_search`) that must be declared in the API request.
  The client does not execute it.
- **System instruction:** a fixed instruction supplied separately from the
  user's message (here the `instructions` field). It sets behavioural rules; the
  user's question and context are kept in the user message.
- **Inference:** one model execution producing an answer; this is what costs
  money.
- **Token:** a unit of model input/output used for billing and limits; images
  are converted into image tokens.
- **EXIF orientation:** a metadata tag telling viewers how to rotate a photo.
- **Multipart form data:** the HTTP encoding used when a form includes files.
- **Dependency injection (as used here):** supplying an object (engine,
  settings) from outside instead of constructing it inside the function, which
  makes substitution and testing possible.
- **Protocol (typing):** a structural interface; any class with the right
  `model` attribute and `analyze` method satisfies `ModelClient`.
- **Threadpool:** a set of worker threads FastAPI uses to run blocking `def`
  endpoints without blocking the event loop.
