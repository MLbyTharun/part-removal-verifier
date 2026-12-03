# Part Removal Verification

A production-oriented Python pipeline that verifies whether one or more parts
have actually been removed from an assembly. It works on **local video files**,
**webcams**, and **RTSP/HTTP streams**, and combines:

- **Anchor-tracked YOLO detections** for cheap, continuous temporal evidence.
- **Zoomed, sharp before/after crops** so a small local VLM can inspect the
  relevant mounting area instead of a tiny part in a full frame.
- **Synchronous or asynchronous VLM double confirmation**: local files wait per
  attempt for deterministic retries, while live capture never blocks on HTTP
  latency.

The central rule is deliberately strict:

> `CONFIRMED_REMOVED` requires a stable temporal YOLO absence window **and** a
> confident VLM `removed` verdict on the same zoomed mounting area. Anything
> ambiguous stays `UNCERTAIN`; the system does not guess.

---

## Contents

- [Why this design works](#why-this-design-works)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Configuration](#configuration)
- [VLM server examples](#vlm-server-examples)
- [Mapping YOLO classes](#mapping-yolo-classes)
- [Running the verifier](#running-the-verifier)
- [Tuning guide](#tuning-guide)
- [Output artifacts](#output-artifacts)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations and operational notes](#limitations-and-operational-notes)

---

## Why this design works

### Small parts: zoom into the anchor, not the whole frame

A full 1080p frame may contain a 20-pixel screw. Even a good VLM can miss it.
The pipeline detects a larger, stable **anchor** (the bracket, housing, or
mounting area) and crops a padded region around that anchor. The VLM sees two
close-ups of the same mounting area, not the whole scene.

### Moving cameras: absence is only meaningful when the anchor is visible

If a camera pans away, the part disappears from detections but was not removed.
The state machine therefore ignores a frame completely when:

- The mapped anchor is not detected.
- The anchor is too small.
- The anchor crop is too blurry.
- The combined area of configured hand/tool occluders covers too much of the
  padded anchor crop.

Ignored frames do not increment the removal counter and do not reset a locked
`PRESENT` state. Partially accumulated evidence expires when the next
qualifying frame arrives after a gap longer than `MAX_WINDOW_GAP_SEC`, so a
single glitch frame after a long pan-away cannot complete an old window. This
is the key moving-camera safety rule. A VLM job is only created after a run of
clean, sharp, unobstructed frames in which the anchor is visible but the part
is not.

### Double confirmation

| Temporal YOLO evidence | VLM result | Result |
|---|---|---|
| `MIN_ABSENT_FRAMES` clean absence frames | `removed`, confidence ≥ `VLM_MIN_CONFIDENCE` | `CONFIRMED_REMOVED` |
| Clean absence frames | `present` | Disagreement logged; return to `PRESENT` |
| Clean absence frames | `uncertain`, low confidence, timeout, malformed JSON | `UNCERTAIN`; retry after cooldown and fresh evidence |

A VLM call can never create a candidate on its own, and a YOLO absence window
can never produce `CONFIRMED_REMOVED` without an agreeing VLM answer.

### File determinism and live performance

VLM HTTP calls run in a background thread pool. For webcams and RTSP/HTTP
streams, the capture loop only submits jobs and polls completed futures, so
inference never builds up behind HTTP latency. A lightweight grabber thread
also drains the live capture continuously and keeps only the newest frame,
preventing OpenCV's internal queue from adding multi-second lag.

Local video files default to **synchronous** VLM waiting: after a frame
dispatches a job, the result is applied before the next frame is read. This
makes offline runs deterministic and lets a later frame retry an `UNCERTAIN` or
VLM-`PRESENT` result. Use `--async-vlm` for faster offline throughput if you do
not need in-video retries; the CLI drains all in-flight jobs at EOF either way.

---

## Architecture

```text
 VideoCapture / RTSP / webcam
              │
              ▼
      Ultralytics YOLO
   (optional ByteTrack IDs)
              │ normalized detections
              ▼
   Anchor selection + part association
              │
              ▼
      Anchor quality gate
  size · sharpness · occlusion
       │ usable          │ ignored
       ▼                 ▼
  State machine       no state change
  per part class      no removal count
       │
       │ after MIN_ABSENT_FRAMES clean frames
       ▼
  Sharpest before + after crops
       │
       ├── events.jsonl / attempt crops
       │
       ▼
  Background VLM worker (OpenAI-compatible API)
       │
       ▼
  Strict JSON parser → fusion → CONFIRMED / PRESENT / UNCERTAIN
```

### States

```text
UNKNOWN
  │ anchor + part stable for MIN_PRESENT_FRAMES
  ▼
PRESENT ─────────────── part visible again ──────────────┐
  │ part missing for MIN_ABSENT_FRAMES                    │
  ▼                                                       │
CANDIDATE_REMOVED                                         │
  │                                                       │
  ▼                                                       │
VERIFYING ── VLM present ─────────────────────────────────┤
  │                                                       │
  ├── VLM removed + confidence ≥ threshold → CONFIRMED_REMOVED
  │
  └── VLM uncertain / timeout / low confidence → UNCERTAIN
                                                          │
                              part visible again ─────────┘
                              or retry after cooldown + fresh
                              clean absence frames → VERIFYING
```

`CANDIDATE_REMOVED` is a short-lived state used in the event stream. The same
observation immediately transitions to `VERIFYING` when the VLM job is queued.

### Important implementation details

- The pipeline tracks one logical part per configured YOLO **part class name**.
  Multiple different parts are handled independently. If you need to track two
  identical physical parts separately, expose distinct class names in the YOLO
  model.
- A part is considered visible when its center is inside the padded anchor box
  or at least 10% of the part box overlaps that padded area.
- Sharpness is Laplacian variance of the padded anchor crop after resizing it
  to a fixed 256 px reference width. A globally sharp frame with a blurred
  mounting area is still rejected, and the threshold stays comparable as the
  camera moves closer or farther away.
- Occlusion is the union coverage of all configured occluder boxes over the
  padded anchor crop, so a hand plus a tool cannot bypass the limit by each
  covering only a small area.
- The stored "before" image is the sharpest crop from the baseline window. It
  is refreshed during `PRESENT` only when a new crop is at least 10% sharper,
  avoiding image churn.
- The "after" image is the sharpest crop from the triggering absence window.
  Event frame indices/timestamps use the current triggering observation while
  `before_frame_index` / `after_frame_index` continue to identify the sharpest
  crops.
- Configured part, anchor, and occluder class names are checked against
  `model.names` at detector startup. A typo fails fast instead of producing
  `anchor_not_visible` forever.
- Every VLM request interleaves explicit `Image 1 (BEFORE...)` and
  `Image 2 (AFTER...)` labels directly before each image, which is much more
  reliable for small 2B–4B local models.
- Attempts are never overwritten: each one has its own `attempt_NNN/` folder.

---

## Requirements

### Runtime

- Python 3.10 or newer.
- An existing Ultralytics YOLO `.pt` or `.onnx` model. **The application never
  downloads or trains weights.**
- A YOLO model whose class names include:
  - Every part class in `PART_ANCHOR_MAP`.
  - Every mapped anchor class.
  - Optionally, occluder classes.

  These names are validated against `model.names` during detector startup.
- A vision-capable model exposed through an OpenAI-compatible
  `/chat/completions` endpoint. The VLM must accept multiple `image_url` image
  parts interleaved with text in one user message. Local servers may run with
  authentication disabled; leave `VLM_API_KEY` empty in that case.
- OpenCV with GUI support only if you use `--show`. Headless servers should use
  `opencv-python-headless` instead of `opencv-python`.

### Python dependencies

Runtime and pytest dependencies are listed in `requirements.txt`:
Ultralytics, OpenCV, NumPy, python-dotenv, HTTPX, `lap` (ByteTrack assignment),
`onnxruntime` (`.onnx` inference), and pytest. Installing Ultralytics also
installs PyTorch, which is why CPU-only setup is supported but initial
installation can be large. If you need GPU ONNX inference, replace
`onnxruntime` with the matching `onnxruntime-gpu` build for your CUDA version.

---

## Installation

```bash
cd /path/to/this/project

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt

# Optional: install the `part-removal` console command and package metadata.
pip install -e . --no-deps

cp .env.example .env
```

Place your existing YOLO weights at the path configured by
`YOLO_MODEL_PATH`, or edit `.env` to point to them. Do not commit `.env` or
weights/artifacts; `.gitignore` already excludes the common cases.

Validate without loading a model:

```bash
python -m part_removal --validate-config --env .env
```

`--validate-config` checks the environment file, numeric ranges, URL format,
and class mapping structure. It deliberately does **not** load YOLO or contact
the VLM. If the model file does not exist yet it prints a warning but still
passes structural validation; runtime startup will later fail with a clear
`YOLO_MODEL_PATH` error until weights are present.

If you use `--show`, use `opencv-python` rather than the headless package. On a
headless machine, omit `--show`.

---

## Configuration

All values come from the `.env` file. Never hardcode credentials or local
paths. `.env.example` is the fully documented template.

Relative paths are resolved from the directory you run the command in, not from
the `.env` file’s directory.

### YOLO

| Variable | Default | Purpose |
|---|---:|---|
| `YOLO_MODEL_PATH` | required | Existing `.pt` or `.onnx` Ultralytics weights. |
| `YOLO_DEVICE` | `auto` | `auto`, `cuda`, `mps`, or `cpu`. |
| `YOLO_CONF_THRESHOLD` | `0.35` | Minimum detection confidence. |
| `YOLO_IOU_THRESHOLD` | `0.45` | NMS IoU threshold. |
| `YOLO_USE_TRACKER` | `true` | Use Ultralytics ByteTrack persistent tracking. |
| `PART_ANCHOR_MAP` | required | JSON object mapping each part class name to its anchor class name. |
| `OCCLUDER_CLASSES` | empty | Optional comma-separated hand/tool classes; empty disables occlusion checks. |

### VLM

| Variable | Default | Purpose |
|---|---:|---|
| `VLM_BASE_URL` | required | OpenAI-compatible base URL; `/chat/completions` is appended if needed. |
| `VLM_API_KEY` | empty | Optional real key or placeholder. Empty omits the `Authorization` header for no-auth local servers. |
| `VLM_MODEL` | required | Server-side vision model name. |
| `VLM_TIMEOUT_SEC` | `30` | Total HTTP timeout for one verification. |
| `VLM_MIN_CONFIDENCE` | `0.75` | Required confidence for accepting VLM `removed` or `present`. |
| `VLM_REASONING_EFFORT` | empty | Optional field sent only when non-empty. |
| `VLM_MAX_TOKENS` | `512` | Completion-token cap. If omitted while reasoning is enabled, the default becomes `2048`. |
| `VLM_MAX_IMAGE_EDGE` | `768` | Downscale crops whose longest edge exceeds this value; `0` disables resizing. |

The API key is never printed or written to event files; the configuration
summary shows `***` or `<empty>`. `VLM_MAX_TOKENS` must leave room for hidden
reasoning plus the final JSON object. Reasoning/thinking models often need
`2048` or more; a truncated response safely becomes `UNCERTAIN`, but it cannot
confirm a removal.

### Frame quality and temporal thresholds

| Variable | Default | Purpose |
|---|---:|---|
| `MIN_SHARPNESS` | `80.0` | Laplacian variance threshold on the padded anchor crop, scale-normalized to 256 px width. |
| `MIN_ANCHOR_BOX_PX` | `48` | Minimum anchor crop width and height in pixels. |
| `MAX_OCCLUSION_OVERLAP` | `0.15` | Maximum fraction of the padded anchor crop covered by the union of all occluders. |
| `CROP_PADDING_RATIO` | `0.15` | Padding around anchor for quality and VLM crops. |
| `MIN_PRESENT_FRAMES` | `5` | Consecutive usable frames required to lock `PRESENT`. |
| `MIN_ABSENT_FRAMES` | `6` | Consecutive usable missing-part frames required to verify. |
| `VERIFY_COOLDOWN_SEC` | `2.0` | Minimum delay before retrying after `UNCERTAIN` or a confident VLM `present`. |
| `MAX_WINDOW_GAP_SEC` | `5.0` | Discard partial evidence after a gap longer than this; `0` disables expiry. |
| `OUTPUT_DIR` | `./outputs` | Root directory for events and crops. |

`--output-dir DIR` overrides `OUTPUT_DIR` for one run.

---

## VLM server examples

The client speaks the OpenAI chat-completions format with multiple image data
URLs. Use a **vision-capable** model; a text-only model will return unusable
answers and the pipeline will safely remain `UNCERTAIN`.

### Ollama (local, easiest)

```bash
ollama pull qwen2.5vl:7b
ollama serve
```

`.env`:

```dotenv
VLM_BASE_URL=http://localhost:11434/v1
VLM_API_KEY=ollama
VLM_MODEL=qwen2.5vl:7b
VLM_TIMEOUT_SEC=45
VLM_MIN_CONFIDENCE=0.8
VLM_MAX_TOKENS=1024
VLM_MAX_IMAGE_EDGE=768
```

Ollama accepts any placeholder key; `VLM_API_KEY` may also be left empty when
the server has no authentication. Adjust the tag to a vision model you have
pulled.

### vLLM / llama.cpp with Qwen2.5-VL

Example vLLM server:

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --host 0.0.0.0 --port 8000
```

Example llama.cpp server (exact file names vary by quantization):

```bash
llama-server \
  -m Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf \
  --mmproj mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf \
  --host 0.0.0.0 --port 8080 -c 8192
```

`.env` for either:

```dotenv
VLM_BASE_URL=http://localhost:8000/v1
VLM_API_KEY=local-placeholder
VLM_MODEL=Qwen/Qwen2.5-VL-7B-Instruct
VLM_TIMEOUT_SEC=60
VLM_MIN_CONFIDENCE=0.8
VLM_MAX_TOKENS=1024
VLM_MAX_IMAGE_EDGE=768
```

For llama.cpp use `http://localhost:8080/v1` and the model name printed by that
server. If your server exposes a full `/chat/completions` URL in
`VLM_BASE_URL`, the client will not append a second path. Keep the longest image
edge bounded (`768` is a good default) to avoid overflowing a small llama.cpp
context with two large crops.

### Hosted OpenAI-compatible API

```dotenv
VLM_BASE_URL=https://api.openai.com/v1
VLM_API_KEY=sk-your-real-key
VLM_MODEL=a-vision-capable-model-name
VLM_TIMEOUT_SEC=30
VLM_MIN_CONFIDENCE=0.85
VLM_REASONING_EFFORT=
VLM_MAX_TOKENS=512
VLM_MAX_IMAGE_EDGE=768
```

With reasoning enabled, set `VLM_MAX_TOKENS=2048` or higher; when the variable
is omitted entirely, the application already raises its default to `2048` for
reasoning mode.

The same pattern works for any hosted provider that accepts OpenAI-style
`messages` with image data URLs. Use the provider’s exact vision model ID. A
local or hosted “Inkling-2-Mini” style endpoint works the same way if it is
OpenAI-compatible: set that model name in `VLM_MODEL`.

Do a small smoke test with your VLM before a long run, especially for remote
models where image/token limits may differ. If the VLM is unreachable, the
pipeline logs errors and remains `UNCERTAIN`; it never falsely confirms.

---

## Mapping YOLO classes

`PART_ANCHOR_MAP` is a JSON object using **exact YOLO class names**. The value is
the stable larger mounting-area class that stays visible while the part is
removed.

Single part:

```dotenv
PART_ANCHOR_MAP={"screw_a": "bracket_a"}
OCCLUDER_CLASSES=hand,tool
```

Multiple independent parts:

```dotenv
PART_ANCHOR_MAP={"screw_a": "bracket_a", "clip_b": "housing_b"}
OCCLUDER_CLASSES=hand,tool,glove
```

Important:

- If your model calls the class `screw` rather than `screw_a`, use `screw`.
- If the part belongs to the anchor, it can overlap the anchor box. It does not
  need to be entirely inside the raw anchor box; it must be associated with the
  padded anchor area.
- `OCCLUDER_CLASSES` must also be classes emitted by the model. Leave it empty
  if your model has no hand/tool classes; occlusion checking is skipped safely.
- `PART_ANCHOR_MAP` cannot map a part to itself, and occluder classes cannot
  also be configured as parts or anchors.
- Each configured part class has its own state, baseline, cooldown, and events.

To print the model’s class names without starting the pipeline, use this
Windows PowerShell-compatible snippet (replace the model path):

```powershell
@'
from ultralytics import YOLO

model = YOLO(r"models\yolo.pt")   # use your real local path
print(model.names)
'@ | python -
```

On macOS/Linux the equivalent one-liner is:

```bash
python -c 'from ultralytics import YOLO; print(YOLO("models/yolo.pt").names)'
```

At detector startup the application now checks every configured part, anchor,
and occluder class against `model.names` and fails with an actionable
`DetectorError` listing both the missing and available names.

---

## Running the verifier

### Validate configuration

```bash
python -m part_removal --validate-config --env .env
```

### Local video file (recommended for initial testing)

```bash
python -m part_removal --source ./samples/removal_test.mp4
```

or:

```bash
python main.py --source ./samples/removal_test.mp4 --env .env
```

Local files default to synchronous VLM waiting: when a frame dispatches an
attempt, its result is applied before the next frame, so `UNCERTAIN` or
VLM-`PRESENT` retries can use later frames in the same video. At end of file
the CLI drains any remaining jobs, writes final events, prints a state summary,
and exits.

For faster offline processing without in-video retries, opt into async mode:

```bash
python -m part_removal --source ./samples/removal_test.mp4 --async-vlm
```

`--sync-vlm` forces the deterministic behavior on any source type. These flags
are mutually exclusive.

### Webcam

```bash
python -m part_removal --source 0 --show
```

Live sources default to asynchronous VLM calls, and a background grabber keeps
only the latest camera frame so inference does not fall behind. Press `q` in
the preview to quit. Pending VLM requests are drained on exit.

### RTSP / HTTP stream

```bash
python -m part_removal \
  --source 'rtsp://user:password@camera.local/stream' \
  --show \
  --save-video ./outputs/live_annotated.mp4
```

Avoid committing URLs containing credentials. The CLI masks URL credentials in
its status output.

### Annotated video, no live preview

```bash
python -m part_removal \
  --source ./samples/removal_test.mp4 \
  --save-video ./outputs/annotated.mp4
```

### Custom env and output directory

```bash
python -m part_removal \
  --env ./configs/line_a.env \
  --source 'rtsp://camera.local/line-a' \
  --output-dir /data/verification_runs
```

### Console overlay

The optional overlay draws:

- Anchor boxes (green).
- Part detections (orange/cyan).
- Configured occluders (red).
- Anchor-crop sharpness.
- Per-part HUD with state, missing-frame count, and quality rejection reason.

---

## Tuning guide

Start conservative and use real footage. Quality is more important than quickly
declaring a removal.

### `MIN_SHARPNESS`

- Default `80.0` is a reasonable starting point for detailed close-ups.
- Run with the overlay and note the `sharp=` values on good frames at the
  working camera angles. Set the threshold below normal good frames, not above
  your typical lighting.
- Increase for crisp industrial cameras; decrease for low-light, noisy, or
  heavily compressed streams.
- Excessive blur from camera motion is rejected, not compensated for. That is
  intentional: a blurred missing screw is not evidence of removal.
- All quality is measured on the zoomed anchor crop; the padding influences the
  measured area. The crop is resized to a 256 px reference width before the
  Laplacian is computed, so moving the camera closer or farther does not by
  itself shift the score.

### `MIN_PRESENT_FRAMES`

- Default `5`. Values 3–8 are typical for 30 fps video.
- Too low: a transient false part detection can lock a bad baseline.
- Too high: `PRESENT` is delayed, especially when the part is first visible
  briefly. The baseline image itself is the sharpest crop from the window.

### `MIN_ABSENT_FRAMES`

- Default `6`. Values 5–15 are typical.
- This is the temporal half of double confirmation. Do not lower it to just 1–2
  unless you have a stable tripod and a highly reliable detector.
- The VLM job uses the sharpest after-crop from this window, not the last frame.

### `CROP_PADDING_RATIO`

- Default `0.15` (15% on each side).
- Increase toward `0.25` when the VLM needs more surrounding context or the part
  sits near the edge of the anchor; decrease if adjacent assemblies would
  confuse the comparison.
- The same padding is used for the quality crop and both VLM images.

### `VLM_MIN_CONFIDENCE`

- Default `0.75`. For production line verification, `0.80`–`0.90` is safer.
- A confident `present` sends the part back to `PRESENT`; low-confidence answers
  become `UNCERTAIN` rather than either confirmation or hard rejection.
- If your local VLM is consistently overconfident, increase this and/or improve
  crop quality. Do not lower it just to get more confirmations.

### `VLM_MAX_TOKENS`

- Default `512`; when `VLM_REASONING_EFFORT` is set and the variable is omitted,
  the application uses `2048`.
- Reasoning/thinking VLMs spend tokens before their final JSON. If responses
  are truncated or parse as `invalid_json`, raise this to `2048`–`4096`.
- A truncated answer always becomes `UNCERTAIN`; it never confirms a removal.

### `VLM_MAX_IMAGE_EDGE`

- Default `768`. Both crops are downscaled proportionally only when their
  longest edge exceeds the limit.
- Lower it (`512` or `640`) for small-context llama.cpp servers or slow links.
- Raise it for very detailed parts, but check the server's image/token limits.
- Set `0` to send crops at their native size.

### `MAX_WINDOW_GAP_SEC`

- Default `5.0`. During a pan-away, blur, or occlusion no qualifying frames
  reach the state machine. When the next usable frame arrives after a longer
  gap, partial `MIN_PRESENT_FRAMES` / `MIN_ABSENT_FRAMES` evidence is discarded.
- This prevents a glitch frame after a long pan-away from completing a stale
  absence window and sending old `after.jpg` evidence to the VLM.
- `0` disables expiry and restores the old behavior. A locked `PRESENT` state
  is never reset by a gap.

### VLM waiting mode

- Local files default to synchronous waiting so retries are deterministic and
  visible within the same clip.
- Webcams and RTSP/HTTP streams default to asynchronous waiting so capture and
  YOLO never block on HTTP. Use `--sync-vlm` only if losing live frames is
  acceptable.
- Use `--async-vlm` on files when throughput matters more than same-clip
  retries; all jobs are still drained at EOF.

### Other useful adjustments

- `MIN_ANCHOR_BOX_PX`: raise to at least 48–96 for stable zoomed evidence.
- `MAX_OCCLUSION_OVERLAP`: lower to be stricter about hands/tools; `0.10`–`0.20`
  is a good starting range. The union of all occluder boxes is compared with
  the padded anchor crop, not just the single largest box.
- `VERIFY_COOLDOWN_SEC`: raise for slow or flaky VLMs. The cooldown applies
  after both `UNCERTAIN` and a confident VLM `present`, preventing repeated
  server/disk churn when YOLO temporarily misses the part.
- `YOLO_CONF_THRESHOLD`: raising reduces spurious anchors/parts but may cause
  the anchor to disappear and frames to be skipped. The moving-camera safety
  rule then prevents false removal confirmation.
- `YOLO_USE_TRACKER`: ByteTrack IDs help maintain the correct anchor view.
  Disable it if your model/export (for example some ONNX setups) cannot track.

---

## Output artifacts

Each run gets a unique directory:

```text
outputs/
└── run_20261202T171044Z_a1b2c3/
    ├── events.jsonl
    ├── screw_a/
    │   ├── before.jpg                # latest attempt convenience copy
    │   ├── after.jpg
    │   ├── comparison.jpg
    │   ├── attempt_001/
    │   │   ├── before.jpg
    │   │   ├── after.jpg
    │   │   └── comparison.jpg
    │   └── attempt_002/
    │       ├── before.jpg
    │       ├── after.jpg
    │       └── comparison.jpg
    └── clip_b/
        ...
```

Every verification attempt has its own folder so retries are preserved. The
top-level `before.jpg`, `after.jpg`, and `comparison.jpg` files are convenience
copies of the latest attempt.

### `events.jsonl`

Append-only, one JSON object per line, flushed as events occur. Paths are
absolute. Event types include:

- `run_started` — safe configuration summary and source description.
- `state_change` — every state transition, with frame index, source time,
  reason, anchor/part evidence, sharpness, and VLM/crop info when applicable.
- `verification_queued` — a VLM job and its before/after/comparison paths.
- `vlm_verification` — raw verdict, confidence, reason/error, fusion outcome,
  final state, and evidence.
- `removal_confirmed` — the terminal success event with all evidence and crop
  paths.
- `run_finished` — final per-part states and confirmed list.

Each line includes `event`, `run_id`, and an ISO-8601 UTC `timestamp`. Relevant
events additionally include `part`, `state`, `frame_index`, `source_time_sec`,
`yolo`, `vlm`, and `crops`.

`comparison.jpg` is a labeled side-by-side image with sharpness values, part
name, attempt number, and BEFORE/AFTER labels. It is intended for human review
of every confirmation and disagreement.

---

## Testing

The test suite requires no YOLO weights and no VLM server. It injects scripted
detections and fake VLM responses while exercising the real state machine,
quality checks, background worker, fusion, output writer, and error handling.

```bash
pytest -q
```

Covered scenarios include:

- Happy path `UNKNOWN → PRESENT → CANDIDATE_REMOVED → VERIFYING →
  CONFIRMED_REMOVED` plus saved crops and JSONL.
- Moving-camera pan-away with no VLM calls and no removal trigger.
- Stale evidence expiry after `MAX_WINDOW_GAP_SEC`, while a locked `PRESENT`
  state survives a long pan-away.
- Hand/tool occlusion filtering, including combined multi-occluder union
  coverage over the padded anchor.
- Scale-normalized sharpness and blur filtering.
- Sharpest before/after crop selection and current-frame event ordering.
- VLM `present` disagreement with cooldown-gated retry.
- VLM `uncertain`/timeout behavior with cooldown-gated retry.
- Synchronous file-mode retries vs. asynchronous capture behavior.
- Multiple parts tracked independently in one stream.
- Detector startup rejection of class names missing from `model.names`.
- Interleaved BEFORE/AFTER labels, token limit, image-edge downscaling, and
  empty API-key authentication behavior.
- Missing YOLO weights producing an actionable `.env` error.
- Robust JSON parsing and real HTTP timeout handling (mocked transport).
- Monotonic file timestamps and latest-frame live grabber behavior.
- `.env.example` validation and `--validate-config`.

Manual validation of the example environment:

```bash
python -m part_removal --validate-config --env .env.example
```

This intentionally prints a warning that the example model path does not exist;
structural validation exits 0. Provide a real model and `.env` for runtime.

---

## Troubleshooting

### `YOLO model file not found ... Set YOLO_MODEL_PATH`

The configured weights do not exist. Put the `.pt`/`.onnx` file at
`YOLO_MODEL_PATH` in `.env`, or update the path. The application never downloads
weights.

### No detections / anchors never locked

- Confirm the exact YOLO class names match `PART_ANCHOR_MAP`.
- Ensure the anchor is a larger stable class that the detector can see from
  your camera distance.
- Raise `YOLO_CONF_THRESHOLD` only if spurious detections are the problem; lower
  it if valid anchors are missed.
- Check the overlay/HUD quality reason (`anchor_not_visible`,
  `anchor_too_small`, `anchor_occluded`, `anchor_blurry`).

### `Configured YOLO class name(s) not present in the loaded model`

The detector now fails fast with a list of missing and available class names.
Copy the exact names from `model.names` into `PART_ANCHOR_MAP` /
`OCCLUDER_CLASSES`. Use the PowerShell snippet in
[Mapping YOLO classes](#mapping-yolo-classes) to print them. An empty
`model.names` table is tolerated for custom exports that do not publish names.

### Everything stays `UNCERTAIN`

This is the safe failure mode. Common causes:

- VLM endpoint unreachable, wrong model, unsupported image input, or timeout.
- Before/after crops are too small, blurry, or show different areas.
- Lighting/angle changes too extreme for the VLM.
- `VLM_MIN_CONFIDENCE` too high for your model.
- The response is truncated before its JSON (raise `VLM_MAX_TOKENS`, especially
  with reasoning enabled), or the server rejects an oversized image (lower
  `VLM_MAX_IMAGE_EDGE`).
- The VLM is returning prose or malformed JSON; inspect `events.jsonl` and the
  `vlm_verification` reasons. The parser accepts markdown fences and surrounding
  prose but requires a `verdict` object.
- The part is still visible or recognizable as partially present.

Never lower thresholds blindly to eliminate `UNCERTAIN`; first verify the crop
quality and VLM manually.

### VLM `present` disagreements

The state machine returns to `PRESENT`, applies `VERIFY_COOLDOWN_SEC`, and waits
for a new absence window. If false part detections are appearing, inspect
`PART_ANCHOR_MAP`, detection confidence, and crop padding. A part merely leaving
its old spot but still visible elsewhere on the anchor is intentionally reported
as present.

### Local file processing pauses on some frames

That is synchronous file mode waiting for the VLM attempt so retries can happen
within the same clip. It is the default for determinism. Use `--async-vlm` for
throughput; results are then applied as they complete and drained at EOF.

### Live preview lags behind the camera

Live sources use a background grabber that discards intermediate frames and
keeps the newest one. If inference is still slower than real time, the preview
shows the current frame with some frames skipped, rather than accumulating a
multi-second delay. Reduce input resolution/model size if every frame must be
processed.

### `--show` fails on a server

Use `opencv-python-headless` and omit `--show`; save an annotated video with
`--save-video` instead. The CLI will warn and continue headless if no display is
available.

### Event crops exist but no confirmation

That is expected when the VLM says `present`/`uncertain` or confidence is below
`VLM_MIN_CONFIDENCE`. The confirmation rule is intentionally conservative.

---

## Limitations and operational notes

- One logical part is tracked per configured YOLO class name. Multiple different
  parts are fully independent; identical physical parts require distinct class
  names or a future track-ID-based extension.
- Anchor association is 2D and class-based. A camera view where two same-class
  anchors overlap can be ambiguous; use distinct classes or tighter framing.
- A removed part can be replaced instantly by an identical part between the
  absence window and confirmation; the pipeline confirms the observed temporal
  event, not the physical identity of the object.
- Live capture never waits on VLM latency, but slow inference can skip frames
  because the grabber intentionally retains only the newest image. File mode
  defaults to synchronous waiting; `--async-vlm` applies results as they finish
  and drains all calls at EOF.
- Local video timestamps drive cooldown and event source times. They are
  clamped to be monotonically non-decreasing when container timestamps dip near
  B-frames or EOF. Live sources use elapsed wall time.
- No single-view system can guarantee physical removal under adversarial
  conditions. Use appropriate lighting, mounting, and a VLM tuned for your
  hardware and parts. Always retain `events.jsonl` and comparison images for
  audit.
