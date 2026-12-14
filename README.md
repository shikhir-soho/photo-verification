---
title: Profile Photo Verification
emoji: 🧑‍🦰
colorFrom: indigo
colorTo: gray
sdk: docker
app_port: 3000
pinned: false
---

# Profile Photo Verification (demo)

Offline profile-photo validation and face-similarity API, with a small web page for trying it.
Photos are processed in memory and never stored. This is a proof-of-concept demo that runs
**without authentication** — use only synthetic or clearly consented test photos, never real
personal data.

## What it does

1. **Image checks** (no models): format, resolution, PPI, brightness, contrast, sharpness, noise.
2. **Face checks** (YuNet detector + MediaPipe Face Landmarker): one clear face, size, framing,
   whole face visible, eyes open, head pose, sharpness and lighting.
3. **Face similarity** (`/face_similarity`): compares two valid photos and returns a match confidence.

## Endpoints

| Method | Path | Body (multipart/form-data) | Returns |
|---|---|---|---|
| GET  | `/` or `/ui` | – | The demo web page |
| POST | `/face_detection` | `image` (+ optional threshold overrides) | `VALID` / `INVALID` |
| POST | `/face_similarity` | `reference_image`, `candidate_image` (+ overrides) | `PASSED` / `FAILED` / `INVALID` |
| GET  | `/ping` | – | Liveness probe |
| GET  | `/health` | – | Loaded models and environment |
| GET  | `/licences` | – | Licence details for every model |
| GET  | `/docs` | – | Interactive API docs |

## Models

All five models have commercial-use licences (details at `GET /licences` and in `THIRD_PARTY_NOTICES.md`).
Weights are downloaded and checksum-verified by `download_models.sh` at build time.

| Model | Task | Licence |
|---|---|---|
| YuNet | Face detection (primary) | MIT |
| MediaPipe Face Landmarker | 478 landmarks | Apache-2.0 |
| SFace | Face similarity (decision) | Apache-2.0 |
| MediaPipe BlazeFace | Face detection (comparison) | Apache-2.0 |
| AuraFace | Face similarity (comparison) | Apache-2.0 |

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip3 install -r requirements.txt
./download_models.sh --with-auraface
python3 server.py            # http://127.0.0.1:3000  (web page at /, docs at /docs)
```

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `3000` | Port the service listens on |
| `HOST` | `127.0.0.1` (container: `0.0.0.0`) | Bind address |
| `MAX_UPLOAD_MB` | `15` | Per-file upload limit |
| `COMPARISON_MODELS` | `true` | Load the comparison models (BlazeFace, AuraFace) |
| `CORS_ORIGIN_REGEX` | localhost only | Browser origins allowed to call the API |

Thresholds for every check live in `etl/config.ini` and can be overridden per request
(see `/docs`). Results are for review, not an approved decision.
