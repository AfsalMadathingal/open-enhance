# Open Enhance

Self-hostable, open-source speech enhancer, an alternative to Adobe Podcast *Enhance Speech*.
Upload an audio or video file and the server removes noise and echo, restores clarity, and sets podcast loudness (-16 LUFS).
Then, as in Enhance Speech v2, you can blend the result live with three sliders: **Speech strength**, **Music** and **Background**.

## Quick start (local)

Requirements: Python 3.10-3.12 (managed by [uv](https://docs.astral.sh/uv/)), ffmpeg.

```bash
git clone <this repo> open-enhance && cd open-enhance
brew install ffmpeg uv          # or: apt install ffmpeg && curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync                         # installs deps incl. PyTorch
uv run python scripts/download_models.py   # optional: pre-fetch all model weights
uv run python -m server.app     # -> http://localhost:8000
```
Open http://localhost:8000, drop in a file, wait for processing, adjust the sliders, then download.

## Self-host with Docker

```bash
docker compose up -d --build    # CPU image, http://<host>:8000
# NVIDIA GPU: set TORCH: cuda in docker-compose.yml and uncomment the deploy block
```
Job files live in the `oe-data` volume and expire after `OE_RETENTION_HOURS`. There is **no authentication**: put it behind a reverse proxy with auth if it is exposed to the internet.

## Engines

| Engine | Best for | Speed |
|---|---|---|
| **Fast**: DeepFilterNet3 (default) | general noise, any hardware | much faster than real time on CPU |
| **Balanced**: ClearerVoice MossFormer2 48k | babble, non-stationary noise, light echo | ~real time on Apple Silicon |
| **Studio**: Resemble Enhance | "studio" sound and bandwidth restoration (phone or laptop mics) | slow, GPU/MPS recommended |
| **Classic** (no AI) | fallback, works without torch | fast |
| **Reduce echo** toggle (WPE) | room reverb, run before the enhancer | moderate |
| Music separation: Demucs htdemucs | keeping or removing background music | moderate |

See [docs/ENGINES.md](docs/ENGINES.md) for benchmarks and [docs/RESEARCH.md](docs/RESEARCH.md) for how Adobe's tool works and the open-source landscape.

## How it works

`decode (ffmpeg, 48 kHz) -> Demucs (speech / music) -> WPE dereverb -> enhancer -> post-FX (HPF, EQ, de-ess, compressor, -16 LUFS, limiter)`.
The server stores the stems **original, enhanced, music, background**, and the browser mixes them live:
`out = s*enhanced + (1-s)*original + m*music + b*background`. Downloads are rendered on the server with the same formula (WAV/MP3/FLAC/M4A, or MP4 with the original video).

## Configuration (env vars)

`OE_HOST`, `OE_PORT` (8000), `OE_DATA_DIR`, `OE_DEVICE` (auto|cpu|mps|cuda), `OE_DEFAULT_ENGINE`, `OE_WORKERS` (1),
`OE_MAX_UPLOAD_MB` (500), `OE_MAX_MINUTES` (120), `OE_RETENTION_HOURS` (72), `OE_TARGET_LUFS` (-16), `OE_CORS_ORIGINS` (*).

## API

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Example:
```bash
id=$(curl -s -F file=@talk.mp3 -F dereverb=true localhost:8000/api/jobs | python -c 'import sys,json;print(json.load(sys.stdin)["id"])')
curl -s localhost:8000/api/jobs/$id            # poll until status == done
curl -s -X POST localhost:8000/api/jobs/$id/render -H 'content-type: application/json' \
  -d '{"strength":0.9,"music":0.1,"background":0,"format":"mp3"}' -o talk-enhanced.mp3
```

## Development

`uv run pytest -q` · `uv run python scripts/make_samples.py` (test clips) · `uv run python scripts/bench_engines.py`

## Licenses

Code: MIT. Models have their own licenses: DeepFilterNet (MIT/Apache-2.0), Resemble Enhance (MIT), ClearerVoice (Apache-2.0 code; check each model card), nara_wpe (MIT), and Demucs (MIT code; the weights' license is unclear, so check it before commercial use). Not affiliated with Adobe.
