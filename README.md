<p align="center"><img src="docs/media/banner.png" alt="Open Enhance: studio-quality speech, open source, self-hosted" width="100%"></p>

# Open Enhance: free, open-source AI speech enhancer

**Website:** [afsalmadathingal.github.io/open-enhance](https://afsalmadathingal.github.io/open-enhance/) · **Repo:** [github.com/AfsalMadathingal/open-enhance](https://github.com/AfsalMadathingal/open-enhance)

<p align="center">
  <img src="docs/media/hero-animated.svg" alt="A noisy recording cleaned by Open Enhance as the scan line sweeps across" width="100%">
</p>

**Open Enhance** is a free, self-hosted **AI speech enhancer** and **podcast audio cleaner**, an open-source alternative to Adobe Podcast *Enhance Speech*.
Upload an audio or video file, or **record your voice live in the browser**. The server **removes background noise**, **reduces echo and room reverb**, restores clarity and bandwidth ("studio sound"), and normalises loudness to podcast level (-16 LUFS).
Then, as in Enhance Speech v2, you can blend the result live with three sliders: **Speech strength**, **Music** and **Background**, and download the result as WAV, MP3, FLAC, M4A or MP4.

It runs on your own machine (Apple Silicon/MPS, NVIDIA CUDA or plain CPU). Your recordings never leave your server, there are no upload caps, and there is no subscription.

**Use it for:** podcasts, YouTube voice-overs, interviews, online lectures, Zoom/meeting recordings, voice notes, audiobooks, and cleaning up dialogue in video.

## Hear the difference

| Before (noise, hum, room echo) | After (Open Enhance) |
|---|---|
| [▶ before.mp3](docs/media/before.mp3) | [▶ after.mp3](docs/media/after.mp3) |

![Before and after spectrograms](docs/media/before-after.png)

## See it in action

<p align="center"><img src="docs/media/demo.gif" alt="Demo: upload, process, A/B compare and mix with sliders" width="85%"></p>

| Upload | Record live | Player and mixer |
|---|---|---|
| ![Upload](docs/media/screenshot-upload.png) | ![Record](docs/media/screenshot-record.png) | ![Player](docs/media/screenshot-player.png) |

## Features

- AI **noise reduction** and **noise suppression** (DeepFilterNet3, MossFormer2)
- **Studio voice** enhancement with bandwidth restoration (Resemble Enhance)
- **Echo / reverb removal** (WPE dereverberation)
- **Music and background separation** with live sliders (Demucs)
- **Live voice recording** in the browser, with mic picker and level meter
- Video in, video out: enhanced audio is remuxed into your MP4
- Loudness normalisation, EQ, de-esser, compressor and limiter
- Simple REST API, Docker image, and no build step for the web UI

## Quick start (local)

Requirements: Python 3.10-3.12 (managed by [uv](https://docs.astral.sh/uv/)), ffmpeg.

```bash
git clone https://github.com/AfsalMadathingal/open-enhance.git && cd open-enhance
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

![Pipeline](docs/media/pipeline.svg)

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

## Contributing

Contributions are welcome: new enhancement engines, UI improvements, benchmarks and docs. See [CONTRIBUTING.md](CONTRIBUTING.md) and our [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues privately as described in [SECURITY.md](SECURITY.md).

## License

Open Enhance is released under the [MIT License](LICENSE).
Models have their own licenses: DeepFilterNet (MIT/Apache-2.0), Resemble Enhance (MIT), ClearerVoice (Apache-2.0 code; check each model card), nara_wpe (MIT), and Demucs (MIT code; the weights' license is unclear, so check it before commercial use). Vendored code keeps its original LICENSE in `server/app/engines/_vendor/`.

*Open Enhance is an independent project and is not affiliated with or endorsed by Adobe. "Adobe" and "Enhance Speech" are trademarks of their respective owners.*

<sub>Keywords: AI speech enhancement, audio enhancer, voice enhancer, podcast enhancer, remove background noise from audio, noise reduction, noise cancellation, denoise audio, dereverb, remove echo from audio, studio sound, voice isolation, speech denoising, audio restoration, Adobe Podcast Enhance alternative, open-source, self-hosted, DeepFilterNet, Resemble Enhance, Demucs, FastAPI.</sub>
