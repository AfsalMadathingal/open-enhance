# Engines

All engines live in `server/app/engines/` and implement `base.py`. Weights go to `models/` (or `$OE_MODELS_DIR`).
Pre-fetch everything for offline / Docker use:

```
uv sync
uv run python scripts/download_models.py            # ~1 GB total
uv run python scripts/download_models.py --with-eval # + DNSMOS model for scripts/bench_engines.py
OE_OFFLINE=1 HF_HUB_OFFLINE=1 uv run python -m server.app   # guaranteed no runtime downloads
```
Without the script, each engine downloads its weights on first use.

| name | label | what it does | weights | license | priority |
|---|---|---|---|---|---|
| `deepfilternet` | Fast (DeepFilterNet3) | 48 kHz full-band noise suppression, per channel | 8 MB, GitHub release zip | MIT / Apache-2.0 | 100 (default) |
| `clearervoice` | Balanced (MossFormer2 48k) | ClearerVoice-Studio MossFormer2_SE_48K mask enhancement, mono -> duplicated | 220 MB, HF `alibabasglab/MossFormer2_SE_48K` | Apache-2.0 (vendored net) | 60 |
| `resemble` | Studio (Resemble Enhance) | UNet denoiser + flow-matching enhancer + UnivNet vocoder (44.1k, upsampled to 48k): restores clarity/bandwidth, removes echo best | 713 MB, HF `ResembleAI/resemble-enhance` | MIT (vendored inference code) | 50 |
| `dereverb` | Dereverb (WPE) | WPE (nara_wpe) late-reverb removal; pre-stage the pipeline runs before the main enhancer when `dereverb=true` | none | MIT | -1 (never auto) |
| `demucs` (separator) | Demucs htdemucs | vocals vs (drums+bass+other) = music | 84 MB | MIT | - |

## Measured (Apple M4, 16 GB, torch 2.16, other agents running concurrently)

RTF = processing time / audio duration (lower is faster; includes model warm-up on the first window).
DNSMOS P.835 OVRL (1-5, higher better; no reference).

User's real recording (60 s stereo excerpt, room echo + noise), DNSMOS SIG / BAK / OVRL:

| engine | RTF | SIG | BAK | OVRL |
|---|---|---|---|---|
| (input) | - | 3.48 | 3.27 | 2.79 |
| dereverb only | 0.17 | 3.49 | 3.35 | 2.85 |
| deepfilternet | 0.05 | 3.49 | 3.68 | 3.00 |
| dereverb + deepfilternet | 0.31 | 3.50 | 3.69 | 3.03 |
| clearervoice | 0.06-0.16 (mps) | 3.46 | 3.84 | 3.07 |
| dereverb + clearervoice | 0.28 | 3.49 | 3.91 | 3.14 |
| resemble (nfe 16) | 0.6-1.1 (mps) | 3.60 | 4.11 | **3.34** |
| dereverb + resemble | 1.46 | 3.58 | 4.05 | 3.30 |

Synthetic reverb (TTS speech, RT60 0.6 s): input OVRL 1.61; dereverb 1.90; deepfilternet 2.52; dereverb+deepfilternet 2.74;
clearervoice 2.07; resemble **3.41**. Synthetic noise (5 dB SNR): deepfilternet SI-SNR 4.9 -> 15.6 dB (OVRL 2.69 -> 3.39),
resemble OVRL 3.48. => For echo, **resemble** is the strongest; WPE helps the mask-based engines (DF, MossFormer2) a little
and is not needed in front of resemble.

Speed / memory per engine:

| engine | cpu RTF | mps RTF | peak memory |
|---|---|---|---|
| deepfilternet | 0.013 | 0.011 (default cpu) | < 1 GB |
| clearervoice | ~0.3 | 0.06 | ~1.3 GB RSS + 0.3 GB MPS |
| resemble (6 s windows) | ~1.9 | 0.6-1.0 | ~2.6 GB RSS + 2.2 GB MPS |
| dereverb (WPE, 30 taps) | 0.17 stereo-correlated / ~0.2 mono | - | ~0.8 GB |
| demucs htdemucs | 0.14-0.18 | 0.07-0.15 | 1.8 GB (mps), 2.8 GB (cpu) for a 3 min file |

Long files: every engine works in bounded windows with linear crossfades (`_util.chunked`): DF 30 s/1 s, demucs 60 s/2 s,
resemble 6 s/0.5 s (20 s on CUDA), MossFormer2 3 s+1 s, WPE 10 s/1 s. 3-minute file through DF: RTF 0.013, no seam artifacts
(SI-SNR of later chunks identical to the first).

## Implementation notes / gotchas

- **deepfilternet 0.5.6** imports `torchaudio.backend.common` (removed in torchaudio >= 2.9): `_util.install_torchaudio_backend_shim()`
  injects a stub. We call the model directly with an explicit device instead of `df.enhance.enhance`.
  Env: `OE_DF_ATTEN_LIM_DB` (e.g. 30 = keep a little natural ambience), `OE_DF_POST_FILTER=1`, `OE_DF_DEVICE` (default cpu).
- **resemble**: the pip package pins deepspeed (no macOS wheel) and torch 2.1, so only inference code is vendored in
  `engines/_vendor/resemble_enhance` (see VENDORED.md there). Fixes: `torch.jit.script` removed (gone in torch 2.16),
  depthwise convs rewritten as batch-folded convs (oneDNN aarch64 JIT crash "illegal immediate parameter" on CPU),
  `torch.load(weights_only=False)`. The generative output can come out **time-shifted** (~150 ms on reverberant input):
  each window is re-aligned to the input via onset-envelope cross-correlation so the strength/original mix does not echo.
  Env: `OE_RESEMBLE_MODE=enhance|denoise`, `OE_RESEMBLE_NFE` (16; DNSMOS identical to 32), `OE_RESEMBLE_SOLVER`,
  `OE_RESEMBLE_LAMBD` (0.9), `OE_RESEMBLE_TAU` (0.5), `OE_RESEMBLE_CHUNK_S`, `OE_RESEMBLE_DEVICE`.
  Memory: activations ~0.4 GB per second of window, hence 6 s windows on unified-memory Macs (20 s windows thrashed swap).
- **clearervoice**: the `clearvoice` pip package pins old soundfile/librosa/opencv/torchvision and uses
  `torch.stft(return_complex=False)`; we vendor the MossFormer2 network (`_vendor/clearvoice_mossformer2`, Apache-2.0)
  and reimplement fbank+mask decoding. Needs `rotary-embedding-torch`, `einops`.
- **dereverb**: nara_wpe makes thousands of tiny per-bin BLAS calls; multithreaded OpenBLAS spins and was ~100x slower
  (>300 s for 20 s audio). We run it under `threadpoolctl.threadpool_limits(1)`. Near-identical stereo is processed as
  mid. Env: `OE_WPE_TAPS` (30), `OE_WPE_DELAY` (2), `OE_WPE_ITER` (3), `OE_WPE_MIX` (1.0).
- **demucs**: loads from `models/demucs` (local repo: htdemucs.yaml + .th) if present, else HF/AWS. Env `OE_DEMUCS_SHIFTS`.
- `pyproject.toml` sets `[tool.uv] environments` (arm64 macOS, Linux, Windows) because Intel macOS has no torch > 2.2,
  which otherwise drags the whole universal lock down to torch 2.2.
- On Linux, PyPI torch pulls CUDA wheels (~2.5 GB). For a CPU-only Docker image, install torch from the CPU index.

## Benchmarking

`uv run python scripts/make_samples.py && uv run python scripts/bench_engines.py --devices cpu mps` runs each engine in its
own subprocess (one model in RAM at a time) and prints RTF, SI-SNR / log-spectral distance vs `samples/clean.wav`,
DNSMOS and peak RSS.
