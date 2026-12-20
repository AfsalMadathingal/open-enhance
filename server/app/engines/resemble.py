"""Resemble Enhance (MIT) — studio-style speech restoration: UNet denoiser + latent conditional flow
matching (CFM) enhancer + UnivNet vocoder at 44.1 kHz. Restores bandwidth/"presence" much like Adobe
Enhance, but is slow (generative) and can hallucinate on heavy music or very low SNR.

The upstream pip package pins deepspeed (no macOS wheels) and old torch, so we vendor only its inference
code under _vendor/resemble_enhance (MIT, see LICENSE there). Weights (~713 MB) come from the HF repo
ResembleAI/resemble-enhance -> <models>/resemble-enhance (scripts/download_models.py, or on first use).

Env options:
  OE_RESEMBLE_MODE    enhance (default) | denoise   (denoise = only the UNet denoiser, much faster)
  OE_RESEMBLE_NFE     CFM steps, default 16 (same DNSMOS as 32 in our tests, faster; 64 = upstream default)
  OE_RESEMBLE_SOLVER  midpoint (default) | rk4 | euler
  OE_RESEMBLE_LAMBD   denoise strength fed to the enhancer 0..1, default 0.9 (upstream 0.5; we expect noisy input)
  OE_RESEMBLE_TAU     prior temperature 0..1, default 0.5
  OE_RESEMBLE_DEVICE  default: OE_DEVICE/auto (mps on Apple Silicon, cuda if present, else cpu)
"""
from __future__ import annotations

import os
import threading

import numpy as np

from ._util import LoadOnce, chunked, enable_mps_fallback, free_memory, has_modules, models_dir, resample
from .base import Enhancer, Progress, _noop

HF_REPO = "ResembleAI/resemble-enhance"
CKPT = "enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt"
HPARAMS = "enhancer_stage2/hparams.yaml"
OUT_SR = 48000


def run_dir():
    return models_dir() / "resemble-enhance" / "enhancer_stage2"


def weights_present() -> bool:
    return (run_dir() / "ds" / "G" / "default" / "mp_rank_00_model_states.pt").is_file()


def download():
    """Fetch weights into <models>/resemble-enhance (idempotent)."""
    from huggingface_hub import hf_hub_download

    dest = models_dir() / "resemble-enhance"
    for f in (HPARAMS, CKPT):
        hf_hub_download(HF_REPO, f, local_dir=str(dest))
    return run_dir()


def _offline() -> bool:
    return os.environ.get("OE_OFFLINE", "").lower() in ("1", "true", "yes") or os.environ.get("HF_HUB_OFFLINE") == "1"


def _onset_env(x: np.ndarray, hop: int) -> np.ndarray:
    n = len(x) // hop
    if n < 8:
        return np.zeros(max(n, 1), dtype=np.float32)
    e = np.log(np.sqrt((x[: n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-4)
    e = np.convolve(e, np.ones(5) / 5, "same")
    d = np.maximum(np.diff(e, prepend=e[0]), 0.0)  # onsets are not smeared by reverb, unlike energy
    k = min(40, n // 4)  # window edges (padding / fade) create fake onsets that would pin the lag to 0
    d[:k] = 0.0
    d[-k:] = 0.0
    return (d - d.mean()).astype(np.float32)


def estimate_lag(ref: np.ndarray, y: np.ndarray, sr: int, max_ms: int = 300) -> int:
    """Samples by which y lags ref (positive = y is late), from onset-envelope cross-correlation (1 ms grid)."""
    from scipy.signal import fftconvolve

    hop = sr // 1000
    a, b = _onset_env(ref, hop), _onset_env(y, hop)
    n = min(len(a), len(b))
    if n < 50 or not a.any() or not b.any():
        return 0
    c = fftconvolve(b[:n], a[:n][::-1])
    mid, m = n - 1, min(max_ms, n - 1)
    w = c[mid - m : mid + m + 1]
    return int(np.argmax(w) - m) * hop


def _realign(ref: np.ndarray, y: np.ndarray, sr: int) -> np.ndarray:
    lag = estimate_lag(ref, y, sr)
    if abs(lag) < 2 * (sr // 1000):
        return y
    out = np.zeros_like(y)
    if lag > 0:
        out[: len(y) - lag] = y[lag:]
    else:
        out[-lag:] = y[: len(y) + lag]
    return out


class ResembleEnhancer(LoadOnce, Enhancer):
    name = "resemble"
    label = "Studio (Resemble Enhance)"
    description = (
        "Denoise + generative enhancement (flow matching + vocoder): restores clarity and high frequencies "
        "for a studio sound. Much slower than DeepFilterNet; best on speech without music."
    )
    priority = 50

    def __init__(self) -> None:
        env = os.environ.get
        self.mode = env("OE_RESEMBLE_MODE", "enhance").lower()
        self.nfe = int(env("OE_RESEMBLE_NFE", "16"))
        self.solver = env("OE_RESEMBLE_SOLVER", "midpoint")
        self.lambd = float(env("OE_RESEMBLE_LAMBD", "0.9"))
        self.tau = float(env("OE_RESEMBLE_TAU", "0.5"))
        self.preferred_device = env("OE_RESEMBLE_DEVICE") or None
        # activations dominate memory (~0.4 GB per second of audio on MPS/CPU), so keep windows short
        # on unified-memory machines; CUDA boxes can afford longer windows. OE_RESEMBLE_CHUNK_S overrides.
        self.chunk_s = float(env("OE_RESEMBLE_CHUNK_S", "0") or 0)
        self.overlap_s = 0.5
        self.model = None
        self._run_lock = threading.Lock()

    def available(self):
        missing = has_modules("torch", "torchaudio", "yaml", "scipy", "huggingface_hub")
        if missing:
            return False, f"python package '{missing}' not installed"
        if not weights_present() and _offline():
            return False, "weights missing: run 'uv run python scripts/download_models.py'"
        return True, None  # online: weights (~713 MB) download on first use

    def load(self, device: str) -> None:
        self._ensure(self.preferred_device or device)

    def _load_impl(self, device: str) -> None:
        if device == "mps":
            enable_mps_fallback()
        if not weights_present():
            download()
        from ._vendor.resemble_enhance.enhancer.inference import load_enhancer
        from ._vendor.resemble_enhance.inference import remove_weight_norm_recursively

        model = load_enhancer(run_dir(), "cpu")
        load_enhancer.cache_clear()  # we hold the only reference, so unload() can free it
        remove_weight_norm_recursively(model)
        model.configurate_(nfe=self.nfe, solver=self.solver, lambd=self.lambd, tau=self.tau)
        self.model = model.to(device).eval()
        self.device = device
        if not self.chunk_s:
            self.chunk_s = 20.0 if device.startswith("cuda") else 6.0

    def _unload_impl(self) -> None:
        self.model = None

    def _window(self, x: np.ndarray) -> np.ndarray:
        import torch

        from ._vendor.resemble_enhance.inference import inference_chunk

        net = self.model.denoiser if self.mode == "denoise" else self.model
        w = torch.from_numpy(np.ascontiguousarray(x[0], dtype=np.float32))
        if float(w.abs().max()) < 1e-6:  # digital silence: skip (also avoids NaNs)
            return np.zeros_like(x)
        torch.manual_seed(0)  # CFM is stochastic; keep renders reproducible
        y = inference_chunk(net, w, int(self.model.hp.wav_rate), self.device).float().numpy()
        free_memory(self.device)  # return MPS/CUDA pool memory between windows
        # The generative path can come out time-shifted (we measured ~150 ms on reverberant input, ~6 ms on
        # noisy input). A shift breaks the strength/original mix (audible echo/comb), so re-align to the input.
        y = _realign(x[0], y, int(self.model.hp.wav_rate))
        return y[None].astype(np.float32)

    def enhance(self, audio: np.ndarray, sr: int, progress: Progress = _noop):
        self._ensure(self.preferred_device)
        x = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        C, T = x.shape
        msr = int(self.model.hp.wav_rate)  # 44100
        mono = resample(x.mean(0, keepdims=True), sr, msr)  # speech: process once, duplicate to C channels
        with self._run_lock:
            y = chunked(mono, self._window, int(self.chunk_s * msr), int(self.overlap_s * msr), progress)
        y = resample(y, msr, OUT_SR)
        T_out = int(round(T * OUT_SR / sr))
        y = y[:, :T_out] if y.shape[-1] >= T_out else np.pad(y, ((0, 0), (0, T_out - y.shape[-1])))
        y = np.clip(np.nan_to_num(y), -1.0, 1.0)
        return np.repeat(y, C, 0).astype(np.float32), OUT_SR


ENHANCER = ResembleEnhancer()
