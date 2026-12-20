"""ClearerVoice-Studio MossFormer2_SE_48K (Apache-2.0) — 48 kHz full-band speech enhancement (mask-based,
MossFormer2 transformer + FSMN). Strong on non-stationary noise and moderately reverberant speech; slower than
DeepFilterNet, much faster than Resemble Enhance.

The clearvoice pip package pins old soundfile/librosa/opencv/torchvision and uses torch.stft(return_complex=False),
so we vendor only the network (_vendor/clearvoice_mossformer2) and re-implement the decode here.
Weights (~220 MB): HF alibabasglab/MossFormer2_SE_48K -> <models>/MossFormer2_SE_48K (download_models.py or first use).
Env: OE_CLEARVOICE_DEVICE (default OE_DEVICE/auto).
"""
from __future__ import annotations

import os
import threading

import numpy as np

from ._util import LoadOnce, chunked, enable_mps_fallback, free_memory, has_modules, models_dir, resample
from .base import Enhancer, Progress, _noop

HF_REPO = "alibabasglab/MossFormer2_SE_48K"
SR = 48000
WIN_LEN, WIN_INC, FFT_LEN, NUM_MELS = 1920, 384, 1920, 60
MAX_WAV = 32768.0


def ckpt_dir():
    return models_dir() / "MossFormer2_SE_48K"


def weights_present() -> bool:
    return (ckpt_dir() / "last_best_checkpoint.pt").is_file()


def download():
    from huggingface_hub import hf_hub_download

    for f in ("last_best_checkpoint", "last_best_checkpoint.pt"):
        hf_hub_download(HF_REPO, f, local_dir=str(ckpt_dir()))
    return ckpt_dir()


def _offline() -> bool:
    return os.environ.get("OE_OFFLINE", "").lower() in ("1", "true", "yes") or os.environ.get("HF_HUB_OFFLINE") == "1"


class ClearerVoiceEnhancer(LoadOnce, Enhancer):
    name = "clearervoice"
    label = "Balanced (MossFormer2 48k)"
    description = (
        "ClearerVoice MossFormer2_SE_48K: transformer speech enhancement at 48 kHz. Cleaner than DeepFilterNet "
        "on babble/non-stationary noise and light echo; ~real time on Apple Silicon."
    )
    priority = 60

    def __init__(self) -> None:
        self.model = None
        self.preferred_device = os.environ.get("OE_CLEARVOICE_DEVICE") or None
        self.chunk_s, self.overlap_s = 3.0, 1.0  # 4 s windows, as upstream's online decoder
        self._run_lock = threading.Lock()

    def available(self):
        missing = has_modules("torch", "torchaudio", "einops", "rotary_embedding_torch", "huggingface_hub")
        if missing:
            return False, f"python package '{missing}' not installed"
        if not weights_present() and _offline():
            return False, "weights missing: run 'uv run python scripts/download_models.py'"
        return True, None

    def load(self, device: str) -> None:
        self._ensure(self.preferred_device or device)

    def _load_impl(self, device: str) -> None:
        import torch

        if device == "mps":
            enable_mps_fallback()
        if not weights_present():
            download()
        from ._vendor.clearvoice_mossformer2.mossformer2_se_wrapper import TestNet

        model = TestNet()
        ck = torch.load(str(ckpt_dir() / "last_best_checkpoint.pt"), map_location="cpu", weights_only=False)
        sd = ck.get("model", ck) if isinstance(ck, dict) else ck
        state = model.state_dict()
        loaded = 0
        for k in state:
            for cand in (k, k.replace("module.", ""), "module." + k):
                if cand in sd and sd[cand].shape == state[k].shape:
                    state[k] = sd[cand]
                    loaded += 1
                    break
        if loaded < len(state) * 0.95:
            raise RuntimeError(f"MossFormer2 checkpoint mismatch: loaded {loaded}/{len(state)} tensors")
        model.load_state_dict(state)
        self.model = model.to(device).eval()
        self.device = device

    def _unload_impl(self) -> None:
        self.model = None

    def _window(self, x: np.ndarray) -> np.ndarray:
        import torch
        import torchaudio

        a = torch.from_numpy(np.ascontiguousarray(x[0], dtype=np.float32)) * MAX_WAV
        if float(a.abs().max()) < 1e-3:
            return np.zeros_like(x)
        torch.manual_seed(0)  # kaldi fbank dither
        fb = torchaudio.compliance.kaldi.fbank(
            a[None], dither=1.0, frame_length=WIN_LEN / SR * 1000, frame_shift=WIN_INC / SR * 1000,
            num_mel_bins=NUM_MELS, sample_frequency=SR, window_type="hamming",
        )
        d1 = torchaudio.functional.compute_deltas(fb.T)
        d2 = torchaudio.functional.compute_deltas(d1)
        feats = torch.cat([fb, d1.T, d2.T], dim=1)[None].to(self.device)
        with torch.inference_mode():
            mask = self.model(feats)[-1]  # (1, T, F)
        win = torch.hamming_window(WIN_LEN, periodic=False)
        spec = torch.stft(a, FFT_LEN, WIN_INC, WIN_LEN, center=False, window=win, return_complex=True)  # (F, T)
        m = mask[0].T.float().cpu()  # (F, T)
        n = min(m.shape[-1], spec.shape[-1])
        out = torch.istft(spec[:, :n] * m[:, :n], FFT_LEN, WIN_INC, WIN_LEN, window=win, center=False, length=a.shape[-1])
        free_memory(self.device)
        return (out.numpy() / MAX_WAV)[None].astype(np.float32)

    def enhance(self, audio: np.ndarray, sr: int, progress: Progress = _noop):
        self._ensure(self.preferred_device)
        x = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        C, T = x.shape
        mono = resample(x.mean(0, keepdims=True), sr, SR)
        with self._run_lock:
            y = chunked(mono, self._window, int(self.chunk_s * SR), int(self.overlap_s * SR), progress)
        T_out = int(round(T * SR / sr))
        y = y[:, :T_out] if y.shape[-1] >= T_out else np.pad(y, ((0, 0), (0, T_out - y.shape[-1])))
        y = np.clip(np.nan_to_num(y), -1.0, 1.0)
        return np.repeat(y, C, 0).astype(np.float32), SR


ENHANCER = ClearerVoiceEnhancer()
