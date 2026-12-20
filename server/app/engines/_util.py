"""Shared helpers for ML engines (not an engine itself, not in the registry)."""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import types
from pathlib import Path
from typing import Callable, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]


def models_dir() -> Path:
    """Where pre-fetched weights live (OE_MODELS_DIR, default <repo>/models)."""
    return Path(os.environ.get("OE_MODELS_DIR", REPO_ROOT / "models")).expanduser()


def has_modules(*names: str) -> Optional[str]:
    """Return the first missing top-level module name, or None if all are importable (no import done)."""
    for n in names:
        try:
            if importlib.util.find_spec(n) is None:
                return n
        except (ImportError, ValueError):
            return n
    return None


def resolve_device(device: Optional[str]) -> str:
    """Map a requested device ("auto"/None/"cpu"/"mps"/"cuda") to one torch can use."""
    import torch

    d = (device or os.environ.get("OE_DEVICE") or "auto").lower()
    if d.startswith("cuda") and torch.cuda.is_available():
        return d
    if d == "mps" and torch.backends.mps.is_available():
        return "mps"
    if d == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    return "cpu"


def enable_mps_fallback() -> None:
    # must be set before the first MPS op; lets unsupported ops run on CPU instead of raising
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def free_memory(device: str = "") -> None:
    import gc

    gc.collect()
    try:
        import torch

        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if device == "mps" and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """High quality polyphase resampling along the last axis (float32)."""
    if sr_in == sr_out:
        return x.astype(np.float32, copy=False)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g, axis=-1).astype(np.float32)


def chunked(
    audio: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    chunk: int,
    overlap: int,
    progress: Callable[[float], None] = lambda _: None,
    out_ratio: float = 1.0,
) -> np.ndarray:
    """Run fn over overlapping windows of audio (C, T) and overlap-add with a linear crossfade.

    fn(window (C, t)) must return (C', round(t*out_ratio)). Memory is bounded by the window size.
    """
    C, T = audio.shape
    if T <= chunk + overlap:
        y = fn(audio)
        progress(1.0)
        return y
    hop = chunk
    T_out = int(round(T * out_ratio))
    out: Optional[np.ndarray] = None  # allocated from the first result (fn may change channel count)
    starts = list(range(0, T, hop))
    if T - starts[-1] < overlap and len(starts) > 1:  # avoid a tiny last window
        starts.pop()
    ov_out = int(round(overlap * out_ratio))
    for i, s in enumerate(starts):
        e = T if i == len(starts) - 1 else min(T, s + chunk + overlap)
        y = fn(audio[:, s:e])
        so = int(round(s * out_ratio))
        n = min(y.shape[-1], T_out - so)
        y = y[:, :n].astype(np.float32, copy=False)
        if out is None:
            out = np.zeros((y.shape[0], T_out), dtype=np.float32)
        w = np.ones(n, dtype=np.float32)
        if i > 0 and ov_out > 0:  # fade in over the region shared with the previous window
            k = min(ov_out, n)
            w[:k] = np.linspace(0.0, 1.0, k, dtype=np.float32)
        if i < len(starts) - 1 and ov_out > 0:  # fade out at the tail that the next window covers
            k = min(ov_out, n)
            w[n - k :] *= np.linspace(1.0, 0.0, k, dtype=np.float32)
            # keep only the fade-out (after the fade-in) where both apply
        out[:, so : so + n] += y * w
        progress((i + 1) / len(starts))
    return out


def install_torchaudio_backend_shim() -> None:
    """torchaudio>=2.9 removed torchaudio.backend; deepfilternet 0.5.6 imports AudioMetaData from it."""
    if "torchaudio.backend.common" in sys.modules:
        return
    try:
        import torchaudio.backend.common  # noqa: F401

        return
    except Exception:  # noqa: BLE001
        pass
    from dataclasses import dataclass

    @dataclass
    class AudioMetaData:  # minimal stand-in
        sample_rate: int = 0
        num_frames: int = 0
        num_channels: int = 0
        bits_per_sample: int = 0
        encoding: str = ""

    backend = types.ModuleType("torchaudio.backend")
    common = types.ModuleType("torchaudio.backend.common")
    common.AudioMetaData = AudioMetaData
    backend.common = common
    sys.modules["torchaudio.backend"] = backend
    sys.modules["torchaudio.backend.common"] = common


class LoadOnce:
    """Mixin: thread-safe lazy loading via self._load_impl(device)."""

    _lock: threading.Lock
    _loaded_device: Optional[str] = None

    def _ensure(self, device: Optional[str] = None) -> str:
        if not hasattr(self, "_lock"):
            self._lock = threading.Lock()
        with self._lock:
            if self._loaded_device is None:
                dev = resolve_device(device or getattr(self, "preferred_device", None))
                self._load_impl(dev)
                self._loaded_device = dev
            return self._loaded_device

    def _load_impl(self, device: str) -> None:  # pragma: no cover
        raise NotImplementedError

    def unload(self) -> None:
        dev = self._loaded_device or ""
        self._unload_impl()
        self._loaded_device = None
        free_memory(dev)

    def _unload_impl(self) -> None:
        pass
