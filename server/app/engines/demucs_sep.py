"""Demucs v4 (htdemucs, MIT) music/speech separation.

vocals = htdemucs "vocals" stem, music = drums + bass + other. Runs at the model's 44.1 kHz internally,
returns audio at the input sr with the input channel count. Long files are processed in 60 s windows with
a 2 s crossfade (demucs itself further splits into ~8 s segments), so RAM stays bounded.
Env: OE_DEMUCS_MODEL (default htdemucs), OE_DEMUCS_DEVICE (default: OE_DEVICE/auto -> mps/cuda/cpu),
OE_DEMUCS_SHIFTS (default 0 / 1 pass).
"""
from __future__ import annotations

import os
import threading

import numpy as np

from ._util import LoadOnce, chunked, enable_mps_fallback, has_modules, models_dir, resample
from .base import Progress, Separator, _noop


class DemucsSeparator(LoadOnce, Separator):
    name = "demucs"
    label = "Demucs htdemucs"

    def __init__(self) -> None:
        self.model = None
        self.model_name = os.environ.get("OE_DEMUCS_MODEL", "htdemucs")
        self.preferred_device = os.environ.get("OE_DEMUCS_DEVICE") or None
        self.shifts = int(os.environ.get("OE_DEMUCS_SHIFTS", "0") or 0)
        self.chunk_s, self.overlap_s = 60.0, 2.0
        self._run_lock = threading.Lock()

    def available(self):
        missing = has_modules("torch", "demucs")
        if missing:
            return False, f"python package '{missing}' not installed"
        return True, None

    def load(self, device: str) -> None:
        self._ensure(self.preferred_device or device)

    def _load_impl(self, device: str) -> None:
        if device == "mps":
            enable_mps_fallback()
        from demucs.pretrained import get_model

        local = models_dir() / "demucs"
        if (local / f"{self.model_name}.yaml").is_file():
            model = get_model(self.model_name, repo=local)
        else:
            model = get_model(self.model_name)
        model.eval()
        self.model = model
        self.device = device

    def _unload_impl(self) -> None:
        self.model = None

    def _sep_window(self, x: np.ndarray) -> np.ndarray:
        """x (2, t) @ model sr -> (2 [vocals, music], 2ch, t) packed as (4, t)."""
        import torch
        from demucs.apply import apply_model

        m = self.model
        wav = torch.from_numpy(np.ascontiguousarray(x))
        with torch.inference_mode():
            out = apply_model(m, wav[None], shifts=self.shifts, split=True, overlap=0.25,
                              device=self.device, progress=False)[0]  # (S, 2, t)
        names = list(m.sources)
        vi = names.index("vocals")
        voc = out[vi]
        mus = out.sum(0) - voc
        return torch.cat([voc, mus], 0).cpu().numpy().astype(np.float32)

    def separate(self, audio: np.ndarray, sr: int, progress: Progress = _noop) -> dict[str, np.ndarray]:
        self._ensure(self.preferred_device)
        x = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        C, T = x.shape
        msr = int(self.model.samplerate)
        st = x if C == 2 else (np.repeat(x[:1], 2, 0) if C == 1 else x[:2])
        st = resample(st, sr, msr)
        ref = st.mean(0)
        mean, std = float(ref.mean()), float(ref.std()) or 1.0
        st = (st - mean) / (std + 1e-8)
        with self._run_lock:
            y = chunked(st, self._sep_window, int(self.chunk_s * msr), int(self.overlap_s * msr), progress)
        y = y * std + mean  # undo normalisation (mean goes to both stems: tiny, negligible)
        y = resample(y, msr, sr)
        def fit(a):
            a = a[:, :T] if a.shape[-1] >= T else np.pad(a, ((0, 0), (0, T - a.shape[-1])))
            if C == 1:
                a = a.mean(0, keepdims=True)
            elif C > 2:
                a = np.concatenate([a, np.repeat(a.mean(0, keepdims=True), C - 2, 0)], 0)
            return a.astype(np.float32)
        return {"vocals": fit(y[:2]), "music": fit(y[2:])}


SEPARATOR = DemucsSeparator()
