"""DeepFilterNet3 — fast, real-time capable 48 kHz full-band speech denoiser (MIT/Apache-2.0).

Notes
- deepfilternet 0.5.6 imports `torchaudio.backend.common`, removed in torchaudio>=2.9; we install a tiny shim.
- We do not use df.enhance.enhance() directly because it pins the device via df config; we replicate it with
  an explicit device and chunking (30 s windows, 1 s crossfade) so memory stays bounded on long files.
- Options via env: OE_DF_ATTEN_LIM_DB (e.g. 30 -> leave some noise, sounds more natural; default: unlimited),
  OE_DF_POST_FILTER=1 (extra suppression), OE_DF_DEVICE (default cpu: DF3 is tiny and CPU is ~as fast as MPS).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from ._util import LoadOnce, chunked, enable_mps_fallback, has_modules, install_torchaudio_backend_shim, models_dir
from .base import Enhancer, Progress, _noop

SR = 48000


def _env_float(name: str) -> Optional[float]:
    v = os.environ.get(name, "").strip()
    try:
        return float(v) if v else None
    except ValueError:
        return None


class DeepFilterEnhancer(LoadOnce, Enhancer):
    name = "deepfilternet"
    label = "Fast (DeepFilterNet3)"
    description = (
        "DeepFilterNet3 full-band 48 kHz noise suppression. Very fast (well under real time on CPU), "
        "removes stationary and non-stationary noise; does not restore bandwidth or remove strong reverb."
    )
    priority = 100

    def __init__(self) -> None:
        self.model = None
        self.df_state = None
        self.atten_lim_db: Optional[float] = _env_float("OE_DF_ATTEN_LIM_DB")
        self.post_filter = os.environ.get("OE_DF_POST_FILTER", "") in ("1", "true", "yes")
        self.preferred_device = os.environ.get("OE_DF_DEVICE", "cpu")
        self.chunk_s = 30.0
        self.overlap_s = 1.0

    # ---- interface -------------------------------------------------------------------------
    def available(self):
        missing = has_modules("torch", "torchaudio", "df", "libdf")
        if missing:
            return False, f"python package '{missing}' not installed (uv sync installs deepfilternet)"
        return True, None

    def load(self, device: str) -> None:
        # DF3 is ~2M params; CPU is the sane default unless the user forces OE_DF_DEVICE.
        self._ensure(self.preferred_device or device)

    def _model_dir(self) -> Optional[str]:
        d = models_dir() / "DeepFilterNet3"
        return str(d) if (d / "config.ini").is_file() else None  # None -> package downloads to its cache

    def _load_impl(self, device: str) -> None:
        if device == "mps":
            enable_mps_fallback()
        install_torchaudio_backend_shim()
        from df.enhance import init_df  # noqa: WPS433 (lazy heavy import)

        model, df_state, _ = init_df(
            self._model_dir() or "DeepFilterNet3",
            post_filter=self.post_filter,
            log_level="WARNING",
            log_file=None,
        )
        self.model = model.to(device).eval()
        self.df_state = df_state
        self.device = device

    def _unload_impl(self) -> None:
        self.model = None
        self.df_state = None

    def _run(self, x: np.ndarray) -> np.ndarray:
        """x: (C, T) float32 @48k -> (C, T)."""
        import torch
        import torch.nn.functional as F
        from df.enhance import ModelParams, df_features
        from df.utils import as_complex

        model, df_state, dev = self.model, self.df_state, self.device
        audio = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        C, orig_len = audio.shape
        if hasattr(model, "reset_h0"):
            model.reset_h0(batch_size=C, device=torch.device(dev))
        n_fft, hop = df_state.fft_size(), df_state.hop_size()
        audio = F.pad(audio, (0, n_fft))
        nb_df = getattr(model, "nb_df", getattr(model, "df_bins", ModelParams().nb_df))
        spec, erb_feat, spec_feat = df_features(audio, df_state, nb_df, device=torch.device(dev))
        with torch.inference_mode():
            enh = model(spec.clone(), erb_feat, spec_feat)[0].cpu()
        enh = as_complex(enh.squeeze(1))
        lim_db = self.atten_lim_db
        if lim_db is not None and abs(lim_db) > 0:
            lim = 10 ** (-abs(lim_db) / 20)
            enh = as_complex(spec.squeeze(1).cpu()) * lim + enh * (1 - lim)
        out = df_state.synthesis(enh.numpy())
        d = n_fft - hop
        out = np.asarray(out, dtype=np.float32)[:, d : orig_len + d]
        if out.shape[-1] < orig_len:
            out = np.pad(out, ((0, 0), (0, orig_len - out.shape[-1])))
        return out

    def enhance(self, audio: np.ndarray, sr: int, progress: Progress = _noop):
        from ._util import resample

        self._ensure(self.preferred_device)
        x = np.atleast_2d(np.asarray(audio, dtype=np.float32))
        x = resample(x, sr, SR)
        y = chunked(x, self._run, int(self.chunk_s * SR), int(self.overlap_s * SR), progress)
        return np.clip(y, -1.0, 1.0).astype(np.float32), SR


ENHANCER = DeepFilterEnhancer()
