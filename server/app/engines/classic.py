"""Classic (no ML) speech enhancer: noisereduce spectral gating + downward expander.

Works with only numpy/scipy/noisereduce installed, so the app is usable without torch.
Two passes: a stationary gate (noise profile estimated from the quietest frames) for hiss/hum,
then a gentler non-stationary gate for babble/fluctuating noise, then a downward expander that
pushes the remaining between-word noise floor down."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.signal import lfilter

from .base import Enhancer, Progress, _noop

CHUNK_S = 30.0
OVERLAP_S = 1.0


def _quiet_noise_clip(x: np.ndarray, sr: int, seconds: float = 2.0) -> np.ndarray:
    """Concatenate the quietest 50 ms frames (~10%) as a noise profile."""
    hop = int(sr * 0.05)
    n = x.size // hop
    if n < 4:
        return x
    frames = x[: n * hop].reshape(n, hop)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    k = max(2, min(n, int(seconds * sr / hop), n // 10 or 2))
    idx = np.sort(np.argsort(rms)[:k])
    return frames[idx].reshape(-1)


def _expander(x: np.ndarray, sr: int, depth_db: float = 12.0) -> np.ndarray:
    """Downward expander, threshold set ~30 dB under the speech level."""
    hop = int(sr * 0.01)
    n = math.ceil(x.size / hop)
    pad = np.pad(x, (0, n * hop - x.size))
    env = 20 * np.log10(np.sqrt(np.mean(pad.reshape(n, hop) ** 2, axis=1) + 1e-12))
    active = env[env > -80]
    if active.size < 10:
        return x
    speech = np.percentile(active, 90)
    thr = speech - 30.0
    below = np.clip(thr - env, 0, None)
    gr = -np.minimum(below, depth_db)  # 1:2 expansion, capped
    # open early/hold around speech (max filter over +-30 ms), then smooth the release
    g_open = maximum_filter1d(gr, size=7, mode="nearest")
    coef = math.exp(-1 / 8.0)  # ~80 ms smoothing
    g = lfilter([1 - coef], [1, -coef], g_open, zi=[g_open[0] * coef])[0]
    g = np.maximum(g, g_open)  # never close faster than allowed
    t = (np.arange(n) + 0.5) * hop
    gs = np.interp(np.arange(x.size), t, g)
    return (x * 10 ** (gs / 20)).astype(np.float32)


def _denoise_mono(x: np.ndarray, sr: int) -> np.ndarray:
    import noisereduce as nr

    noise = _quiet_noise_clip(x, sr)
    y = nr.reduce_noise(y=x, sr=sr, y_noise=noise, stationary=True, prop_decrease=0.95,
                        n_fft=2048, n_std_thresh_stationary=1.5, use_torch=False)
    y = nr.reduce_noise(y=y, sr=sr, stationary=False, prop_decrease=0.6, n_fft=2048,
                        time_constant_s=2.0, use_torch=False)
    y = _expander(np.asarray(y, dtype=np.float32), sr)
    return y.astype(np.float32)


class ClassicEnhancer(Enhancer):
    name = "classic"
    label = "Classic (no AI)"
    description = "Spectral gating noise reduction (noisereduce) + expander. CPU only, no model download. Lower quality, but always available."
    priority = 0

    def available(self):
        try:
            import noisereduce  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            return False, f"noisereduce not installed: {exc}"
        return True, None

    def load(self, device: str) -> None:
        import noisereduce  # noqa: F401

    def enhance(self, audio: np.ndarray, sr: int, progress: Progress = _noop) -> tuple[np.ndarray, int]:
        audio = np.asarray(audio, dtype=np.float32)
        ch, n = audio.shape
        chunk = int(CHUNK_S * sr)
        ov = int(OVERLAP_S * sr)
        starts = list(range(0, max(1, n), chunk)) if n > chunk + ov else [0]
        out = np.zeros_like(audio)
        total = len(starts) * ch
        done = 0
        fade_in = np.linspace(0, 1, ov, dtype=np.float32) if ov else None
        for c in range(ch):
            for i, s in enumerate(starts):
                a = max(0, s - ov) if i > 0 else 0
                e = n if i == len(starts) - 1 else min(n, s + chunk)
                y = _denoise_mono(audio[c, a:e], sr)
                if i > 0 and ov and s - a == ov:
                    out[c, a:s] = out[c, a:s] * (1 - fade_in) + y[:ov] * fade_in
                    out[c, s:e] = y[ov:]
                else:
                    out[c, a:e] = y
                done += 1
                progress(done / total)
        return out, sr


ENHANCER = ClassicEnhancer()
