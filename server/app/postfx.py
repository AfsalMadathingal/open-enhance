"""Speech polish after the enhancer. All vectorised numpy/scipy (fast on hour-long files).

Chain: high-pass 75 Hz -> de-mud / presence EQ -> de-esser -> compressor -> loudness normalise
(-16 LUFS, pyloudnorm) -> lookahead peak limiter (-1 dBFS ceiling, with a little margin for
inter-sample peaks)."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, lfilter, sosfilt

SR = 48000


# ---------------------------------------------------------------- filters
def _peaking(f0: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    A = 10 ** (gain_db / 40)
    w = 2 * math.pi * f0 / sr
    alpha = math.sin(w) / (2 * q)
    b = [1 + alpha * A, -2 * math.cos(w), 1 - alpha * A]
    a = [1 + alpha / A, -2 * math.cos(w), 1 - alpha / A]
    return np.array([[b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]]])


def _high_shelf(f0: float, gain_db: float, sr: int, s: float = 0.7) -> np.ndarray:
    A = 10 ** (gain_db / 40)
    w = 2 * math.pi * f0 / sr
    alpha = math.sin(w) / 2 * math.sqrt((A + 1 / A) * (1 / s - 1) + 2)
    c = math.cos(w)
    sa = 2 * math.sqrt(A) * alpha
    b0 = A * ((A + 1) + (A - 1) * c + sa)
    b1 = -2 * A * ((A - 1) + (A + 1) * c)
    b2 = A * ((A + 1) + (A - 1) * c - sa)
    a0 = (A + 1) - (A - 1) * c + sa
    a1 = 2 * ((A - 1) - (A + 1) * c)
    a2 = (A + 1) - (A - 1) * c - sa
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]])


def _sos(audio: np.ndarray, sos: np.ndarray) -> np.ndarray:
    return sosfilt(sos.astype(np.float32), audio, axis=-1).astype(np.float32, copy=False)


def highpass(audio: np.ndarray, sr: int = SR, freq: float = 75.0) -> np.ndarray:
    return _sos(audio, butter(4, freq, btype="highpass", fs=sr, output="sos"))


def eq(audio: np.ndarray, sr: int = SR) -> np.ndarray:
    sos = np.vstack([
        _peaking(250.0, -2.0, 1.0, sr),    # de-mud
        _peaking(3500.0, 2.0, 0.9, sr),    # presence
        _high_shelf(10000.0, 1.0, sr),     # air
    ])
    return _sos(audio, sos)


# ---------------------------------------------------------------- envelopes
def _frame_env(x: np.ndarray, hop: int) -> np.ndarray:
    """RMS per hop (mono envelope over channels). x: (ch, n) -> (frames,)"""
    n = x.shape[-1]
    frames = max(1, math.ceil(n / hop))
    pad = frames * hop - n
    sq = np.mean(np.square(x, dtype=np.float32), axis=0)
    if pad:
        sq = np.pad(sq, (0, pad))
    return np.sqrt(sq.reshape(frames, hop).mean(axis=1) + 1e-12)


def _smooth_gain_db(gr_db: np.ndarray, hop: int, sr: int, attack_ms: float, release_ms: float) -> np.ndarray:
    """gr_db <= 0 per frame. Fast-ish attack via min-hold, release via one-pole."""
    fr = sr / hop
    hold = max(1, int(round(attack_ms * 1e-3 * fr)))
    g = minimum_filter1d(gr_db, size=2 * hold + 1, mode="nearest")
    coef = math.exp(-1.0 / max(1.0, release_ms * 1e-3 * fr))
    return lfilter([1 - coef], [1, -coef], g, zi=[g[0] * coef])[0] if g.size else g


def _frames_to_samples(g: np.ndarray, hop: int, n: int) -> np.ndarray:
    t = (np.arange(g.size) + 0.5) * hop
    return np.interp(np.arange(n, dtype=np.float32), t, g).astype(np.float32)


def de_ess(audio: np.ndarray, sr: int = SR, threshold_db: float = -6.0, max_reduction_db: float = 8.0) -> np.ndarray:
    """Reduce the 5-10 kHz band when it dominates the full-band level."""
    if sr < 20000:
        return audio
    hop = int(sr * 0.005)
    band = _sos(audio, butter(2, [5000, min(10000, sr / 2 * 0.95)], btype="bandpass", fs=sr, output="sos"))
    e_full = 20 * np.log10(_frame_env(audio, hop))
    e_band = 20 * np.log10(_frame_env(band, hop))
    over = (e_band - e_full) - threshold_db
    gr = -np.clip(over * 0.6, 0, max_reduction_db)
    gr = _smooth_gain_db(gr, hop, sr, attack_ms=2, release_ms=60)
    g = 10 ** (_frames_to_samples(gr, hop, audio.shape[-1]) / 20)
    return (audio + band * (g - 1.0)).astype(np.float32)


def compress(audio: np.ndarray, sr: int = SR, threshold_db: float = -24.0, ratio: float = 2.5,
             knee_db: float = 6.0, attack_ms: float = 10, release_ms: float = 150,
             ref_db: Optional[float] = None) -> np.ndarray:
    """Gentle RMS compressor. threshold relative to ref_db (speech level) when given."""
    hop = int(sr * 0.005)
    env = 20 * np.log10(_frame_env(audio, hop))
    if ref_db is not None:
        threshold_db = ref_db + threshold_db
    x = env - threshold_db
    # soft knee
    gr = np.where(x <= -knee_db / 2, 0.0,
                  np.where(x >= knee_db / 2, x * (1 / ratio - 1),
                           (1 / ratio - 1) * (x + knee_db / 2) ** 2 / (2 * knee_db)))
    gr = _smooth_gain_db(gr.astype(np.float32), hop, sr, attack_ms, release_ms)
    g = 10 ** (_frames_to_samples(gr, hop, audio.shape[-1]) / 20)
    return (audio * g).astype(np.float32)


def speech_level_db(audio: np.ndarray, sr: int = SR) -> float:
    """Rough active-speech RMS level in dBFS (80th percentile of 50 ms frames)."""
    env = 20 * np.log10(_frame_env(audio, int(sr * 0.05)))
    env = env[env > -70]
    return float(np.percentile(env, 80)) if env.size else -70.0


# ---------------------------------------------------------------- loudness + limiter
def loudness(audio: np.ndarray, sr: int = SR) -> float:
    """Integrated loudness in LUFS (-inf/-70 for silence)."""
    import pyloudnorm as pyln

    if audio.shape[-1] < int(0.5 * sr):
        audio = np.pad(audio, ((0, 0), (0, int(0.5 * sr) - audio.shape[-1])))
    meter = pyln.Meter(sr)
    with np.errstate(divide="ignore"):
        v = meter.integrated_loudness(audio.T)
    return float(v) if np.isfinite(v) else -70.0


def normalize_loudness(audio: np.ndarray, sr: int = SR, target_lufs: float = -16.0,
                       max_gain_db: float = 30.0) -> tuple[np.ndarray, float]:
    cur = loudness(audio, sr)
    if cur <= -69.0:
        return audio, 0.0
    gain_db = float(np.clip(target_lufs - cur, -max_gain_db, max_gain_db))
    return (audio * np.float32(10 ** (gain_db / 20))).astype(np.float32), gain_db


def limit(audio: np.ndarray, sr: int = SR, ceiling_db: float = -1.0, lookahead_ms: float = 1.5,
          release_ms: float = 60.0, margin_db: float = 0.3) -> np.ndarray:
    """Lookahead brickwall limiter. Gain never exceeds what keeps |x| under the ceiling
    (min-filter over 2L then a box-average over L), plus a hold for smooth release.
    `margin_db` approximates true-peak headroom without 4x oversampling."""
    ceil = 10 ** ((ceiling_db - margin_db) / 20)
    peak = np.max(np.abs(audio), axis=0)
    if peak.size == 0 or peak.max() <= ceil:
        return audio.astype(np.float32, copy=False)
    L = max(1, int(sr * lookahead_ms * 1e-3))
    H = max(L, int(sr * release_ms * 1e-3))
    need = np.minimum(1.0, ceil / np.maximum(peak, 1e-9)).astype(np.float32)
    g = minimum_filter1d(need, size=2 * L + 1 + H, mode="nearest", origin=0)
    g = uniform_filter1d(g, size=L, mode="nearest")
    # second smoothing stage for release (keeps g <= need because window <= hold region)
    g = np.minimum(g, uniform_filter1d(minimum_filter1d(g, size=H, mode="nearest"), size=H // 2 + 1, mode="nearest"))
    out = audio * g[None, :]
    return np.clip(out, -ceil, ceil).astype(np.float32)


# ---------------------------------------------------------------- chain
def process(audio: np.ndarray, sr: int = SR, target_lufs: float = -16.0, ceiling_db: float = -1.0,
            progress=lambda _p: None) -> tuple[np.ndarray, float]:
    """Full speech polish chain. Returns (audio, total_gain_db) where total_gain_db is the
    loudness change from input to output (used to match original/background stems)."""
    audio = np.asarray(audio, dtype=np.float32)
    in_lufs = loudness(audio, sr)
    x = highpass(audio, sr)
    progress(0.15)
    x = eq(x, sr)
    progress(0.3)
    x = de_ess(x, sr)
    progress(0.45)
    x = compress(x, sr, threshold_db=-6.0, ref_db=speech_level_db(x, sr))
    progress(0.6)
    x, _ = normalize_loudness(x, sr, target_lufs)
    progress(0.8)
    x = limit(x, sr, ceiling_db)
    progress(1.0)
    out_lufs = loudness(x, sr)
    gain_db = 0.0 if in_lufs <= -69 or out_lufs <= -69 else out_lufs - in_lufs
    return x, float(gain_db)
