"""Dereverberation (room echo removal) as an Enhancer named "dereverb".

The pipeline runs get_enhancer("dereverb") BEFORE the main enhancer when job.dereverb is true; priority -1
so "auto" never picks it. It returns the input with the reverb tail removed (noise is kept: the main
enhancer removes it afterwards).

Method: WPE (Weighted Prediction Error, Nakatani/Yoshioka) via nara_wpe (MIT, pure numpy). WPE predicts the
late reverberation of each STFT bin from past frames and subtracts it. It is linear, so it adds no
musical-noise artifacts and keeps the voice natural; it must run BEFORE a neural denoiser (it assumes a
linear convolutive model). Multichannel input is dereverberated jointly.

Tuning env: OE_WPE_TAPS (default 30 frames of 10.7 ms hop -> ~320 ms prediction window; tuned on
synthetic RT60=0.6 s rooms: 10->30 taps improves log-spectral distance 4.55->4.17 dB), OE_WPE_DELAY (2), OE_WPE_ITER (3), OE_WPE_MIX (1.0 = full dereverb; 0.7 keeps a little room).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

from ._util import chunked, has_modules, resample
from .base import Enhancer, Progress, _noop

WORK_SR = 48000
NFFT = 2048  # at 48 kHz: 42.7 ms window
HOP = 512  # 10.7 ms


def available() -> tuple[bool, Optional[str]]:
    missing = has_modules("nara_wpe", "scipy", "threadpoolctl")
    return (False, f"python package '{missing}' not installed") if missing else (True, None)


def _highly_correlated(x: np.ndarray, thr: float = 0.95) -> bool:
    step = max(1, x.shape[-1] // 2_000_000)  # subsample for speed
    a, b = x[0, ::step].astype(np.float64), x[1, ::step].astype(np.float64)
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return bool(den > 0 and (a * b).sum() / den > thr)


def _wpe_block(x: np.ndarray, taps: int, delay: int, iters: int) -> np.ndarray:
    """x: (C, t) float -> (C, t) dereverberated."""
    from nara_wpe.wpe import wpe_v8
    from scipy.signal import istft, stft
    from threadpoolctl import threadpool_limits

    _, _, X = stft(x, fs=WORK_SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP)
    Y = np.ascontiguousarray(X.transpose(1, 0, 2)).astype(np.complex64)  # (C, F, T) -> (F, C, T) as nara_wpe expects
    # nara_wpe does thousands of tiny per-bin BLAS calls; multithreaded OpenBLAS spins and becomes ~100x
    # slower (measured: >300 s vs 3 s for 20 s of audio). Single-threaded BLAS is the fast path here.
    with threadpool_limits(limits=1, user_api="blas"):
        Z = wpe_v8(Y, taps=taps, delay=delay, iterations=iters, statistics_mode="full")
    _, z = istft(Z.transpose(1, 0, 2), fs=WORK_SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP)
    z = np.real(z[:, : x.shape[-1]])
    if z.shape[-1] < x.shape[-1]:
        z = np.pad(z, ((0, 0), (0, x.shape[-1] - z.shape[-1])))
    return z.astype(np.float32)


def dereverb(
    audio: np.ndarray,
    sr: int,
    progress: Progress = _noop,
    taps: Optional[int] = None,
    delay: Optional[int] = None,
    iterations: Optional[int] = None,
    mix: Optional[float] = None,
    block_s: float = 10.0,
) -> np.ndarray:
    """Remove room echo/reverb. audio float32 (C, T) -> float32 (C, T) at the same sr.
    Processed in 10 s blocks with 1 s crossfade so memory stays bounded (the WPE tap stack is
    F x (C*taps) x frames complex: ~0.5 GB per mono 10 s block at 30 taps). Near-identical stereo
    (typical podcast/phone recordings) is processed as one mid channel, which is ~4x cheaper."""
    env = os.environ.get
    taps = int(taps or env("OE_WPE_TAPS", 30))
    delay = int(delay or env("OE_WPE_DELAY", 2))
    iterations = int(iterations or env("OE_WPE_ITER", 3))
    mix = float(mix if mix is not None else env("OE_WPE_MIX", 1.0))
    x = np.atleast_2d(np.asarray(audio, dtype=np.float32))
    C, T = x.shape
    xw = resample(x, sr, WORK_SR)
    as_mono = C > 1 and _highly_correlated(xw)
    if as_mono:
        xw = xw.mean(0, keepdims=True)
    y = chunked(xw, lambda b: _wpe_block(b, taps, delay, iterations), int(block_s * WORK_SR), WORK_SR, progress)
    y = resample(y, WORK_SR, sr)[:, :T]
    if as_mono:
        y = np.repeat(y, C, 0)
    if y.shape[-1] < T:
        y = np.pad(y, ((0, 0), (0, T - y.shape[-1])))
    if mix < 1.0:
        y = mix * y + (1.0 - mix) * x
    return y.astype(np.float32)


class DereverbEnhancer(Enhancer):
    name = "dereverb"
    label = "Dereverb (WPE)"
    description = "Removes room echo/reverb (WPE). Pre-stage run before the main enhancer when 'dereverb' is on."
    priority = -1

    def available(self):
        return available()

    def enhance(self, audio: np.ndarray, sr: int, progress: Progress = _noop):
        return dereverb(audio, sr, progress), sr


ENHANCER = DereverbEnhancer()
