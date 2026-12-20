"""Job pipeline: decode -> (separate) -> enhance -> post-fx -> residual -> stems + previews."""
from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from . import audio_io, postfx
from .audio_io import SR
from .config import resolve_device, settings
from .engines import get_enhancer, get_separator
from .engines.base import Enhancer, Separator

log = logging.getLogger(__name__)

StageProgress = Callable[[float, str], None]  # (overall 0..1, stage text)

_loaded: set[tuple[str, str]] = set()
_load_lock = threading.Lock()
_engine_locks: dict[str, threading.Lock] = {}


def _engine_lock(key: str) -> threading.Lock:
    with _load_lock:
        return _engine_locks.setdefault(key, threading.Lock())


def ensure_loaded(engine: Enhancer | Separator, device: Optional[str] = None) -> str:
    """Load an engine once per process (cached by engine name + device)."""
    dev = resolve_device(device)
    key = (f"{type(engine).__name__}:{engine.name}", dev)
    if key in _loaded:
        return dev
    with _engine_lock("load:" + key[0]):
        if key not in _loaded:
            t0 = time.time()
            engine.load(dev)
            _loaded.add(key)
            log.info("loaded %s on %s in %.1fs", engine.name, dev, time.time() - t0)
    return dev


def fit_channels(a: np.ndarray, ch: int) -> np.ndarray:
    """Broadcast/downmix (c, n) to ch channels."""
    if a.ndim == 1:
        a = a[None]
    if a.shape[0] == ch:
        return a
    if a.shape[0] == 1:
        return np.repeat(a, ch, axis=0)
    if ch == 1:
        return a.mean(axis=0, keepdims=True)
    return np.repeat(a.mean(axis=0, keepdims=True), ch, axis=0)


def fit_length(a: np.ndarray, n: int) -> np.ndarray:
    if a.shape[-1] == n:
        return a
    if a.shape[-1] > n:
        return a[..., :n]
    return np.pad(a, ((0, 0), (0, n - a.shape[-1])))


def conform(a: np.ndarray, sr: int, ch: int, n: int) -> np.ndarray:
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 1:
        a = a[None]
    a = audio_io.resample(a, sr, SR)
    a = fit_channels(a, ch)
    a = fit_length(a, n)
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(a, dtype=np.float32)


def _sub(progress: StageProgress, lo: float, hi: float, stage: str) -> Callable[[float], None]:
    last = [0.0]

    def cb(p: float) -> None:
        try:
            p = float(min(1.0, max(0.0, p)))
        except Exception:  # noqa: BLE001
            return
        now = time.time()
        if p < 1.0 and now - last[0] < 0.25:
            return
        last[0] = now
        progress(lo + (hi - lo) * p, stage)

    return cb


def run(input_path: Path, job_dir: Path, engine: str = "auto", separate_music: bool = True,
        dereverb: bool = False, progress: StageProgress = lambda p, s: None) -> dict:
    """Process one job. Writes stems into job_dir and returns metadata."""
    job_dir = Path(job_dir)
    (job_dir / "preview").mkdir(parents=True, exist_ok=True)
    meta: dict = {"notes": []}
    timings: dict[str, float] = {}

    # 1. decode
    t0 = time.time()
    progress(0.01, "Decoding audio")
    original = audio_io.decode(input_path, SR)
    ch, n = original.shape
    if n < SR // 10:
        raise ValueError("audio is too short (< 0.1 s)")
    audio_io.write_wav(job_dir / "original.wav", original)
    meta.update(duration=n / SR, sample_rate=SR, channels=ch)
    timings["decode"] = time.time() - t0
    progress(0.05, "Decoded")

    # 2. separate
    music = None
    speech_in = original
    enh_lo = 0.05
    if separate_music:
        sep = get_separator()
        if sep is None:
            meta["notes"].append("music separation unavailable (no separator installed)")
        else:
            t0 = time.time()
            progress(0.05, "Loading separator")
            ensure_loaded(sep)
            with _engine_lock("run:" + sep.name):
                stems = sep.separate(original, SR, _sub(progress, 0.06, 0.35, "Separating music"))
            speech_in = conform(stems["vocals"], SR, ch, n)
            music = conform(stems["music"], SR, ch, n)
            meta["separator"] = sep.name
            timings["separate"] = time.time() - t0
            enh_lo = 0.35
            del stems

    # 3. enhance (optional dereverb engine first)
    if dereverb:
        try:
            dr = get_enhancer("dereverb")
            if dr.available()[0]:
                t0 = time.time()
                ensure_loaded(dr)
                with _engine_lock("run:" + dr.name):
                    y, ysr = dr.enhance(speech_in, SR, _sub(progress, enh_lo, enh_lo + 0.1, "Removing reverb"))
                speech_in = conform(y, ysr, ch, n)
                enh_lo += 0.1
                timings["dereverb"] = time.time() - t0
            else:
                meta["notes"].append("dereverb engine unavailable")
        except KeyError:
            meta["notes"].append("no dereverb engine installed")

    enh = get_enhancer(engine or "auto")
    ok, why = enh.available()
    if not ok:
        raise RuntimeError(f"engine {enh.name} unavailable: {why}")
    meta["engine"] = enh.name
    t0 = time.time()
    progress(enh_lo, f"Loading {enh.label}")
    dev = ensure_loaded(enh)
    meta["device"] = dev
    with _engine_lock("run:" + enh.name):
        y, ysr = enh.enhance(speech_in, SR, _sub(progress, enh_lo, 0.85, f"Enhancing speech ({enh.label})"))
    speech = conform(y, ysr, ch, n)
    del y
    timings["enhance"] = time.time() - t0

    # 4. residual background = original - music - denoised speech (before post-fx, same level)
    progress(0.86, "Computing background")
    background = original - speech
    if music is not None:
        background -= music
    del speech_in

    # 5. post-fx
    t0 = time.time()
    enhanced, gain_db = postfx.process(speech, SR, target_lufs=settings.target_lufs,
                                       progress=_sub(progress, 0.87, 0.92, "Polishing"))
    del speech
    timings["postfx"] = time.time() - t0

    # 6. write stems + previews
    t0 = time.time()
    progress(0.92, "Writing stems")
    g = np.float32(10 ** (gain_db / 20))
    stems_out = {"original": original, "enhanced": enhanced, "background": background}
    if music is not None:
        stems_out["music"] = music
    (job_dir / "gain.json").write_text(json.dumps({"enhanced_gain_db": gain_db, "previews_matched": True}))
    names = list(stems_out)

    def _write_one(name: str) -> None:
        a = stems_out[name]
        audio_io.write_wav(job_dir / f"{name}.wav", a)
        # previews of original/music/background are pre-scaled by the loudness gain (and peak
        # limited) so the browser can mix them linearly with the formula's weights.
        pv = a if name == "enhanced" else postfx.limit(a * g, SR, -1.0)
        audio_io.encode_preview(pv, job_dir / "preview" / f"{name}.mp3")

    from concurrent.futures import ThreadPoolExecutor, as_completed

    with ThreadPoolExecutor(max_workers=min(4, len(names))) as ex:
        futs = [ex.submit(_write_one, nm) for nm in names]
        for i, f in enumerate(as_completed(futs)):
            f.result()
            progress(0.92 + 0.08 * (i + 1) / len(names), "Writing stems")
    timings["write"] = time.time() - t0
    meta["stems"] = names
    meta["enhanced_gain_db"] = gain_db
    meta["timings"] = {k: round(v, 2) for k, v in timings.items()}
    return meta
