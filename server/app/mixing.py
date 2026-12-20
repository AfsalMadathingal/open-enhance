"""Stem mixing. Formula (must match the browser preview):

    out = strength*enhanced + (1-strength)*original*g + music*music_stem*g + background*background_stem*g

with g = 10**(enhanced_gain_db/20) from gain.json, then optional loudness normalise + limiter."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from . import postfx
from .audio_io import SR, read_wav


def db_to_lin(db: float) -> float:
    return float(10 ** (db / 20))


def _fit(a: Optional[np.ndarray], ch: int, n: int) -> Optional[np.ndarray]:
    if a is None:
        return None
    if a.shape[0] != ch:
        a = np.repeat(a.mean(axis=0, keepdims=True), ch, axis=0) if a.shape[0] != 1 else np.repeat(a, ch, axis=0)
    if a.shape[1] < n:
        a = np.pad(a, ((0, 0), (0, n - a.shape[1])))
    return a[:, :n]


def mix(stems: dict[str, Optional[np.ndarray]], strength: float = 0.8, music: float = 0.1,
        background: float = 0.1, gain_db: float = 0.0) -> np.ndarray:
    """stems: enhanced (required), original, music, background. All (ch, n) float32 @ same sr."""
    enh = stems["enhanced"]
    ch, n = enh.shape
    s = float(np.clip(strength, 0, 1))
    m = float(np.clip(music, 0, 1))
    b = float(np.clip(background, 0, 1))
    g = np.float32(db_to_lin(gain_db))
    out = enh.astype(np.float32) * np.float32(s)
    for key, w in (("original", 1 - s), ("music", m), ("background", b)):
        a = _fit(stems.get(key), ch, n)
        if a is not None and w > 0:
            out += a * np.float32(w) * g
    return out


def load_stems(job_dir: Path) -> tuple[dict[str, Optional[np.ndarray]], float]:
    job_dir = Path(job_dir)
    stems: dict[str, Optional[np.ndarray]] = {}
    for name in ("enhanced", "original", "music", "background"):
        p = job_dir / f"{name}.wav"
        stems[name] = read_wav(p)[0] if p.exists() else None
    gain = 0.0
    gp = job_dir / "gain.json"
    if gp.exists():
        gain = float(json.loads(gp.read_text()).get("enhanced_gain_db", 0.0))
    return stems, gain


def render(job_dir: Path, strength: float = 0.8, music: float = 0.1, background: float = 0.1,
           normalize: bool = True, target_lufs: float = -16.0, ceiling_db: float = -1.0,
           sr: int = SR) -> np.ndarray:
    stems, gain = load_stems(job_dir)
    if stems.get("enhanced") is None:
        raise FileNotFoundError("enhanced stem missing")
    out = mix(stems, strength, music, background, gain)
    if normalize:
        out, _ = postfx.normalize_loudness(out, sr, target_lufs)
    return postfx.limit(out, sr, ceiling_db)
