#!/usr/bin/env python3
"""Generate test clips in samples/ (48 kHz wav).

  uv run python scripts/make_samples.py            # short clips (~15-25 s)
  uv run python scripts/make_samples.py --long 4   # also a ~4 minute clip for perf tests
  uv run python scripts/make_samples.py --out DIR --seconds 8

Clean speech comes from macOS `say` when available, else a synthetic vowel-like "speech" signal.
Outputs: clean.wav, noisy_white.wav, noisy_pink.wav, babble_hum.wav, speech_music.wav,
reverb.wav, bandlimited_8k.wav, everything_bad.wav (+ long_noisy.wav with --long)."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, lfilter, resample_poly, sosfilt

SR = 48000
ROOT = Path(__file__).resolve().parents[1]
TEXT = [
    "Welcome back to the show. Today we are talking about how to make a home recording sound like a studio.",
    "The microphone was a cheap laptop mic, the room had hard walls, and the air conditioner was running the whole time.",
    "Good speech enhancement removes the noise and the echo, but it keeps the voice natural and easy to listen to.",
    "Let's see whether this open source tool can fix all of that in one click.",
]
VOICES = ["Samantha", "Daniel", "Karen", "Alex"]


def ffmpeg_bin() -> str:
    return shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def say_speech(text: str, voice: str | None = None) -> np.ndarray | None:
    if not shutil.which("say"):
        return None
    with tempfile.TemporaryDirectory() as td:
        aiff, wav = Path(td) / "x.aiff", Path(td) / "x.wav"
        cmd = ["say", "-o", str(aiff)] + (["-v", voice] if voice else []) + [text]
        if subprocess.run(cmd, capture_output=True).returncode != 0:
            if voice:
                return say_speech(text, None)
            return None
        r = subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(aiff), "-ac", "1", "-ar", str(SR), str(wav)],
                           capture_output=True)
        if r.returncode != 0:
            return None
        a, _ = sf.read(str(wav), dtype="float32")
        return a


def synthetic_speech(seconds: float, rng: np.random.Generator) -> np.ndarray:
    """Pitch-varying glottal pulses through moving formant filters, chopped into syllables."""
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f0 = 140 + 30 * np.sin(2 * np.pi * 0.3 * t) + 10 * np.sin(2 * np.pi * 3.1 * t)
    phase = np.cumsum(f0 / SR)
    src = (np.diff(np.floor(phase), prepend=0) > 0).astype(np.float32)
    src = lfilter([1], [1, -0.97], src)
    out = np.zeros(n, dtype=np.float32)
    seg = int(0.15 * SR)
    formants = [(700, 1200), (300, 2300), (500, 900), (400, 2000), (600, 1700)]
    for s in range(0, n, seg):
        f1, f2 = formants[rng.integers(len(formants))]
        x = src[s:s + seg]
        y = np.zeros_like(x)
        for f, bw in ((f1, 90), (f2, 120), (2800, 200)):
            r = np.exp(-np.pi * bw / SR)
            y += lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / SR), r * r], x)
        out[s:s + seg] = y
    syl = (np.sin(2 * np.pi * 3.5 * t) > -0.2).astype(np.float32)
    words = (np.sin(2 * np.pi * 0.4 * t + rng.uniform(0, 6)) > -0.5).astype(np.float32)
    env = np.convolve(syl * words, np.hanning(1200) / 600, mode="same")
    out = out * env
    return (out / (np.abs(out).max() + 1e-9) * 0.5).astype(np.float32)


def make_speech(seconds: float, rng: np.random.Generator, prefer_say: bool = True) -> np.ndarray:
    parts: list[np.ndarray] = []
    total = 0
    i = 0
    while prefer_say and total < seconds * SR and i < 200:
        a = say_speech(TEXT[i % len(TEXT)], VOICES[(i // len(TEXT)) % len(VOICES)])
        if a is None:
            break
        gap = np.zeros(int(SR * rng.uniform(0.3, 0.8)), dtype=np.float32)
        parts += [a, gap]
        total += a.size + gap.size
        i += 1
    if not parts:
        return synthetic_speech(seconds, rng)
    x = np.concatenate(parts)[: int(seconds * SR)]
    x = np.pad(x, (int(0.5 * SR), 0))[: max(int(seconds * SR), x.size)]
    return (x / (np.abs(x).max() + 1e-9) * 0.5).astype(np.float32)


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    w = rng.standard_normal(n)
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    p = lfilter(b, a, w)
    return (p / (np.std(p) + 1e-9)).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2) + 1e-12))


def at_snr(sig: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    noise = noise[: sig.size]
    return (noise * (rms(sig) / rms(noise)) / 10 ** (snr_db / 20)).astype(np.float32)


def babble(speech: np.ndarray, rng: np.random.Generator, voices: int = 5) -> np.ndarray:
    out = np.zeros_like(speech)
    for _ in range(voices):
        out += np.roll(speech, int(rng.integers(SR, max(SR + 1, speech.size - SR)))) * rng.uniform(0.5, 1.0)
    sos = butter(2, [200, 4000], btype="bandpass", fs=SR, output="sos")
    return sosfilt(sos, out).astype(np.float32)


def hum(n: int, f: float = 50.0) -> np.ndarray:
    t = np.arange(n) / SR
    return sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3, 5)).astype(np.float32)


def music_bed(n: int, rng: np.random.Generator) -> np.ndarray:
    """Simple synth chord progression with a bass line and soft drum ticks."""
    t = np.arange(n) / SR
    chords = [(220.0, 277.18, 329.63), (196.0, 246.94, 293.66), (174.61, 220.0, 261.63), (196.0, 246.94, 311.13)]
    bar = 2.0
    out = np.zeros(n, dtype=np.float32)
    for i, s in enumerate(range(0, n, int(bar * SR))):
        e = min(n, s + int(bar * SR))
        tt = t[s:e] - t[s]
        env = np.minimum(1, tt / 0.05) * np.exp(-tt * 0.6)
        notes = chords[i % len(chords)]
        sig = sum(np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt) for f in notes)
        sig += 1.5 * np.sin(2 * np.pi * notes[0] / 2 * tt)
        out[s:e] = sig * env
    beat = int(0.5 * SR)
    tick = rng.standard_normal(int(0.03 * SR)) * np.exp(-np.linspace(0, 8, int(0.03 * SR)))
    for s in range(0, n - tick.size, beat):
        out[s:s + tick.size] += tick * 0.8
    return (out / (np.abs(out).max() + 1e-9)).astype(np.float32)


def room_ir(rt60: float, rng: np.random.Generator, seconds: float | None = None) -> np.ndarray:
    n = int((seconds or rt60 * 1.2) * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    ir = sosfilt(butter(1, 6000, fs=SR, output="sos"), ir)
    ir[0] = 1.0
    for d, g in ((0.007, 0.6), (0.013, 0.45), (0.021, 0.35)):
        ir[int(d * SR)] += g
    return (ir / np.sqrt(np.sum(ir ** 2))).astype(np.float32)


def reverb(x: np.ndarray, rt60: float, rng: np.random.Generator, wet: float = 0.7) -> np.ndarray:
    y = fftconvolve(x, room_ir(rt60, rng))[: x.size]
    y = (1 - wet) * x + wet * y * (rms(x) / (rms(y) + 1e-9))
    return y.astype(np.float32)


def bandlimit_8k(x: np.ndarray) -> np.ndarray:
    lo = resample_poly(x, 1, 6)  # 48k -> 8k
    return resample_poly(lo, 6, 1)[: x.size].astype(np.float32)


def norm(x: np.ndarray, peak: float = 0.89) -> np.ndarray:
    return (x / (np.abs(x).max() + 1e-9) * peak).astype(np.float32)


def write(out: Path, name: str, x: np.ndarray) -> None:
    p = out / name
    sf.write(str(p), x, SR, subtype="PCM_16")
    print(f"  {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}  ({x.size / SR:.1f}s)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "samples"))
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--long", type=float, default=0.0, help="also write long_noisy.wav of N minutes")
    ap.add_argument("--synthetic", action="store_true", help="don't use macOS say")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"generating samples in {out}")
    clean = make_speech(a.seconds, rng, prefer_say=not a.synthetic)
    n = clean.size
    write(out, "clean.wav", norm(clean, 0.7))
    write(out, "noisy_white.wav", norm(clean + at_snr(clean, rng.standard_normal(n).astype(np.float32), 5)))
    write(out, "noisy_pink.wav", norm(clean + at_snr(clean, pink(n, rng), 3)))
    write(out, "babble_hum.wav", norm(clean + at_snr(clean, babble(clean, rng), 8) + at_snr(clean, hum(n), 15)))
    write(out, "speech_music.wav", norm(clean + at_snr(clean, music_bed(n, rng), 6)))
    write(out, "reverb.wav", norm(reverb(clean, 0.8, rng)))
    write(out, "bandlimited_8k.wav", norm(bandlimit_8k(clean + at_snr(clean, pink(n, rng), 20))))
    bad = reverb(clean, 0.6, rng, 0.5) + at_snr(clean, pink(n, rng), 6) + at_snr(clean, hum(n, 60), 18)
    write(out, "everything_bad.wav", norm(bandlimit_8k(bad) * 0.5 + bad * 0.5))
    if a.long > 0:
        reps = int(np.ceil(a.long * 60 * SR / n))
        long = np.tile(clean, reps)[: int(a.long * 60 * SR)]
        long = long + at_snr(long, pink(long.size, rng), 6) + at_snr(long, hum(long.size), 20)
        write(out, "long_noisy.wav", norm(long))
    return 0


if __name__ == "__main__":
    sys.exit(main())
