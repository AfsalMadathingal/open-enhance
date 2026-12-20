"""ffmpeg/ffprobe based audio I/O. Internal format: float32 (channels, samples) @ 48 kHz."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

from .config import settings

SR = 48000


class AudioError(RuntimeError):
    pass


def _run(cmd: list[str], input_bytes: Optional[bytes] = None) -> bytes:
    try:
        p = subprocess.run(cmd, input=input_bytes, capture_output=True, check=False)
    except FileNotFoundError as exc:
        raise AudioError(f"{cmd[0]} not found; install ffmpeg") from exc
    if p.returncode != 0:
        err = p.stderr.decode(errors="replace").strip().splitlines()
        raise AudioError(f"{Path(cmd[0]).name} failed: {' | '.join(err[-4:])}")
    return p.stdout


def probe(path: str | Path) -> dict:
    """Returns {duration, channels, sample_rate, has_video, has_audio}."""
    out = _run([settings.ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)])
    info = json.loads(out or b"{}")
    streams = info.get("streams", [])
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    video = [
        s for s in streams
        if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
    ]
    dur = info.get("format", {}).get("duration")
    if dur is None and audio:
        dur = audio[0].get("duration")
    return {
        "duration": float(dur) if dur not in (None, "N/A") else 0.0,
        "channels": int(audio[0].get("channels", 1)) if audio else 0,
        "sample_rate": int(audio[0].get("sample_rate", 0) or 0) if audio else 0,
        "has_audio": bool(audio),
        "has_video": bool(video),
    }


def decode(path: str | Path, sr: int = SR, max_channels: int = 2) -> np.ndarray:
    """Decode any audio/video file to float32 (channels, samples) at sr. Stereo kept if stereo
    (more channels are downmixed to stereo), mono stays mono."""
    info = probe(path)
    if not info["has_audio"]:
        raise AudioError("file has no audio stream")
    ch = 1 if info["channels"] <= 1 else min(max_channels, info["channels"])
    raw = _run([
        settings.ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-map", "0:a:0",
        "-ac", str(ch), "-ar", str(sr), "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1",
    ])
    a = np.frombuffer(raw, dtype="<f4")
    a = a[: (a.size // ch) * ch].reshape(-1, ch).T
    return np.ascontiguousarray(a, dtype=np.float32)


def write_wav(path: str | Path, audio: np.ndarray, sr: int = SR, subtype: str = "FLOAT") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(audio, dtype=np.float32).T, sr, subtype=subtype)
    return path


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), sr


FORMATS = {
    # ext: (ffmpeg codec args, mime)
    "wav": (["-c:a", "pcm_s24le"], "audio/wav"),
    "flac": (["-c:a", "flac", "-sample_fmt", "s32"], "audio/flac"),
    "mp3": (["-c:a", "libmp3lame", "-b:a", "320k"], "audio/mpeg"),
    "m4a": (["-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart"], "audio/mp4"),
}


def encode(audio: np.ndarray, out_path: str | Path, fmt: str, sr: int = SR, bitrate: Optional[str] = None) -> Path:
    """Encode float32 (channels, samples) to wav/flac/mp3/m4a."""
    fmt = fmt.lower()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "wav":
        sf.write(str(out_path), np.clip(audio, -1, 1).T, sr, subtype="PCM_24")
        return out_path
    if fmt not in FORMATS:
        raise AudioError(f"unsupported format {fmt}")
    args = list(FORMATS[fmt][0])
    if bitrate and "-b:a" in args:
        args[args.index("-b:a") + 1] = bitrate
    a = np.ascontiguousarray(np.clip(audio, -1, 1).T, dtype="<f4")
    ch = audio.shape[0]
    _run([
        settings.ffmpeg, "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(sr), "-ac", str(ch),
        "-i", "pipe:0", *args, str(out_path),
    ], input_bytes=a.tobytes())
    return out_path


def encode_preview(audio: np.ndarray, out_path: str | Path, sr: int = SR) -> Path:
    """Browser preview mp3 (48 kHz, VBR-ish bitrate from config)."""
    return encode(audio, out_path, "mp3", sr=sr, bitrate=settings.preview_bitrate)


def remux_video(video_src: str | Path, audio: np.ndarray, out_path: str | Path, sr: int = SR) -> Path:
    """Copy the video stream of video_src and replace its audio with `audio` (AAC)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    a = np.ascontiguousarray(np.clip(audio, -1, 1).T, dtype="<f4")
    ch = audio.shape[0]
    base = [
        settings.ffmpeg, "-nostdin", "-v", "error", "-y", "-i", str(video_src),
        "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "-i", "pipe:0",
        "-map", "0:v:0", "-map", "1:a:0",
    ]
    tail = ["-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", str(out_path)]
    try:
        _run(base + ["-c:v", "copy"] + tail, input_bytes=a.tobytes())
    except AudioError:
        # source codec not mp4-compatible (e.g. VP9 in webm on old ffmpeg): re-encode video
        _run(base + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p"] + tail,
             input_bytes=a.tobytes())
    return out_path


def resample(audio: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    if sr_in == sr_out:
        return audio.astype(np.float32, copy=False)
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr_in), int(sr_out))
    return resample_poly(audio, sr_out // g, sr_in // g, axis=-1).astype(np.float32)
