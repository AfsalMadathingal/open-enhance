import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="oe-test-"))
os.environ.setdefault("OE_DATA_DIR", str(_TMP / "data"))
os.environ.setdefault("OE_WORKERS", "1")
os.environ.setdefault("OE_DEFAULT_ENGINE", "classic")

SR = 48000


def speechlike(seconds: float = 4.0, sr: int = SR, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    f0 = 150 + 20 * np.sin(2 * np.pi * 0.5 * t)
    x = sum(np.sin(2 * np.pi * np.cumsum(f0 * k) / sr) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * 2.0 * t) > 0).astype(np.float32)
    env = np.convolve(env, np.hanning(960) / 480, mode="same")
    return (0.3 * x * env).astype(np.float32) + 0.0 * rng.standard_normal(t.size).astype(np.float32)


@pytest.fixture(scope="session")
def tmpdir_s():
    return _TMP


@pytest.fixture(scope="session")
def noisy_wav(tmpdir_s) -> Path:
    rng = np.random.default_rng(1)
    x = speechlike(4.0)
    x = x + 0.03 * rng.standard_normal(x.size).astype(np.float32)
    p = tmpdir_s / "noisy.wav"
    sf.write(str(p), x, SR)
    return p


@pytest.fixture(scope="session")
def stereo_mp3(tmpdir_s) -> Path:
    x = speechlike(3.0, 44100)
    st = np.stack([x, 0.5 * x], axis=1)
    w = tmpdir_s / "st.wav"
    sf.write(str(w), st, 44100)
    p = tmpdir_s / "st.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(w), "-b:a", "192k", str(p)], check=True)
    return p


@pytest.fixture(scope="session")
def test_video(tmpdir_s, noisy_wav) -> Path:
    p = tmpdir_s / "clip.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=15:duration=4",
        "-i", str(noisy_wav), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p),
    ], check=True)
    return p
