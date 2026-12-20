import numpy as np

from server.app import audio_io


def test_decode_mono_wav(noisy_wav):
    a = audio_io.decode(noisy_wav)
    assert a.dtype == np.float32 and a.shape[0] == 1
    assert abs(a.shape[1] / 48000 - 4.0) < 0.01


def test_decode_stereo_mp3_resamples(stereo_mp3):
    info = audio_io.probe(stereo_mp3)
    assert info["channels"] == 2 and not info["has_video"]
    a = audio_io.decode(stereo_mp3)
    assert a.shape[0] == 2
    assert abs(a.shape[1] / 48000 - 3.0) < 0.1
    # right channel is ~half the left
    r = np.std(a[1]) / np.std(a[0])
    assert 0.4 < r < 0.6


def test_video_probe_and_decode(test_video):
    info = audio_io.probe(test_video)
    assert info["has_video"] and info["has_audio"]
    a = audio_io.decode(test_video)
    assert a.shape[0] == 1 and a.shape[1] > 48000 * 3


def test_encode_roundtrip(tmp_path):
    x = (0.5 * np.sin(2 * np.pi * 440 * np.arange(48000) / 48000)).astype(np.float32)[None]
    x = np.repeat(x, 2, axis=0)
    for fmt in ("wav", "flac", "mp3", "m4a"):
        p = audio_io.encode(x, tmp_path / f"o.{fmt}", fmt)
        info = audio_io.probe(p)
        assert info["channels"] == 2, fmt
        y = audio_io.decode(p)
        assert y.shape[0] == 2
        assert abs(np.std(y) - np.std(x)) < 0.02, fmt


def test_remux_video(test_video, tmp_path):
    a = audio_io.decode(test_video) * 0.5
    out = audio_io.remux_video(test_video, a, tmp_path / "out.mp4")
    info = audio_io.probe(out)
    assert info["has_video"] and info["has_audio"]
    assert abs(info["duration"] - 4.0) < 0.3


def test_resample():
    x = np.random.default_rng(0).standard_normal((1, 16000)).astype(np.float32)
    y = audio_io.resample(x, 16000, 48000)
    assert y.shape == (1, 48000) and y.dtype == np.float32
