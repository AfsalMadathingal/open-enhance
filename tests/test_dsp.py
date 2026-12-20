import numpy as np

from server.app import mixing, postfx
from server.app.engines.classic import ENHANCER as CLASSIC
from tests.conftest import speechlike

SR = 48000


def test_postfx_loudness_and_peak():
    x = (speechlike(10.0) * 0.05)[None]  # quiet input
    y, gain = postfx.process(x, SR, target_lufs=-16.0)
    assert y.shape == x.shape and y.dtype == np.float32
    assert abs(postfx.loudness(y, SR) - (-16.0)) < 1.0
    assert np.abs(y).max() <= 10 ** (-1.0 / 20) + 1e-6
    assert gain > 10  # was boosted


def test_limiter_never_exceeds_ceiling():
    rng = np.random.default_rng(0)
    x = (rng.standard_normal((2, SR * 3)) * 0.5).astype(np.float32)
    y = postfx.limit(x, SR, -1.0)
    assert np.abs(y).max() <= 10 ** (-1.0 / 20) + 1e-6
    assert np.abs(y).max() > 0.7


def test_postfx_silence_is_safe():
    y, gain = postfx.process(np.zeros((1, SR), np.float32), SR)
    assert np.all(np.isfinite(y)) and gain == 0.0


def test_mix_formula():
    n = 1000
    enh = np.full((1, n), 0.5, np.float32)
    orig = np.full((1, n), 0.2, np.float32)
    mus = np.full((1, n), 0.1, np.float32)
    bg = np.full((1, n), 0.4, np.float32)
    stems = {"enhanced": enh, "original": orig, "music": mus, "background": bg}
    out = mixing.mix(stems, strength=0.8, music=0.5, background=0.25, gain_db=6.0)
    g = 10 ** (6 / 20)
    expect = 0.8 * 0.5 + 0.2 * 0.2 * g + 0.5 * 0.1 * g + 0.25 * 0.4 * g
    assert np.allclose(out, expect, atol=1e-5)
    # missing music + mono stem broadcast to stereo enhanced
    stems2 = {"enhanced": np.repeat(enh, 2, 0), "original": orig, "music": None, "background": bg}
    out2 = mixing.mix(stems2, 1.0, 1.0, 0.0)
    assert out2.shape == (2, n) and np.allclose(out2, 0.5)


def test_classic_reduces_noise():
    rng = np.random.default_rng(3)
    clean = speechlike(6.0)
    noise = 0.05 * rng.standard_normal(clean.size).astype(np.float32)
    y, sr = CLASSIC.enhance((clean + noise)[None], SR)
    assert sr == SR and y.shape == (1, clean.size)
    gaps = np.abs(clean) < 1e-4
    assert np.std(y[0][gaps]) < 0.3 * np.std(noise[gaps])
