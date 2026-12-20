#!/usr/bin/env python
"""Benchmark enhancer engines: speed (real-time factor), peak memory and quality proxies.

    uv run python scripts/make_samples.py                     # creates samples/*.wav (clean.wav = reference)
    uv run python scripts/bench_engines.py                    # all available engines, default device
    uv run python scripts/bench_engines.py --engines deepfilternet clearervoice --devices cpu mps
    uv run python scripts/bench_engines.py --clips samples/reverb.wav my.wav --out /tmp/bench

Each (engine, device) runs in its own subprocess so peak RSS is per engine and models never coexist in RAM.
Metrics per clip:
  rtf      processing seconds / audio seconds (after model load; first window includes warm-up)
  si_snr   scale-invariant SNR vs samples/clean.wav (dB, higher=better; meaningless for generative engines
           like resemble whose output phase differs - use lsd/dnsmos for those)
  lsd      log-spectral distance vs clean (dB, lower=better, phase-insensitive)
  dnsmos   Microsoft DNSMOS P.835 SIG/BAK/OVRL (1-5, no reference needed); needs onnxruntime (dev group)
           and models/dnsmos/sig_bak_ovr.onnx (scripts/download_models.py --with-eval)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------- metrics
def _mono(x):
    return x if x.ndim == 1 else x.mean(axis=1 if x.shape[0] > x.shape[-1] else 0)


def si_snr(ref, est):
    n = min(len(ref), len(est)); ref, est = ref[:n], est[:n]
    a = np.dot(est, ref) / (np.dot(ref, ref) + 1e-12)
    e = est - a * ref
    return float(10 * np.log10(np.sum((a * ref) ** 2) / (np.sum(e ** 2) + 1e-12) + 1e-12))


def lsd(ref, est, sr):
    from scipy.signal import stft

    n = min(len(ref), len(est))
    _, _, R = stft(ref[:n], sr, nperseg=2048)
    _, _, E = stft(est[:n], sr, nperseg=2048)
    r = 10 * np.log10(np.abs(R) ** 2 + 1e-8)
    e = 10 * np.log10(np.abs(E) ** 2 + 1e-8)
    e = e - np.median(e - r)
    return float(np.mean(np.sqrt(np.mean((r - e) ** 2, axis=0))))


_DNS = None


def dnsmos(x, sr):
    global _DNS
    model = ROOT / "models" / "dnsmos" / "sig_bak_ovr.onnx"
    if not model.is_file():
        return None
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    from scipy.signal import resample_poly

    if _DNS is None:
        _DNS = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
    p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    y = resample_poly(x, 16000, sr).astype(np.float32)
    L = int(9.01 * 16000)
    while len(y) < L:
        y = np.concatenate([y, y])
    out = []
    for s in range(0, len(y) - L + 1, 16000):
        o = _DNS.run(None, {"input_1": y[s : s + L][None]})[0][0]
        out.append([p_sig(o[0]), p_bak(o[1]), p_ovr(o[2])])
    m = np.mean(out, 0)
    return {"sig": round(float(m[0]), 2), "bak": round(float(m[1]), 2), "ovrl": round(float(m[2]), 2)}


# ---------------------------------------------------------------- worker
def worker(engine: str, device: str, clips: list[str], out_dir: str) -> None:
    import resource

    os.environ.setdefault("OE_DEVICE", device)
    for k in ("OE_DF_DEVICE", "OE_RESEMBLE_DEVICE", "OE_CLEARVOICE_DEVICE", "OE_DEMUCS_DEVICE"):
        os.environ[k] = device
    from server.app.engines import get_enhancer

    e = get_enhancer(engine)
    ok, why = e.available()
    if not ok:
        print(json.dumps({"engine": engine, "device": device, "error": why})); return
    t = time.time(); e.load(device); load_s = time.time() - t
    clean_p = ROOT / "samples" / "clean.wav"
    clean = _mono(sf.read(clean_p, dtype="float32")[0]) if clean_p.is_file() else None
    for c in clips:
        x, sr = sf.read(c, dtype="float32", always_2d=True)
        x = x.T
        t = time.time(); y, osr = e.enhance(x, sr); dt = time.time() - t
        res = {"engine": engine, "device": device, "clip": Path(c).name, "seconds": round(x.shape[1] / sr, 1),
               "load_s": round(load_s, 1), "rtf": round(dt / (x.shape[1] / sr), 3), "out_sr": osr,
               "shape_ok": y.ndim == 2 and y.shape[0] == x.shape[0], "peak": round(float(np.abs(y).max()), 3)}
        ym = y.mean(0)
        if clean is not None and osr == 48000 and abs(len(clean) - len(ym)) < 48000 and "long" not in c:
            res["si_snr"] = round(si_snr(clean, ym), 2)
            res["lsd"] = round(lsd(clean, ym, osr), 2)
        res["dnsmos"] = dnsmos(ym, osr)
        if out_dir:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            sf.write(Path(out_dir) / f"{Path(c).stem}__{engine}_{device}.wav", y.T, osr)
        res["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6), 2)
        print(json.dumps(res), flush=True)


# ---------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engines", nargs="+")
    ap.add_argument("--devices", nargs="+", default=["auto"])
    ap.add_argument("--clips", nargs="+")
    ap.add_argument("--out", default="", help="write enhanced files here")
    ap.add_argument("--json", default="", help="append raw JSON lines to this file")
    ap.add_argument("--_worker", nargs=2, help=argparse.SUPPRESS)
    a = ap.parse_args()
    clips = a.clips or [str(p) for p in sorted((ROOT / "samples").glob("*.wav")) if p.name != "clean.wav"]
    if a._worker:
        worker(a._worker[0], a._worker[1], clips, a.out)
        return 0
    if not clips:
        print("no clips: run scripts/make_samples.py or pass --clips"); return 1
    if not a.engines:
        from server.app.engines import list_enhancers

        a.engines = [e.name for e in list_enhancers() if e.available()[0] and e.priority >= 0]
    in_clean = None
    if (ROOT / "samples" / "clean.wav").is_file():
        x, sr = sf.read(ROOT / "samples" / "clean.wav", dtype="float32", always_2d=True)
        in_clean = (x.mean(1), sr)
    rows = []
    # baseline (unprocessed input)
    for c in clips:
        x, sr = sf.read(c, dtype="float32", always_2d=True); xm = x.mean(1)
        r = {"engine": "(input)", "device": "-", "clip": Path(c).name, "dnsmos": dnsmos(xm, sr)}
        if in_clean is not None and sr == in_clean[1] and abs(len(xm) - len(in_clean[0])) < sr and "long" not in c:
            r["si_snr"] = round(si_snr(in_clean[0], xm), 2); r["lsd"] = round(lsd(in_clean[0], xm, sr), 2)
        rows.append(r)
    for eng in a.engines:
        for dev in a.devices:
            cmd = [sys.executable, __file__, "--_worker", eng, dev, "--clips", *clips] + (["--out", a.out] if a.out else [])
            p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            got = [json.loads(l) for l in p.stdout.splitlines() if l.startswith("{")]
            if not got:
                got = [{"engine": eng, "device": dev, "error": (p.stderr or "no output").strip().splitlines()[-1][:200]}]
            rows.extend(got)
    if a.json:
        with open(a.json, "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    hdr = f"| {'clip':22} | {'engine':14} | {'dev':4} | {'RTF':>6} | {'SI-SNR':>6} | {'LSD':>5} | {'SIG':>4} | {'BAK':>4} | {'OVRL':>4} | {'RSS GB':>6} |"
    print(hdr); print("|" + "|".join("-" * (len(c)) for c in hdr.split("|")[1:-1]) + "|")
    for r in sorted(rows, key=lambda r: (r.get("clip", ""), r["engine"] != "(input)")):
        if "error" in r:
            print(f"| {'-':22} | {r['engine']:14} | {r['device']:4} | ERROR: {r['error']}"); continue
        d = r.get("dnsmos") or {}
        f = lambda k, v=r: ("" if v.get(k) is None else v.get(k))
        print(f"| {r['clip'][:22]:22} | {r['engine'][:14]:14} | {r['device'][:4]:4} | {f('rtf'):>6} | {f('si_snr'):>6} | {f('lsd'):>5} | "
              f"{d.get('sig', ''):>4} | {d.get('bak', ''):>4} | {d.get('ovrl', ''):>4} | {f('peak_rss_gb'):>6} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
