#!/usr/bin/env python
"""Pre-fetch all model weights into ./models (or $OE_MODELS_DIR) for offline / self-hosted / Docker use.

    uv run python scripts/download_models.py                 # all engines
    uv run python scripts/download_models.py --only deepfilternet demucs
    uv run python scripts/download_models.py --with-eval     # + DNSMOS onnx used by scripts/bench_engines.py

After this, set OE_OFFLINE=1 (and HF_HUB_OFFLINE=1) to guarantee nothing is fetched at runtime.
Sizes: DeepFilterNet3 ~8 MB, Demucs htdemucs ~80 MB, MossFormer2_SE_48K ~220 MB, Resemble Enhance ~713 MB.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from server.app.engines._util import models_dir  # noqa: E402

DF_URL = "https://github.com/Rikorose/DeepFilterNet/raw/main/models/DeepFilterNet3.zip"
DEMUCS_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th"
DNSMOS_URL = "https://github.com/microsoft/DNS-Challenge/raw/master/DNSMOS/DNSMOS/sig_bak_ovr.onnx"


def _fetch(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:  # noqa: S310 (fixed https URLs)
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dest)
    return dest


def get_deepfilternet(md: Path) -> None:
    d = md / "DeepFilterNet3"
    if (d / "config.ini").is_file():
        print("  already present"); return
    z = _fetch(DF_URL, md / "DeepFilterNet3.zip")
    with zipfile.ZipFile(z) as zf:
        zf.extractall(md)
    z.unlink()


def get_demucs(md: Path) -> None:
    d = md / "demucs"
    th = d / "955717e8-8726e21a.th"
    if not th.is_file():
        _fetch(DEMUCS_URL, th)
    import demucs  # bag definition ships with the package

    shutil.copy(Path(demucs.__file__).parent / "remote" / "htdemucs.yaml", d / "htdemucs.yaml")


def get_resemble(md: Path) -> None:
    from server.app.engines import resemble

    resemble.download()


def get_clearervoice(md: Path) -> None:
    from server.app.engines import clearervoice

    clearervoice.download()


def get_dnsmos(md: Path) -> None:
    p = md / "dnsmos" / "sig_bak_ovr.onnx"
    if not p.is_file():
        _fetch(DNSMOS_URL, p)


GETTERS = {
    "deepfilternet": get_deepfilternet,
    "demucs": get_demucs,
    "clearervoice": get_clearervoice,
    "resemble": get_resemble,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=sorted(GETTERS), help="subset of engines")
    ap.add_argument("--with-eval", action="store_true", help="also fetch the DNSMOS model for benchmarking")
    a = ap.parse_args()
    md = models_dir()
    md.mkdir(parents=True, exist_ok=True)
    names = a.only or list(GETTERS)
    failed = []
    for n in names:
        print(f"[{n}]")
        try:
            GETTERS[n](md)
        except Exception as exc:  # noqa: BLE001
            print(f"  FAILED: {exc}")
            failed.append(n)
    if a.with_eval:
        print("[dnsmos]")
        get_dnsmos(md)
    total = sum(f.stat().st_size for f in md.rglob("*") if f.is_file())
    print(f"models dir: {md}  ({total / 1e6:.0f} MB)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
