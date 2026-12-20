#!/usr/bin/env python3
"""Tiny stand-in for the Open Enhance API, for frontend development only.

Stdlib + ffmpeg. It fakes the ML pipeline with ffmpeg filters so the web app
gets real, playable stems. Usage:

    python3 web/dev/mock_server.py --port 8765

Then open http://localhost:8765. Upload a file whose name contains "fail" to
see the error state.
"""
from __future__ import annotations

import argparse
import email.parser
import email.policy
import json
import mimetypes
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parent.parent
DATA = Path(tempfile.gettempdir()) / "open-enhance-mock"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()

ENGINES = {
    "enhancers": [
        {"name": "deepfilter", "label": "DeepFilterNet 3", "description": "Fast 48 kHz noise removal. Good default for most recordings.", "available": True, "default": True},
        {"name": "resemble", "label": "Resemble Enhance", "description": "Denoise plus bandwidth restoration. Slower, rebuilds muffled or low-bitrate speech.", "available": True},
        {"name": "clearervoice", "label": "MossFormer2 (ClearerVoice)", "description": "Strong separation of speech from heavy noise.", "available": False, "reason": "Model weights not downloaded"},
        {"name": "classic", "label": "Classic DSP", "description": "Spectral gating without machine learning. Light on CPU.", "available": True},
    ],
    "separator": {"name": "demucs", "available": True},
}


def ff(*args: str) -> None:
    subprocess.run([FFMPEG, "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def probe(path: Path) -> dict:
    out = subprocess.run([FFPROBE, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def public(job: dict) -> dict:
    return {k: v for k, v in job.items() if not k.startswith("_")}


def set_job(jid: str, **kw) -> None:
    with LOCK:
        JOBS[jid].update(kw)


def process(jid: str) -> None:
    job = JOBS[jid]
    d = DATA / jid
    src = Path(job["_src"])
    try:
        if "fail" in job["filename"].lower():
            set_job(jid, status="processing", stage="Decoding", progress=0.1)
            time.sleep(1.2)
            raise RuntimeError("Could not decode audio: the file looks damaged or uses an unsupported codec.")
        set_job(jid, status="processing", stage="Decoding", progress=0.05)
        info = probe(src)
        has_video = any(s.get("codec_type") == "video" and s.get("disposition", {}).get("attached_pic") != 1 for s in info["streams"])
        ff("-i", str(src), "-vn", "-ar", "48000", str(d / "original.wav"))
        oi = probe(d / "original.wav")
        a = next(s for s in oi["streams"] if s["codec_type"] == "audio")
        set_job(jid, duration=float(oi["format"]["duration"]), channels=int(a["channels"]), sample_rate=48000, has_video=has_video)
        steps = []
        if job["_separate"]:
            steps.append(("Separating music", "music.wav", "lowpass=f=260,volume=0.7"))
        steps.append(("Enhancing speech", "enhanced.wav", "highpass=f=90,afftdn=nf=-30:nr=24,loudnorm=I=-16:TP=-1.5"))
        steps.append(("Extracting background", "background.wav", "highpass=f=2500,volume=0.5"))
        for i, (stage, name, af) in enumerate(steps):
            set_job(jid, stage=stage, progress=0.1 + 0.6 * i / len(steps))
            ff("-i", str(d / "original.wav"), "-af", af, "-ar", "48000", str(d / name))
            time.sleep(0.8)
        set_job(jid, stage="Polishing", progress=0.75)
        (d / "preview").mkdir(exist_ok=True)
        stems = {}
        names = ["original", "enhanced", "background"] + (["music"] if job["_separate"] else [])
        for n in names:
            ff("-i", str(d / f"{n}.wav"), "-c:a", "libmp3lame", "-b:a", "160k", str(d / "preview" / f"{n}.mp3"))
            stems[n] = f"/api/jobs/{jid}/stems/{n}"
        time.sleep(0.6)
        set_job(jid, status="done", stage="Done", progress=1.0, stems=stems)
    except Exception as e:  # noqa: BLE001
        set_job(jid, status="error", stage="Failed", error=str(e))


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, fmt, *args):  # quieter
        if "/api/jobs/" in (args[0] if args else "") and '" 200' in fmt % args:
            return
        super().log_message(fmt, *args)

    def end_headers(self):
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    # helpers
    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, ctype: str, download_name: str | None = None):
        size = path.stat().st_size
        start, end = 0, size - 1
        rng = self.headers.get("Range")
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m:
            if m.group(1):
                start = int(m.group(1))
                if m.group(2):
                    end = min(int(m.group(2)), size - 1)
            elif m.group(2):
                start = size - int(m.group(2))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = f.read(min(1 << 16, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    def job_or_404(self, jid):
        job = JOBS.get(jid)
        if not job:
            self.send_json({"detail": "Job not found"}, 404)
        return job

    # routes
    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/health":
            return self.send_json({"ok": True, "device": "mps", "version": "mock"})
        if p == "/api/engines":
            return self.send_json(ENGINES)
        if p == "/api/jobs":
            with LOCK:
                jobs = sorted((public(j) for j in JOBS.values()), key=lambda j: -j["created_at"])
            return self.send_json({"jobs": jobs})
        m = re.fullmatch(r"/api/jobs/([\w-]+)", p)
        if m:
            job = self.job_or_404(m.group(1))
            return job and self.send_json(public(job))
        m = re.fullmatch(r"/api/jobs/([\w-]+)/stems/(\w+)", p)
        if m:
            job = self.job_or_404(m.group(1))
            if not job:
                return
            full = "quality=full" in self.path
            f = DATA / m.group(1) / (f"{m.group(2)}.wav" if full else f"preview/{m.group(2)}.mp3")
            if not f.exists():
                return self.send_json({"detail": "Stem not found"}, 404)
            return self.send_file(f, "audio/wav" if full else "audio/mpeg")
        return super().do_GET()

    def do_DELETE(self):
        m = re.fullmatch(r"/api/jobs/([\w-]+)", self.path)
        if not m or m.group(1) not in JOBS:
            return self.send_json({"detail": "Job not found"}, 404)
        with LOCK:
            JOBS.pop(m.group(1))
        shutil.rmtree(DATA / m.group(1), ignore_errors=True)
        self.send_json({"ok": True})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        if self.path == "/api/jobs":
            body = self.rfile.read(length)
            msg = email.parser.BytesParser(policy=email.policy.HTTP).parsebytes(
                b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
            fields, upload = {}, None
            for part in msg.iter_parts():
                name = part.get_param("name", header="content-disposition")
                if part.get_filename():
                    upload = (part.get_filename(), part.get_payload(decode=True))
                else:
                    fields[name] = part.get_content().strip()
            if not upload:
                return self.send_json({"detail": "No file uploaded"}, 400)
            jid = uuid.uuid4().hex[:12]
            d = DATA / jid
            d.mkdir(parents=True, exist_ok=True)
            src = d / ("input" + (Path(upload[0]).suffix or ".bin"))
            src.write_bytes(upload[1])
            truthy = lambda v, dflt: dflt if v is None else v.lower() in ("1", "true", "yes", "on")
            sep = truthy(fields.get("separate_music"), True)
            JOBS[jid] = {
                "id": jid, "filename": upload[0], "status": "queued", "progress": 0.0, "stage": "Queued",
                "duration": None, "sample_rate": None, "channels": None, "has_video": False,
                "engine": fields.get("engine") or "auto", "created_at": time.time(),
                "defaults": {"strength": 0.8, "music": 0.1, "background": 0.1},
                "_src": str(src), "_separate": sep, "_dereverb": truthy(fields.get("dereverb"), False),
            }
            threading.Thread(target=process, args=(jid,), daemon=True).start()
            return self.send_json({"id": jid}, 201)
        m = re.fullmatch(r"/api/jobs/([\w-]+)/render", self.path)
        if m:
            job = self.job_or_404(m.group(1))
            if not job:
                return
            opts = json.loads(self.rfile.read(length) or b"{}")
            fmt = opts.get("format", "wav")
            d = DATA / job["id"]
            s = float(opts.get("strength", 0.8))
            gains = [("original", 1 - s), ("enhanced", s), ("background", float(opts.get("background", 0.1)))]
            if (d / "music.wav").exists():
                gains.append(("music", float(opts.get("music", 0.1))))
            args, chains = [], []
            for i, (n, g) in enumerate(gains):
                args += ["-i", str(d / f"{n}.wav")]
                chains.append(f"[{i}]volume={g:.4f}[s{i}]")
            mix = "".join(f"[s{i}]" for i in range(len(gains))) + f"amix=inputs={len(gains)}:normalize=0"
            if opts.get("normalize", True):
                mix += f",loudnorm=I={float(opts.get('target_lufs', -16))}:TP=-1"
            mix += ",aresample=48000[out]"
            stem = Path(job["filename"]).stem
            codec = {"wav": ["-c:a", "pcm_s16le"], "mp3": ["-c:a", "libmp3lame", "-b:a", "192k"],
                     "flac": ["-c:a", "flac"], "m4a": ["-c:a", "aac", "-b:a", "192k"], "mp4": ["-c:a", "aac", "-b:a", "192k"]}
            if fmt not in codec or (fmt == "mp4" and not job["has_video"]):
                return self.send_json({"detail": f"Unsupported format: {fmt}"}, 400)
            out = d / f"render.{fmt}"
            cmd = args[:]
            if fmt == "mp4":
                cmd += ["-i", job["_src"]]
            cmd += ["-filter_complex", ";".join(chains) + ";" + mix, "-map", "[out]"]
            if fmt == "mp4":
                cmd += ["-map", f"{len(gains)}:v:0", "-c:v", "copy", "-shortest"]
            ff(*cmd, *codec[fmt], str(out))
            ctype = mimetypes.guess_type(out.name)[0] or "application/octet-stream"
            return self.send_file(out, ctype, f"{stem}-enhanced.{fmt}")
        self.send_json({"detail": "Not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    print(f"Mock Open Enhance API on http://localhost:{a.port}  (data in {DATA})")
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
