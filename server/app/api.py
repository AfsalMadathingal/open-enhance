"""HTTP API (see docs/ARCHITECTURE.md)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from . import audio_io, mixing
from .config import VERSION, resolve_device, settings
from .engines import get_enhancer, get_separator, list_enhancers
from .jobs import get_manager

router = APIRouter()

STEMS = ("original", "enhanced", "music", "background")
DEFAULTS = {"strength": 0.8, "music": 0.1, "background": 0.1}
MIME = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg", "m4a": "audio/mp4", "mp4": "video/mp4"}


def _bool(v: Optional[str], default: bool) -> bool:
    if v is None or v == "":
        return default
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


def _safe_name(name: str) -> str:
    base = Path(name or "audio").name
    base = re.sub(r"[^\w.\- ()\[\]]+", "_", base).strip(" .") or "audio"
    return base[:150]


def _job_public(job: dict) -> dict:
    jid = job["id"]
    out = {k: job.get(k) for k in (
        "id", "filename", "status", "progress", "stage", "error", "duration", "sample_rate",
        "channels", "has_video", "engine", "created_at", "updated_at")}
    out["params"] = job.get("params", {})
    out["defaults"] = dict(DEFAULTS)
    meta = job.get("meta") or {}
    if job["status"] == "queued":
        out["queue_position"] = get_manager().queue_position(jid)
    if job["status"] == "done":
        names = meta.get("stems") or [s for s in STEMS if (get_manager().job_dir(jid) / f"{s}.wav").exists()]
        out["stems"] = {n: f"/api/jobs/{jid}/stems/{n}" for n in names}
        out["stems_full"] = {n: f"/api/jobs/{jid}/stems/{n}?quality=full" for n in names}
        out["enhanced_gain_db"] = meta.get("enhanced_gain_db", 0.0)
        out["previews_matched"] = True
        out["notes"] = meta.get("notes", [])
        out["timings"] = meta.get("timings", {})
        out["elapsed"] = job.get("elapsed")
        out["separator"] = meta.get("separator")
        out["device"] = meta.get("device")
    return out


def _require(job_id: str) -> dict:
    job = get_manager().get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return job


@router.get("/health")
def health():
    return {"ok": True, "device": resolve_device(), "version": VERSION}


@router.get("/engines")
def engines():
    items = []
    default_name = None
    try:
        default_name = get_enhancer(settings.default_engine).name
    except Exception:  # noqa: BLE001
        pass
    for e in list_enhancers():
        try:
            ok, reason = e.available()
        except Exception as exc:  # noqa: BLE001
            ok, reason = False, str(exc)
        item = {"name": e.name, "label": getattr(e, "label", e.name), "description": getattr(e, "description", ""),
                "available": bool(ok), "priority": getattr(e, "priority", 0), "default": e.name == default_name}
        if not ok:
            item["reason"] = reason
        items.append(item)
    sep = get_separator()
    return {"enhancers": items,
            "separator": {"name": sep.name if sep else None, "available": sep is not None},
            "limits": {"max_upload_mb": settings.max_upload_mb, "max_minutes": settings.max_minutes}}


@router.post("/jobs", status_code=201)
async def create_job(file: UploadFile = File(...), engine: Optional[str] = Form(None),
                     separate_music: Optional[str] = Form(None), dereverb: Optional[str] = Form(None)):
    mgr = get_manager()
    engine = (engine or settings.default_engine or "auto").strip() or "auto"
    try:
        enh = get_enhancer(engine)
    except KeyError:
        raise HTTPException(400, f"unknown engine {engine!r}")
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
    ok, why = enh.available()
    if not ok:
        raise HTTPException(400, f"engine {enh.name} unavailable: {why}")

    filename = _safe_name(file.filename or "audio")
    ext = Path(filename).suffix.lower()[:10] or ".bin"
    job_id = mgr.new_id()
    d = mgr.job_dir(job_id)
    d.mkdir(parents=True, exist_ok=True)
    input_name = f"input{ext}"
    dest = d / input_name
    limit = int(settings.max_upload_mb * 1024 * 1024)
    size = 0
    try:
        with dest.open("wb") as fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"file larger than {settings.max_upload_mb:g} MB")
                fh.write(chunk)
        if size == 0:
            raise HTTPException(400, "empty file")
        try:
            info = audio_io.probe(dest)
        except audio_io.AudioError as exc:
            raise HTTPException(400, f"not a readable audio/video file: {exc}")
        if not info["has_audio"]:
            raise HTTPException(400, "file has no audio track")
        if info["duration"] > settings.max_minutes * 60:
            raise HTTPException(413, f"audio longer than {settings.max_minutes:g} minutes")
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    params = {"engine": enh.name if engine == "auto" else engine, "requested_engine": engine,
              "separate_music": _bool(separate_music, True), "dereverb": _bool(dereverb, False)}
    job = mgr.create(filename, input_name, params, info, job_id=job_id)
    return {"id": job["id"], **_job_public(job)}


@router.get("/jobs")
def list_jobs(limit: int = 50):
    return {"jobs": [_job_public(j) for j in get_manager().list(limit)]}


@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    return _job_public(_require(job_id))


@router.delete("/jobs/{job_id}")
def delete_job(job_id: str):
    if not get_manager().delete(job_id):
        raise HTTPException(404, "job not found")
    return {"ok": True}


@router.get("/jobs/{job_id}/stems/{name}")
def get_stem(job_id: str, name: str, quality: str = "preview"):
    job = _require(job_id)
    name = name.rsplit(".", 1)[0]
    if name not in STEMS:
        raise HTTPException(404, "unknown stem")
    if job["status"] != "done":
        raise HTTPException(409, "job not finished")
    d = get_manager().job_dir(job_id)
    if quality == "full":
        p, mime = d / f"{name}.wav", "audio/wav"
    else:
        p, mime = d / "preview" / f"{name}.mp3", "audio/mpeg"
    if not p.exists():
        raise HTTPException(404, "stem not available")
    return FileResponse(p, media_type=mime, headers={"Cache-Control": "private, max-age=86400"})


class RenderRequest(BaseModel):
    strength: float = Field(0.8, ge=0, le=1)
    music: float = Field(0.1, ge=0, le=1)
    background: float = Field(0.1, ge=0, le=1)
    format: Literal["wav", "mp3", "flac", "m4a", "mp4"] = "wav"
    normalize: bool = True
    target_lufs: float = Field(-16.0, ge=-40, le=-5)


@router.post("/jobs/{job_id}/render")
def render_job(job_id: str, req: Optional[RenderRequest] = None):
    req = req or RenderRequest()
    job = _require(job_id)
    if job["status"] != "done":
        raise HTTPException(409, "job not finished")
    if req.format == "mp4" and not job.get("has_video"):
        raise HTTPException(400, "mp4 export is only available for video uploads")
    d = get_manager().job_dir(job_id)
    key = hashlib.sha1(json.dumps(req.model_dump(), sort_keys=True).encode()).hexdigest()[:10]
    out = d / "renders" / f"{key}.{req.format}"
    if not out.exists():
        audio = mixing.render(d, req.strength, req.music, req.background, req.normalize, req.target_lufs)
        tmp = out.with_name(f"{key}.tmp.{req.format}")
        if req.format == "mp4":
            audio_io.remux_video(d / job["input"], audio, tmp)
        else:
            audio_io.encode(audio, tmp, req.format)
        tmp.replace(out)
    stem = Path(job.get("filename") or "audio").stem or "audio"
    return FileResponse(out, media_type=MIME[req.format], filename=f"{stem}-enhanced.{req.format}")
