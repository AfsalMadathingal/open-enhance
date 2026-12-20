"""Job store + in-process worker queue. Each job lives in data/jobs/<id>/ with a job.json."""
from __future__ import annotations

import json
import logging
import queue
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Optional

from .config import settings

log = logging.getLogger(__name__)

ACTIVE = ("queued", "processing")


class JobManager:
    def __init__(self, jobs_dir: Optional[Path] = None, workers: Optional[int] = None):
        self.jobs_dir = Path(jobs_dir or settings.jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.n_workers = workers or settings.workers
        self._jobs: dict[str, dict] = {}
        self._lock = threading.RLock()
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._stop = threading.Event()
        self._started = False

    # ------------------------------------------------------------ persistence
    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def _save(self, job: dict) -> None:
        d = self.job_dir(job["id"])
        d.mkdir(parents=True, exist_ok=True)
        tmp = d / "job.json.tmp"
        tmp.write_text(json.dumps(job, indent=1))
        tmp.replace(d / "job.json")

    def _load_existing(self) -> None:
        for p in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                job = json.loads(p.read_text())
            except Exception:  # noqa: BLE001
                log.warning("unreadable %s", p)
                continue
            if job.get("status") in ACTIVE:
                inp = self.job_dir(job["id"]) / job.get("input", "")
                if settings.requeue_on_start and job.get("input") and inp.exists():
                    job.update(status="queued", progress=0.0, stage="Re-queued after restart")
                    self._jobs[job["id"]] = job
                    self._save(job)
                    self._q.put(job["id"])
                    continue
                job.update(status="error", error="server restarted before the job finished", stage="Error")
                self._save(job)
            self._jobs[job["id"]] = job

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._load_existing()
        try:
            self.cleanup()
        except Exception as exc:  # noqa: BLE001
            log.warning("startup cleanup failed: %s", exc)
        for i in range(self.n_workers):
            t = threading.Thread(target=self._worker, name=f"oe-worker-{i}", daemon=True)
            t.start()
            self._threads.append(t)
        t = threading.Thread(target=self._janitor, name="oe-janitor", daemon=True)
        t.start()
        self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        for _ in range(self.n_workers):
            self._q.put(None)

    # ------------------------------------------------------------ CRUD
    def create(self, filename: str, input_name: str, params: dict, info: dict, job_id: Optional[str] = None) -> dict:
        job_id = job_id or uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "filename": filename,
            "input": input_name,
            "status": "queued",
            "progress": 0.0,
            "stage": "Queued",
            "error": None,
            "created_at": time.time(),
            "updated_at": time.time(),
            "params": params,
            "engine": params.get("engine", "auto"),
            "duration": info.get("duration", 0.0),
            "sample_rate": 48000,
            "channels": min(2, max(1, info.get("channels", 1))),
            "has_video": bool(info.get("has_video")),
            "meta": {},
        }
        with self._lock:
            self._jobs[job_id] = job
            self._save(job)
        self._q.put(job_id)
        return dict(job)

    def new_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def get(self, job_id: str) -> Optional[dict]:
        with self._lock:
            j = self._jobs.get(job_id)
            return dict(j) if j else None

    def list(self, limit: int = 50) -> list[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: -j.get("created_at", 0))
            return [dict(j) for j in jobs[:limit]]

    def update(self, job_id: str, persist: bool = True, **kw) -> None:
        with self._lock:
            j = self._jobs.get(job_id)
            if not j:
                return
            j.update(kw)
            j["updated_at"] = time.time()
            if persist:
                self._save(j)

    def delete(self, job_id: str) -> bool:
        with self._lock:
            j = self._jobs.pop(job_id, None)
        if j is None and not self.job_dir(job_id).exists():
            return False
        if j:
            j["status"] = "deleted"
        shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
        return True

    def queue_position(self, job_id: str) -> int:
        with self._lock:
            queued = sorted((j for j in self._jobs.values() if j["status"] == "queued"),
                            key=lambda j: j["created_at"])
            ids = [j["id"] for j in queued]
            return ids.index(job_id) + 1 if job_id in ids else 0

    # ------------------------------------------------------------ workers
    def _worker(self) -> None:
        from . import pipeline

        while not self._stop.is_set():
            job_id = self._q.get()
            if job_id is None:
                return
            job = self.get(job_id)
            if not job or job["status"] != "queued":
                continue
            d = self.job_dir(job_id)
            self.update(job_id, status="processing", stage="Starting", progress=0.0, started_at=time.time())
            last_save = [0.0]

            def prog(p: float, stage: str, _id=job_id) -> None:
                now = time.time()
                persist = now - last_save[0] > 2.0
                if persist:
                    last_save[0] = now
                self.update(_id, persist=persist, progress=round(float(p), 4), stage=stage)

            t0 = time.time()
            try:
                p = job["params"]
                meta = pipeline.run(d / job["input"], d, engine=p.get("engine", "auto"),
                                    separate_music=p.get("separate_music", True),
                                    dereverb=p.get("dereverb", False), progress=prog)
                if self.get(job_id) is None:  # deleted while processing
                    shutil.rmtree(d, ignore_errors=True)
                    continue
                self.update(job_id, status="done", progress=1.0, stage="Done", meta=meta,
                            engine=meta.get("engine", job["engine"]), duration=meta.get("duration", job["duration"]),
                            channels=meta.get("channels", job["channels"]), finished_at=time.time(),
                            elapsed=round(time.time() - t0, 2))
                log.info("job %s done in %.1fs", job_id, time.time() - t0)
            except Exception as exc:  # noqa: BLE001
                log.error("job %s failed: %s\n%s", job_id, exc, traceback.format_exc())
                if self.get(job_id) is not None:
                    self.update(job_id, status="error", error=str(exc) or type(exc).__name__, stage="Error")
            finally:
                try:
                    import gc

                    gc.collect()
                except Exception:  # noqa: BLE001
                    pass

    def cleanup(self, now: Optional[float] = None) -> int:
        """Delete finished jobs older than the retention window. Returns number removed."""
        now = now or time.time()
        cutoff = now - settings.retention_hours * 3600
        removed = 0
        for j in self.list(limit=10**9):
            if j["status"] not in ACTIVE and j.get("created_at", now) < cutoff:
                self.delete(j["id"])
                removed += 1
        # orphan dirs without job.json
        for d in self.jobs_dir.iterdir() if self.jobs_dir.exists() else []:
            if d.is_dir() and not (d / "job.json").exists() and d.stat().st_mtime < cutoff:
                shutil.rmtree(d, ignore_errors=True)
        return removed

    def _janitor(self) -> None:
        while not self._stop.wait(600):
            try:
                n = self.cleanup()
                if n:
                    log.info("retention cleanup removed %d jobs", n)
            except Exception as exc:  # noqa: BLE001
                log.warning("cleanup failed: %s", exc)


_manager: Optional[JobManager] = None


def get_manager() -> JobManager:
    global _manager
    if _manager is None:
        _manager = JobManager()
    return _manager


def reset_manager(jobs_dir: Optional[Path] = None, workers: Optional[int] = None) -> JobManager:
    global _manager
    if _manager is not None:
        _manager.stop()
    _manager = JobManager(jobs_dir, workers)
    return _manager
