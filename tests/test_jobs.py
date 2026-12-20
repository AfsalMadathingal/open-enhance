import json
import shutil
import time

from server.app import jobs as jobs_mod
from server.app.config import settings


def _fake_job(d, jid, status, created=None, with_input=True):
    jd = d / jid
    jd.mkdir(parents=True)
    if with_input:
        (jd / "input.wav").write_bytes(b"x")
    (jd / "job.json").write_text(json.dumps({
        "id": jid, "filename": "a.wav", "input": "input.wav", "status": status, "progress": 0.3,
        "stage": "x", "created_at": created or time.time(), "params": {}, "engine": "classic"}))


def test_restart_requeues_or_errors(tmp_path, noisy_wav):
    _fake_job(tmp_path, "aaa", "processing")
    _fake_job(tmp_path, "bbb", "queued", with_input=False)
    _fake_job(tmp_path, "ccc", "done")
    shutil.copy(noisy_wav, tmp_path / "aaa" / "input.wav")
    m = jobs_mod.JobManager(tmp_path, workers=1)
    m._load_existing()
    assert m.get("aaa")["status"] == "queued"
    assert m.get("bbb")["status"] == "error"
    assert m.get("ccc")["status"] == "done"
    assert json.loads((tmp_path / "bbb" / "job.json").read_text())["status"] == "error"


def test_retention_cleanup(tmp_path):
    old = time.time() - (settings.retention_hours + 1) * 3600
    _fake_job(tmp_path, "old1", "done", created=old)
    _fake_job(tmp_path, "new1", "done")
    m = jobs_mod.JobManager(tmp_path, workers=1)
    m._load_existing()
    assert m.cleanup() == 1
    assert not (tmp_path / "old1").exists() and (tmp_path / "new1").exists()
