import time
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

from server.app import audio_io
from server.app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _wait(client, jid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("done", "error"):
            return j
        time.sleep(0.2)
    raise AssertionError("job timed out")


def test_health_engines(client):
    h = client.get("/api/health").json()
    assert h["ok"] is True and "device" in h
    e = client.get("/api/engines").json()
    names = {x["name"]: x for x in e["enhancers"]}
    assert names["classic"]["available"] is True
    assert "separator" in e


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "html" in r.headers["content-type"]


def test_bad_uploads(client, tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hello, not audio")
    r = client.post("/api/jobs", files={"file": ("x.txt", p.open("rb"))}, data={"engine": "classic"})
    assert r.status_code == 400
    r = client.post("/api/jobs", files={"file": ("x.wav", b"")}, data={"engine": "nope"})
    assert r.status_code == 400
    assert client.get("/api/jobs/doesnotexist").status_code == 404


def test_audio_job_end_to_end(client, noisy_wav, tmp_path):
    r = client.post("/api/jobs", files={"file": ("my talk.wav", noisy_wav.open("rb"), "audio/wav")},
                    data={"engine": "classic", "separate_music": "false"})
    assert r.status_code == 201, r.text
    jid = r.json()["id"]
    j = _wait(client, jid)
    assert j["status"] == "done", j
    assert j["engine"] == "classic" and j["has_video"] is False
    assert set(j["stems"]) >= {"original", "enhanced", "background"}
    assert j["defaults"] == {"strength": 0.8, "music": 0.1, "background": 0.1}
    for name, url in j["stems"].items():
        s = client.get(url)
        assert s.status_code == 200 and s.headers["content-type"] == "audio/mpeg", name
    full = client.get(j["stems"]["enhanced"] + "?quality=full")
    assert full.status_code == 200 and full.content[:4] == b"RIFF"

    for fmt in ("wav", "mp3", "flac", "m4a"):
        r = client.post(f"/api/jobs/{jid}/render", json={"strength": 0.9, "music": 0.1, "background": 0.05,
                                                          "format": fmt, "normalize": True})
        assert r.status_code == 200, (fmt, r.text)
        assert f"my talk-enhanced.{fmt}" in unquote(r.headers["content-disposition"])
        out = tmp_path / f"o.{fmt}"
        out.write_bytes(r.content)
        info = audio_io.probe(out)
        assert abs(info["duration"] - 4.0) < 0.2, fmt
    r = client.post(f"/api/jobs/{jid}/render", json={"format": "mp4"})
    assert r.status_code == 400
    assert any(x["id"] == jid for x in client.get("/api/jobs").json()["jobs"])
    assert client.delete(f"/api/jobs/{jid}").status_code == 200
    assert client.get(f"/api/jobs/{jid}").status_code == 404


def test_video_job_mp4_roundtrip(client, test_video, tmp_path):
    r = client.post("/api/jobs", files={"file": ("clip.mp4", test_video.open("rb"), "video/mp4")},
                    data={"engine": "classic", "separate_music": "false"})
    assert r.status_code == 201, r.text
    j = _wait(client, r.json()["id"])
    assert j["status"] == "done" and j["has_video"] is True
    r = client.post(f"/api/jobs/{j['id']}/render", json={"format": "mp4"})
    assert r.status_code == 200 and r.headers["content-type"] == "video/mp4"
    out = tmp_path / "o.mp4"
    out.write_bytes(r.content)
    info = audio_io.probe(out)
    assert info["has_video"] and info["has_audio"]
