import io
import time
import wave

import pytest
from fastapi.testclient import TestClient

from backend.app import main as m


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(m, "engine", m.create_engine("sqlite:///" + str(tmp_path / "test.db")))
    monkeypatch.setattr(m.ml_engine, "ROOT", tmp_path)
    monkeypatch.setattr(m.ml_engine, "CACHE", {})
    with TestClient(m.app) as c:
        yield c


url = "/api/v1/analyses"


def wav():
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes(bytes(64000))
    return b.getvalue()


def test_upload(client, monkeypatch, tmp_path):
    monkeypatch.setattr(m.tempfile, "tempdir", str(tmp_path))
    assert client.post(url + "?name=x.exe", content=wav()).status_code == 415
    assert client.post(url + "?name=x.wav", content=b"bad").status_code == 422
    r = client.post(url + "?name=x.wav", content=wav())
    assert r.status_code == 202, r.text
    u = url + "/" + r.json()["id"]
    for _ in range(100):
        if client.get(u).json()["status"] == "failed":
            break
        time.sleep(0.02)
    assert client.get(u + "/result").json()["audio"]["status"] == "missing_checkpoint"
    assert client.get(u + "/report").status_code == 200
    assert client.get(u + "/report?format=pdf").content.startswith(b"%PDF")
    assert client.delete(u).status_code == 204
    assert client.get(url).json() == []
    monkeypatch.setattr(m, "LIMIT", 8)
    assert client.post(url + "?name=x.wav", content=wav()).status_code == 413
    assert not list(tmp_path.glob("tmp*"))


def test_socket(client):
    with client.websocket_connect("/api/v1/live/test") as ws:
        ws.send_json({"offset": 0})
        ws.send_bytes(wav())
        assert ws.receive_json()["audio"]["status"] == "missing_checkpoint"
        ws.send_json({"offset": -1})
        assert "error" in ws.receive_json()
    with client.websocket_connect("/api/v1/live/reconnect") as ws:
        ws.send_json({"offset": 0})
    with m.Session(m.engine) as db:
        assert not list(db.scalars(m.select(m.LiveSession)))


@pytest.mark.parametrize("rate,size", [(15, 64), (30, 128)])
def test_webm(tmp_path, rate, size):
    path = tmp_path / "clip.webm"
    with m.av.open(str(path), "w") as out:
        s = out.add_stream("libvpx", rate=rate)
        s.width = s.height = size
        s.pix_fmt = "yuv420p"
        import numpy as np

        for _ in range(20):
            frame = m.av.VideoFrame.from_ndarray(
                np.zeros((size, size, 3), dtype=np.uint8), format="rgb24"
            )
            out.mux(s.encode(frame))
        out.mux(s.encode())
    assert m.inspect(path)["kinds"] == ["video"]
    from ai_use_detection.audio.media import read_media_audio

    assert len(read_media_audio(path)[0]) == 0


def test_worker_error_mock(client, monkeypatch):
    def broken(*args):
        raise RuntimeError("mock failure")

    monkeypatch.setattr(m.ml_engine, "analyze", broken)
    u = url + "/" + client.post(url + "?name=a.wav", content=wav()).json()["id"]
    for _ in range(100):
        if client.get(u).json()["status"] == "failed":
            break
        time.sleep(0.02)
    assert client.get(u + "/result").json()["warnings"] == ["Worker error"]
