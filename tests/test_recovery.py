"""Capture recovery: reconnect with session resumption, socket replacement, repeated Finish. Label: mocked."""
import time

from fastapi.testclient import TestClient
from google.genai import types

from app import live, main, store
from tests.test_live_bridge import DONE, FakeSession, audio_msg, phone_drops, recv_until


class ResumableSession(FakeSession):
    async def send_client_content(self, turns, turn_complete=False):
        text = turns.parts[0].text
        self.texts.append(text)
        if text.startswith("APP STATE: The policyholder has just opened"):
            await self.q.put(types.LiveServerMessage(session_resumption_update=types.LiveServerSessionResumptionUpdate(
                new_handle="handle-1", resumable=True)))
            for m in (audio_msg("Hello! Which country do you live in?"), DONE):
                await self.q.put(m)
        elif "connection dropped" in text:
            for m in (audio_msg("I'm back, let's continue."), DONE):
                await self.q.put(m)


def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    sessions, handles = [], []

    def connect(handle):
        handles.append(handle)
        sessions.append(ResumableSession())
        return sessions[-1]
    monkeypatch.setattr(live, "connect", connect)
    c = TestClient(main.app)
    r = c.post("/api/sweeps", json={"mode": "live"}).json()
    return c, r["sweep"]["id"], r["token"], sessions, handles


def test_reconnect_resumes_the_agent_without_greeting_again(tmp_path, monkeypatch):
    c, sid, tok, sessions, handles = setup(tmp_path, monkeypatch)
    url, hdr = f"/ws/live?sweep={sid}&token={tok}", {"origin": "http://testserver"}
    with phone_drops(), c.websocket_connect(url, headers=hdr) as ws:
        recv_until(ws, "turn_complete")                       # greeting heard, then the phone drops
    end = time.monotonic() + 5
    while sid in live.ACTIVE and time.monotonic() < end:     # the dropped call cleans up
        time.sleep(0.05)
    assert store.load(sid)["live_handle"] == "handle-1"
    with c.websocket_connect(url, headers=hdr) as ws:
        ready = ws.receive_json()
        assert ready["type"] == "ready" and ready["resumed"] is True
        _, seen = recv_until(ws, "turn_complete")
        assert any(m["type"] == "transcript" and "back" in m["text"] for m in seen)
        ws.send_json({"type": "end"})
    end = time.monotonic() + 5
    while sid in live.ACTIVE and time.monotonic() < end:     # call stats are written during the call's own cleanup
        time.sleep(0.05)
    assert handles == [None, "handle-1"]                      # second Gemini session resumed with the saved handle
    assert not any("Greet them now" in t for t in sessions[1].texts)
    assert len(store.load(sid)["live"]["calls"]) == 2


def test_new_socket_replaces_a_half_dead_one(tmp_path, monkeypatch):
    c, sid, tok, sessions, _ = setup(tmp_path, monkeypatch)
    url, hdr = f"/ws/live?sweep={sid}&token={tok}", {"origin": "http://testserver"}
    with phone_drops(), c.websocket_connect(url, headers=hdr) as ws1:
        recv_until(ws1, "turn_complete")
        with c.websocket_connect(url, headers=hdr) as ws2:       # phone reconnects before the old socket noticed
            assert ws2.receive_json()["type"] == "ready"
            ws2.send_json({"type": "end"})
    assert len(sessions) == 2


def test_repeated_finish_and_finish_after_finish_are_harmless(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    c = TestClient(main.app)
    sid = c.post("/api/sweeps", json={"mode": "fixture"}).json()["sweep"]["id"]
    c.post(f"/api/sweeps/{sid}/locale", json={"country": "US"})
    c.post(f"/api/sweeps/{sid}/frames/fixture")
    for _ in range(3):
        assert c.post(f"/api/sweeps/{sid}/finish").status_code == 200
    end = time.monotonic() + 20
    while not (c.get(f"/api/sweeps/{sid}").json().get("packet") or {}).get("ready") and time.monotonic() < end:
        time.sleep(0.1)
    s = store.load(sid)
    assert sum(e["kind"] == "finish_requested" for e in s["events"]) == 1
    assert sum(e["kind"] == "packet" for e in s["events"]) == 1
    assert c.post(f"/api/sweeps/{sid}/frames/fixture").status_code == 409   # no capture after Finish
    assert len(s["books"]) == 57


def test_a_crash_while_processing_a_photo_marks_it_failed_not_reading_forever(tmp_path, monkeypatch):
    """Practice run 7: an exception in a worker thread vanished and two photos stayed "reading" until the packet."""
    import cv2
    import numpy as np
    from fastapi.testclient import TestClient
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    monkeypatch.setattr(main, "_process_frame", lambda sid, fid: (_ for _ in ()).throw(RuntimeError("boom")))
    c = TestClient(main.app)
    r = c.post("/api/sweeps", json={"mode": "live"}).json()
    sid, h = r["sweep"]["id"], {"X-Sweep-Token": r["token"]}
    c.post(f"/api/sweeps/{sid}/locale", json={"country": "GB"}, headers=h)
    img = cv2.imencode(".jpg", np.full((480, 640, 3), 128, np.uint8))[1].tobytes()
    fid = c.post(f"/api/sweeps/{sid}/frames", files={"file": ("s.jpg", img, "image/jpeg")}, headers=h).json()["id"]
    end = time.monotonic() + 15
    while time.monotonic() < end:
        f = next(x for x in store.load(sid)["frames"] if x["id"] == fid)
        if f["status"] not in ("queued", "reading"):
            break
        time.sleep(0.05)
    assert f["status"] == "failed" and "RuntimeError: boom" in f["error"]
    assert any(e["kind"] == "frame_crashed" for e in store.load(sid)["events"])
