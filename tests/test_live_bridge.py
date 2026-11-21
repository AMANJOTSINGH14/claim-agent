"""Live bridge over the real /ws/live route with a FAKE Gemini Live session. Label: mocked."""
import asyncio
import base64
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
import concurrent.futures
import contextlib

# A phone that drops the connection: the test client sends the disconnect and cancels the server's handler at once.
# If the handler is still finishing (saving the call), that cancellation surfaces here; the saving itself happens
# before any await (live.LiveBridge.run) and the tests check it. Use around a socket the test drops on purpose.
phone_drops = lambda: contextlib.suppress(concurrent.futures.CancelledError)
from google.genai import types
from starlette.websockets import WebSocketDisconnect

from app import live, main, store

JPEG = cv2.imencode(".jpg", np.full((48, 64, 3), 128, np.uint8))[1].tobytes()


def audio_msg(text, pcm=b"\x01\x00" * 240):
    return types.LiveServerMessage(server_content=types.LiveServerContent(
        output_transcription=types.Transcription(text=text),
        model_turn=types.Content(parts=[types.Part(inline_data=types.Blob(data=pcm, mime_type="audio/pcm;rate=24000"))])))


DONE = types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True))


class FakeSession:
    """Scripted stand-in for google.genai's AsyncSession."""
    def __init__(self):
        self.q: asyncio.Queue = asyncio.Queue()
        self.audio, self.video, self.texts, self.tool_responses = [], [], [], []

    async def __aenter__(self): return self
    async def __aexit__(self, *a): return False

    async def send_realtime_input(self, audio=None, video=None):
        (self.audio if audio else self.video).append(audio or video)

    async def send_client_content(self, turns, turn_complete=False):
        text = turns.parts[0].text
        self.texts.append(text)
        if text.startswith("APP STATE: The policyholder has just opened"):
            for m in (audio_msg("Hello! Which country do you live in?"), DONE):
                await self.q.put(m)
        elif "United Kingdom" in text:
            await self.q.put(types.LiveServerMessage(tool_call=types.LiveServerToolCall(
                function_calls=[types.FunctionCall(id="c1", name="set_locale", args={"country_code": "GB"})])))
        elif text == "interrupt me":
            await self.q.put(audio_msg("A long explanation"))
            await self.q.put(types.LiveServerMessage(server_content=types.LiveServerContent(interrupted=True)))
            await self.q.put(DONE)

    async def send_tool_response(self, function_responses):
        self.tool_responses += function_responses
        for m in (audio_msg("Great, I'll use pounds sterling."), DONE):
            await self.q.put(m)

    async def receive(self):
        while True:
            m = await self.q.get()
            yield m
            if m.server_content and m.server_content.turn_complete:
                return


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    fake = FakeSession()
    monkeypatch.setattr(live, "connect", lambda handle: fake)
    c = TestClient(main.app)
    r = c.post("/api/sweeps", json={"mode": "live"}).json()
    return c, r["sweep"]["id"], r["token"], fake


def recv_until(ws, kind, limit=50):
    seen = []
    for _ in range(limit):
        m = ws.receive_json()
        seen.append(m)
        if m["type"] == kind:
            return m, seen
    raise AssertionError(f"no {kind} in {[s['type'] for s in seen]}")


def test_call_greets_sets_locale_by_voice_and_validates_media(env):
    c, sid, tok, fake = env
    with c.websocket_connect(f"/ws/live?sweep={sid}&token={tok}", headers={"origin": "http://testserver"}) as ws:
        assert ws.receive_json()["type"] == "ready"
        audio, seen = recv_until(ws, "audio")                       # greeting is spoken
        assert any(m["type"] == "transcript" and "country" in m["text"] for m in seen)
        assert len(base64.b64decode(audio["data"])) == 480

        ws.send_json({"type": "audio", "data": base64.b64encode(b"\x00\x00" * 1600).decode()})
        ws.send_json({"type": "text", "text": "I live in the United Kingdom"})
        tool, _ = recv_until(ws, "tool")
        assert tool["name"] == "set_locale" and tool["result"]["currency"] == "GBP"
        recv_until(ws, "turn_complete")
        assert store.load(sid)["country"] == "GB"                    # the app, not the model, holds the locale

        ws.send_json({"type": "text", "text": "interrupt me"})
        recv_until(ws, "interrupted")

        ws.send_json({"type": "audio", "data": base64.b64encode(b"\x00" * 3).decode()})     # odd length: not PCM16
        assert "PCM16" in recv_until(ws, "error")[0]["message"]
        ws.send_json({"type": "frame", "data": base64.b64encode(b"PNG...").decode()})
        assert "JPEG" in recv_until(ws, "error")[0]["message"]

        for _ in range(3):                                            # burst of frames: latest-only, ≤1 fps upstream
            ws.send_json({"type": "frame", "data": base64.b64encode(JPEG).decode()})
        time.sleep(1.3)
        ws.send_json({"type": "end"})
    s = store.load(sid)
    assert len(fake.audio) == 1 and 1 <= len(fake.video) <= 2
    assert s["live"]["stats"]["frames_in"] == 3 and s["live"]["stats"]["rejected"] == 2
    assert s["live"]["stats"]["interruptions"] == 1 and s["live"]["stats"]["tool_calls"] == 1
    said = [(t["speaker"], t["text"]) for t in s["transcript"]]
    assert ("Claimant", "I live in the United Kingdom") in said
    assert any(sp == "Agent" and "pounds" in tx for sp, tx in said)
    assert fake.texts[0].startswith("APP STATE:")                   # app notes are labelled, never claimant speech


def test_wrong_token_or_foreign_origin_is_refused(env):
    c, sid, tok, _ = env
    for url, origin in ((f"/ws/live?sweep={sid}&token=nope", "http://testserver"),
                        (f"/ws/live?sweep={sid}&token={tok}", "https://evil.example")):
        with pytest.raises(WebSocketDisconnect):
            with c.websocket_connect(url, headers={"origin": origin}) as ws:
                ws.receive_json()


def test_access_code_required_when_configured(env, monkeypatch):
    c, *_ = env
    monkeypatch.setattr(main, "ACCESS_CODE", "4831")
    assert c.post("/api/sweeps", json={"mode": "live"}).status_code == 403
    assert c.post("/api/sweeps", json={"mode": "live", "access_code": "4831"}).status_code == 200


class EagerSession(FakeSession):
    """A model that calls set_locale right after greeting, before the claimant has said anything."""
    async def send_client_content(self, turns, turn_complete=False):
        self.texts.append(turns.parts[0].text)
        if turns.parts[0].text.startswith("APP STATE: The policyholder has just opened"):
            await self.q.put(types.LiveServerMessage(tool_call=types.LiveServerToolCall(
                function_calls=[types.FunctionCall(id="c0", name="set_locale", args={"country_code": "US"})])))


def test_model_cannot_set_a_country_the_claimant_never_said(tmp_path, monkeypatch):
    # Regression (2026-11-19): with a dead microphone the real model called set_locale("US") unprompted.
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    fake = EagerSession()
    monkeypatch.setattr(live, "connect", lambda handle: fake)
    c = TestClient(main.app)
    r = c.post("/api/sweeps", json={"mode": "live"}).json()
    sid, tok = r["sweep"]["id"], r["token"]
    with c.websocket_connect(f"/ws/live?sweep={sid}&token={tok}", headers={"origin": "http://testserver"}) as ws:
        tool, _ = recv_until(ws, "tool")
        assert tool["result"]["ok"] is False and "not said" in tool["result"]["error"]
        ws.send_json({"type": "end"})
    s = store.load(sid)
    assert s["country"] is None and s["live"]["stats"]["locale_rejected_unspoken"] == 1
    assert "not said" in fake.tool_responses[0].response["error"]


@pytest.mark.parametrize("code,text,ok", [
    ("GB", "I live in the United Kingdom.", True), ("GB", "We're in England", True), ("GB", "I'm in the U.K.", True),
    ("US", "the US", True), ("US", "United States of America", True), ("US", "Let us start", False),
    ("GB", "", False), ("IN", "India", True), ("DE", "I live in the United Kingdom", False)])
def test_claimant_named(code, text, ok):
    assert live.claimant_named(code, text) is ok


def test_worklet_is_served_as_javascript():
    # Regression (2026-11-19): served as text/plain on Windows, so AudioWorklet refused to load it.
    r = TestClient(main.app).get("/static/pcm-worklet.js")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/javascript")
