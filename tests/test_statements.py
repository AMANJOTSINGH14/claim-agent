"""Claimant statements, duplicate views and spoken guidance. Labels: unit, fixture, mocked."""
import asyncio
import time

import pytest
from fastapi.testclient import TestClient
from google.genai import types

from app import live, main, packet, statements, store
from tests.test_live_bridge import FakeSession, recv_until


def book(i, frame, title, leg="legible"):
    return {"id": f"bk-{i:04d}", "frame_id": frame, "status": "identified" if title else "unidentified", "title": title,
            "observed": {"title_text": title, "visible_text": title or "", "legibility": leg},
            "replacement_cost": None, "used_value": None, "claimant_statements": []}


def st(i, kind, said, view=None, hint="", **kw):
    return {"id": f"st-{i:04d}", "kind": kind, "said": said, "view_frame_id": view, "target_hint": hint, "via": "voice", **kw}


def test_exclude_view_removes_those_books_from_totals_but_keeps_them_as_evidence():
    books = [book(1, "fr-1", "A"), book(2, "fr-1", "B"), book(3, "fr-2", "C")]
    res = statements.apply(books, [st(1, "exclude", "skip that shelf, those are not mine", view="fr-1")], {"fr-1", "fr-2"})
    assert res[0]["status"] == "attached" and set(res[0]["targets"]) == {"bk-0001", "bk-0002"}
    t = packet.compute_totals(books, [])
    assert t["book_count"] == 1 and t["books_excluded_by_claimant"] == 2
    assert books[0]["claimant_statements"][0]["said"] == "skip that shelf, those are not mine"   # verbatim


def test_single_book_claim_is_ambiguous_until_clarified():
    books = [book(1, "fr-1", "Atomic Habits"), book(2, "fr-1", "The Hobbit"), book(3, "fr-1", None, "illegible")]
    r = statements.resolve(st(1, "edition", "that is a first edition", view="fr-1"), books, {"fr-1"})
    assert r["status"] == "ambiguous" and r["candidates"] == ["Atomic Habits", "The Hobbit"]   # unreadable spine not offered
    r = statements.resolve(st(2, "edition", "the hobbit one", view="fr-1", hint="Hobbit"), books, {"fr-1"})
    assert r == {"status": "attached", "targets": ["bk-0002"], "candidates": []}
    statements.apply(books, [st(2, "edition", "the hobbit one", view="fr-1", hint="Hobbit")], {"fr-1"})
    assert books[1]["status"] == "needs_appraisal"                 # a claim routes to appraisal; it does not assert the edition


def test_statement_waits_until_its_photo_is_read():
    s = st(1, "exclude", "not mine", view="fr-3")
    assert statements.resolve(s, [], set())["status"] == "pending"
    assert statements.resolve(s, [book(1, "fr-3", "X")], {"fr-3"})["status"] == "attached"


@pytest.fixture()
def fixture_sweep(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    c = TestClient(main.app)
    sid = c.post("/api/sweeps", json={"mode": "fixture"}).json()["sweep"]["id"]
    c.post(f"/api/sweeps/{sid}/locale", json={"country": "GB"})
    return c, sid


def wait_idle(c, sid, timeout=20):
    end = time.monotonic() + timeout
    while c.get(f"/api/sweeps/{sid}").json()["pending_frames"] and time.monotonic() < end:
        time.sleep(0.1)
    return c.get(f"/api/sweeps/{sid}").json()


def test_same_view_twice_is_kept_but_not_counted_twice(fixture_sweep):
    # The first iPhone run counted one stack 10 times (71 vs ~8). A repeated view must not add books.
    c, sid = fixture_sweep
    c.post(f"/api/sweeps/{sid}/frames/fixture")
    wait_idle(c, sid)
    c.post(f"/api/sweeps/{sid}/frames/fixture")
    s = wait_idle(c, sid)
    assert [f["status"] for f in s["frames"]] == ["done", "duplicate_view"]
    assert s["frames"][1]["duplicate_of"] == "fr-0001" and s["frames"][1]["overlap"] >= 0.85
    assert len(s["books"]) == 57


def test_statement_via_api_attaches_to_the_view_on_camera(fixture_sweep):
    c, sid = fixture_sweep
    c.post(f"/api/sweeps/{sid}/frames/fixture")
    wait_idle(c, sid)
    r = c.post(f"/api/sweeps/{sid}/corrections", json={"kind": "exclude", "said": "skip that shelf, those are not mine"}).json()
    assert r["status"] == "attached" and r["count"] == 57
    c.post(f"/api/sweeps/{sid}/finish")
    end = time.monotonic() + 20
    while not (c.get(f"/api/sweeps/{sid}").json().get("packet") or {}).get("ready") and time.monotonic() < end:
        time.sleep(0.1)
    pkt = packet.build(store.load(sid))
    assert pkt["totals"]["book_count"] == 0 and pkt["totals"]["books_excluded_by_claimant"] == 57


class StatementSession(FakeSession):
    async def send_client_content(self, turns, turn_complete=False):
        text = turns.parts[0].text
        self.texts.append(text)
        call = {"is a first edition": ("record_claimant_statement", {"kind": "edition", "target_hint": ""}),
                "paraphrase-only": ("record_claimant_statement", {"kind": "exclude", "target_hint": ""}),
                "let us keep going": ("finish_sweep", {}),
                "I'm finished": ("finish_sweep", {})}
        for key, (name, args) in call.items():
            if key in text:
                await self.q.put(types.LiveServerMessage(tool_call=types.LiveServerToolCall(
                    function_calls=[types.FunctionCall(id=key, name=name, args=args)])))

    async def send_tool_response(self, function_responses):
        self.tool_responses += function_responses
        await self.q.put(types.LiveServerMessage(server_content=types.LiveServerContent(turn_complete=True)))


def test_voice_statement_uses_claimant_words_and_finish_needs_their_request(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    fake = StatementSession()
    monkeypatch.setattr(live, "connect", lambda handle: fake)
    c = TestClient(main.app)
    r = c.post("/api/sweeps", json={"mode": "live"}).json()
    sid, tok = r["sweep"]["id"], r["token"]
    with c.websocket_connect(f"/ws/live?sweep={sid}&token={tok}", headers={"origin": "http://testserver"}) as ws:
        ws.receive_json()
        ws.send_json({"type": "text", "text": "That one is a first edition"})
        tool, _ = recv_until(ws, "tool")
        assert tool["result"]["recorded_words"] == "That one is a first edition"      # claimant's words, not the model's
        ws.send_json({"type": "text", "text": "let us keep going"})
        tool, _ = recv_until(ws, "tool")
        assert tool["result"]["ok"] is False                                            # no request to finish
        ws.send_json({"type": "text", "text": "I'm finished"})
        _, seen = recv_until(ws, "finish_by_voice")
        ws.send_json({"type": "end"})
    sts = store.load(sid)["corrections"]
    assert [s["said"] for s in sts] == ["That one is a first edition"] and sts[0]["awaiting_view"] is True


def test_guidance_is_rate_limited():
    async def run():
        sent = []

        class WS:
            async def send_text(self, t): sent.append(t)
        b = live.LiveBridge.__new__(live.LiveBridge)
        b.__init__("sw-x", WS(), {})
        b.session_ready.set()
        notes = []

        async def note(text, respond=False): notes.append(text)
        b.notify = note
        await b.guide("dark", "too dark")
        await b.guide("glare", "glare")            # within 8 s of the last guidance: suppressed
        b.guidance_at["dark"] -= 10
        await b.guide("dark", "too dark again")    # same key within 30 s: suppressed
        return notes, b.stats
    notes, stats = asyncio.run(run())
    assert notes == ["(camera guidance) too dark"] and stats["guidance_suppressed"] == 2


def test_light_live_frame_matches_its_full_resolution_photo():
    # Regression (2026-11-19): a 640 px live frame was rejected against its own 1920 px photo
    # ("degenerate warp": absolute scale limit), so "it is a print" could not find the view on camera.
    import cv2
    from app.vision import align
    full = cv2.imread("tests/fixtures/images/commons_bookshelf.jpg")
    live = cv2.resize(full, (640, round(full.shape[0] * 640 / full.shape[1])))
    a = align.align(full, live)
    assert a.ok and align.overlap_fraction(a.H, live.shape, full.shape) > 0.9
    other = cv2.imread("tests/fixtures/images/commons_blyton_shelf.jpg")
    assert not align.align(other, live).ok
