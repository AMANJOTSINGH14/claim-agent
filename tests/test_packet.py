"""Claim packet contract, independent totals check, report links, spoken summary. Labels: fixture, mocked."""
import io
import json
import re
import time
import zipfile
from decimal import Decimal

from fastapi.testclient import TestClient

from app import live, main, packet, store
from tests.test_live_bridge import FakeSession, phone_drops, recv_until

SPEC = {
    "sweep": ["id", "captured_at", "device", "duration_s", "country", "currency"],
    "room": ["length_m", "width_m", "height_m", "floor_area_m2", "wall_area_m2", "shelved_wall_area_m2", "scale_method", "confidence"],
    "books[]": ["id", "shelf", "position", "frame_ref", "status", "title", "author", "edition", "isbn", "spine_height_cm",
                "spine_thickness_cm", "id_confidence", "replacement_cost", "used_value"],
    "items[]": ["id", "category", "description", "brand_model", "frame_ref", "dimensions_cm", "status", "replacement_cost", "confidence"],
    "totals": ["book_count", "books_identified", "books_unidentified", "shelf_run_m", "books_replacement_cost", "books_used_value",
               "items_replacement_cost_low", "items_replacement_cost_high", "excluded_from_totals"],
    "review_queue[]": ["ref_id", "reason"],
}


def fixture_packet(tmp_path, monkeypatch, with_prices=True):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    c = TestClient(main.app)
    sid = c.post("/api/sweeps", json={"mode": "fixture"}).json()["sweep"]["id"]
    c.post(f"/api/sweeps/{sid}/locale", json={"country": "GB"})
    c.post(f"/api/sweeps/{sid}/frames/fixture")
    while c.get(f"/api/sweeps/{sid}").json()["pending_frames"]:
        time.sleep(0.1)
    if with_prices:     # known verified-looking values, produced through the normal Finish path
        def fake_value_books(books, market, **kw):
            ident = [b for b in books if b["status"] == "identified"]
            return {"by_book": {b["id"]: {"replacement_cost": {"amount": f"{7 + k * 0.33:.2f}", "currency": "GBP", "source": "test",
                                                               "url": "https://x.test", "retrieved_at": "2026-11-19", "converted": False},
                                         "used_value": None, "pricing": {"status": "priced"},
                                         "appraisal_reasons": ["test appraisal"] if k == 0 else []} for k, b in enumerate(ident)}}
        monkeypatch.setattr(main.books_pricing, "value_books", fake_value_books)
        monkeypatch.setattr(main.items_pricing, "price_range", lambda it, market, **kw: (
            {"status": "range", "replacement_cost": {"low": "9.99", "high": "29.01", "currency": "GBP"}} if it["category"] == "lamp"
            else {"status": "needs_appraisal", "replacement_cost": None, "reason": "artwork"}))
        with store.lock(sid):
            st = store.load(sid)
            st["items"] = [{"id": "it-0001", "category": "lamp", "description": "lamp", "frame_id": "fr-0001", "confidence": 0.9},
                           {"id": "it-0002", "category": "portrait", "description": "portrait", "frame_id": "fr-0001", "confidence": 0.8}]
            store.save(st)
    c.post(f"/api/sweeps/{sid}/finish")
    end = time.monotonic() + 30
    while not (c.get(f"/api/sweeps/{sid}").json().get("packet") or {}).get("ready") and time.monotonic() < end:
        time.sleep(0.1)
    return c, sid


def test_packet_has_every_spec_field(tmp_path, monkeypatch):
    c, sid = fixture_packet(tmp_path, monkeypatch, with_prices=False)
    p = json.loads((store.sweep_dir(sid) / "packet" / "claim_packet.json").read_text(encoding="utf-8"))
    for section, keys in SPEC.items():
        rows = p[section[:-2]] if section.endswith("[]") else [p[section]]
        for row in rows:
            assert set(keys) <= set(row), (section, set(keys) - set(row))
    for b in p["books"]:
        assert b["status"] in ("identified", "unidentified", "needs_appraisal")


def test_totals_match_an_independent_decimal_recomputation(tmp_path, monkeypatch):
    c, sid = fixture_packet(tmp_path, monkeypatch)
    p = json.loads((store.sweep_dir(sid) / "packet" / "claim_packet.json").read_text(encoding="utf-8"))
    claimed = [b for b in p["books"] if not b.get("excluded")]
    counted = [Decimal(b["replacement_cost"]["amount"]) for b in claimed
               if b["status"] != "needs_appraisal" and b.get("replacement_cost")]
    assert Decimal(p["totals"]["books_replacement_cost"]) == sum(counted)
    assert p["totals"]["books_needs_appraisal"] == 1                      # the appraisal row's price is not in the sum
    assert (p["totals"]["items_replacement_cost_low"], p["totals"]["items_replacement_cost_high"]) == ("9.99", "29.01")
    assert {"it-0002"} <= {x["ref_id"] for x in p["totals"]["excluded_from_totals"]}
    assert p["totals"]["book_count"] == len(claimed)
    # spoken summary uses exactly these values
    s = p["spoken_summary"]
    assert f"{p['totals']['book_count']} books recorded" in s and p["totals"]["books_replacement_cost"] in s and "9.99 to 29.01 GBP" in s


def test_downloaded_report_links_all_resolve(tmp_path, monkeypatch):
    c, sid = fixture_packet(tmp_path, monkeypatch)
    z = zipfile.ZipFile(io.BytesIO(c.get(f"/api/sweeps/{sid}/packet.zip").content))
    z.extractall(tmp_path / "x")
    root = tmp_path / "x" / sid
    report = (root / "report.html").read_text(encoding="utf-8")
    rel = set(re.findall(r'(?:href|src)="((?:frames|crops)/[^"#]+)"', report))
    assert any(r.startswith("crops/") for r in rel) and any(r.startswith("frames/") for r in rel)
    assert all((root / r).exists() for r in rel), [r for r in rel if not (root / r).exists()]
    assert "Spine (verbatim)" in report and "Review queue" in report and "Cost and timing" in report


class SummarySession(FakeSession):
    async def send_client_content(self, turns, turn_complete=False):
        text = turns.parts[0].text
        self.texts.append(text)
        if "claim packet is ready" in text:
            from tests.test_live_bridge import DONE, audio_msg
            for m in (audio_msg("Here is your summary. Goodbye."), DONE):
                await self.q.put(m)


def test_finish_keeps_the_call_until_the_summary_is_spoken(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    fake = SummarySession()
    monkeypatch.setattr(live, "connect", lambda handle: fake)
    c = TestClient(main.app)
    r = c.post("/api/sweeps", json={"mode": "live"}).json()
    sid, tok = r["sweep"]["id"], r["token"]
    with phone_drops(), c.websocket_connect(f"/ws/live?sweep={sid}&token={tok}", headers={"origin": "http://testserver"}) as ws:
        ws.receive_json()
        c.post(f"/api/sweeps/{sid}/locale", json={"country": "IN"}, headers={"X-Sweep-Token": tok})
        c.post(f"/api/sweeps/{sid}/finish", headers={"X-Sweep-Token": tok})
        recv_until(ws, "summary", limit=80)
        recv_until(ws, "turn_complete", limit=80)
    summary_note = next(t for t in fake.texts if "claim packet is ready" in t)
    assert store.load(sid)["spoken_summary"] in summary_note
