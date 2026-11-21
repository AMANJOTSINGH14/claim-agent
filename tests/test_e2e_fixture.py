"""End-to-end through the real HTTP routes, in FIXTURE mode (no network, no model). Label: fixture."""
import hashlib
import io
import json
import re
import time
import zipfile

import pytest
from fastapi.testclient import TestClient

from app import catalogue, main, packet, store


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    monkeypatch.setattr(catalogue, "CACHE", tmp_path / "cache")      # fixture mode must not need it
    return TestClient(main.app)


def wait_for(client, sid, pred, timeout=20):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        s = client.get(f"/api/sweeps/{sid}").json()
        if pred(s):
            return s
        time.sleep(0.1)
    raise AssertionError(f"timed out; last state status={s.get('status')}")


def test_fixture_sweep_end_to_end(client, tmp_path):
    r = client.post("/api/sweeps", json={"mode": "fixture", "device": "pytest"})
    assert r.status_code == 200
    sid = r.json()["sweep"]["id"]
    assert re.fullmatch(r"sw-\d{8}-\d{6}-[0-9a-f]{6}", sid)

    # capture before locale is refused
    assert client.post(f"/api/sweeps/{sid}/frames/fixture").status_code == 409
    assert client.post(f"/api/sweeps/{sid}/locale", json={"country": "gb"}).json()["currency"] == "GBP"

    frame = client.post(f"/api/sweeps/{sid}/frames/fixture").json()
    s = wait_for(client, sid, lambda s: s["pending_frames"] == 0)
    assert s["frames"][0]["status"] == "done"
    assert len(s["books"]) == 57                                   # every recorded spine becomes a physical book
    assert {b["status"] for b in s["books"]} <= {"identified", "unidentified"}
    ident = [b for b in s["books"] if b["status"] == "identified"]
    assert {"The Secret of Cliff Castle", "Adventures of the Six Cousins", "Five on a Treasure Island"} <= {b["title"] for b in ident}
    # the title the first reader invented for a blank spine is rejected by the independent crop reading
    sea = next(b for b in s["books"] if "Sea of Adventure" in b["observed"]["visible_text"])
    assert sea["status"] == "unidentified" and sea["observed"]["text_verified"] is False and sea["observed"]["legibility"] == "partial"
    assert all(b["observed"]["text_verified"] for b in ident)          # only cross-checked titles are identified
    # the spine reading is preserved separately from the catalogue title
    assert ident[0]["observed"]["visible_text"] != ident[0]["title"]
    assert ident[0]["edition"] is None and ident[0]["isbn"] is None   # a spine does not prove an edition

    # Finish twice: one packet build, no duplicates
    client.post(f"/api/sweeps/{sid}/finish")
    client.post(f"/api/sweeps/{sid}/finish")
    s = wait_for(client, sid, lambda s: (s.get("packet") or {}).get("ready"))
    assert sum(e["kind"] == "finish_requested" for e in s["events"]) == 1
    assert s["timings"]["finish_to_packet_s"] < 60

    z = zipfile.ZipFile(io.BytesIO(client.get(f"/api/sweeps/{sid}/packet.zip").content))
    out = tmp_path / "extracted"
    z.extractall(out)
    root = out / sid
    pkt = json.loads((root / "claim_packet.json").read_text(encoding="utf-8"))
    assert pkt["sweep"]["id"] == sid and pkt["sweep"]["mode"] == "fixture" and pkt["label"].startswith("FIXTURE")
    assert pkt["sweep"]["country"] == "GB" and pkt["sweep"]["currency"] == "GBP"
    assert pkt["totals"]["book_count"] == 57 and pkt["totals"]["books_identified"] == len(ident)
    assert pkt["totals"]["books_replacement_cost"] is None           # nothing priced yet -> null, not 0
    assert len(pkt["totals"]["excluded_from_totals"]) == 57 * 2
    assert pkt["timing"]["finish_to_packet_s"] is not None

    report = (root / "report.html").read_text(encoding="utf-8")
    assert "FIXTURE" in report
    links = set(re.findall(r'href="(frames/[^"]+)"', report))
    assert links == {f"frames/{frame['id']}.jpg"}
    linked = root / next(iter(links))
    assert hashlib.sha256(linked.read_bytes()).hexdigest() == frame["sha256"]   # the exact saved evidence


def test_other_browsers_cannot_read_a_sweep(client):
    sid = client.post("/api/sweeps", json={"mode": "fixture"}).json()["sweep"]["id"]
    other = TestClient(main.app)
    assert other.get(f"/api/sweeps/{sid}").status_code == 404
    assert other.get(f"/api/sweeps/{sid}", headers={"X-Sweep-Token": "wrong"}).status_code == 404


def test_each_sweep_gets_a_unique_id(client):
    ids = {client.post("/api/sweeps", json={"mode": "fixture"}).json()["sweep"]["id"] for _ in range(5)}
    assert len(ids) == 5


def test_totals_are_decimal_safe_and_list_exclusions():
    books = [{"id": "a", "status": "identified", "replacement_cost": {"amount": "0.10"}, "used_value": None},
             {"id": "b", "status": "identified", "replacement_cost": {"amount": "0.20"}, "used_value": {"amount": "1.005"}},
             {"id": "c", "status": "needs_appraisal", "replacement_cost": None, "used_value": None}]
    t = packet.compute_totals(books, [])
    assert t["books_replacement_cost"] == "0.30"                     # float would give 0.30000000000000004
    assert t["books_used_value"] == "1.01"                           # ROUND_HALF_UP to cents
    assert {"ref_id": "c", "field": "replacement_cost", "reason": "needs appraisal"} in t["excluded_from_totals"]
    assert t["items_replacement_cost_low"] is None
