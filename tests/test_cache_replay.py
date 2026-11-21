"""Caching and replay (no network, no model). Labels: unit + fixture."""
import hashlib
import json
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import cache, catalogue, gemini, main, replay, store
from app.vision import spines


def fake_reading(n=2):
    return spines.ShelfReading(spines=[spines.Spine(box_2d=[100, 100 + 300 * i, 900, 300 + 300 * i], pose="upright",
                                                    legibility="legible", visible_text=f"T{i}", title_text=f"T{i}",
                                                    author_text=None, publisher_text=None, edition_cues=[],
                                                    cut_off=False, confidence=0.9) for i in range(n)], notes="")


@pytest.fixture()
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network/model call during an offline test")
    monkeypatch.setattr(gemini, "generate", boom)
    monkeypatch.setattr(catalogue.httpx, "get", boom)


def test_cache_key_depends_on_model_version_input_and_extra():
    base = cache.key("price", "m1", "v1", "abc", {"country": "GB", "condition": "used"})
    assert base == cache.key("price", "m1", "v1", "abc", {"condition": "used", "country": "GB"})   # order-free
    for other in (cache.key("price", "m2", "v1", "abc", {"country": "GB", "condition": "used"}),
                  cache.key("price", "m1", "v2", "abc", {"country": "GB", "condition": "used"}),
                  cache.key("price", "m1", "v1", "abd", {"country": "GB", "condition": "used"}),
                  cache.key("price", "m1", "v1", "abc", {"country": "US", "condition": "used"}),
                  cache.key("price", "m1", "v1", "abc", {"country": "GB", "condition": "new"})):
        assert other != base


def test_reading_is_cached_refreshable_and_never_silently_requested(tmp_path, monkeypatch):
    calls = []

    def fake_generate(contents, **kw):
        calls.append(kw["models"][0])
        return gemini.Result(model=kw["models"][0], text="", parsed=fake_reading(), latency_s=0.1, usage={}, attempts=[])
    monkeypatch.setattr(gemini, "generate", fake_generate)
    img = cv2.imencode(".jpg", np.full((400, 300, 3), 200, np.uint8))[1].tobytes()
    kw = dict(models=["model-a", "model-b"], tiles=1, cache_root=tmp_path)

    _, prov1 = spines.read_spines(img, **kw)
    _, prov2 = spines.read_spines(img, **kw)
    _, prov3 = spines.read_spines(img, refresh=True, **kw)
    assert [p["cache"] for p in prov1 + prov2 + prov3] == ["fresh", "hit", "refresh"]
    assert len(calls) == 2 and prov2[0]["model"] == "model-a"
    # a cached answer from a fallback model in the chain is reused too
    _, prov4 = spines.read_spines(img, models=["model-b", "model-a"], tiles=1, cache_root=tmp_path)
    assert prov4[0]["cache"] == "hit" and len(calls) == 2
    other = cv2.imencode(".jpg", np.full((400, 300, 3), 50, np.uint8))[1].tobytes()
    with pytest.raises(spines.CacheMiss):
        spines.read_spines(other, allow_model=False, **kw)
    assert len(calls) == 2


def test_replay_rebuilds_offline_and_keeps_the_original_packet(tmp_path, monkeypatch, no_network):
    monkeypatch.setattr(store, "SWEEPS", tmp_path / "sweeps")
    monkeypatch.setattr(catalogue, "CACHE", tmp_path / "olcache")              # fixture runs must not need it
    c = TestClient(main.app)
    sid = c.post("/api/sweeps", json={"mode": "fixture"}).json()["sweep"]["id"]
    c.post(f"/api/sweeps/{sid}/locale", json={"country": "US"})
    c.post(f"/api/sweeps/{sid}/frames/fixture")
    end = time.monotonic() + 20
    while c.get(f"/api/sweeps/{sid}").json()["pending_frames"] and time.monotonic() < end:
        time.sleep(0.1)
    first = c.get(f"/api/sweeps/{sid}").json()["books"][0]["id"]
    c.post(f"/api/sweeps/{sid}/corrections", json={"target_id": first, "kind": "edition", "said": "that is a first edition"})
    c.post(f"/api/sweeps/{sid}/finish")
    while not (c.get(f"/api/sweeps/{sid}").json().get("packet") or {}).get("ready") and time.monotonic() < end:
        time.sleep(0.1)
    original = store.sweep_dir(sid) / "packet" / "claim_packet.json"
    before = hashlib.sha256(original.read_bytes()).hexdigest()

    log = replay.main([sid, "--stages", "read,verify,catalogue,books,room,packet"])
    assert hashlib.sha256(original.read_bytes()).hexdigest() == before          # original untouched
    out = store.sweep_dir(sid) / "replays" / log["replay_id"]
    pkt = json.loads((out / "packet" / "claim_packet.json").read_text(encoding="utf-8"))
    assert pkt["replay"]["of_sweep"] == sid
    assert log["fresh"] == {}                                                   # nothing requested
    assert log["reused"]["read:fixture"] == 1
    assert set(log["reused"]) <= {"read:fixture", "verify:fixture", "catalogue:fixture"} and log["reused"]["catalogue:fixture"] >= 20
    assert log["identical_books"] is True
    assert all(v["original"] == v["replay"] for v in log["comparison"].values())
    # the claimant statement survives the rebuild, attributed and verbatim
    assert pkt["books"][0]["claimant_statements"][0]["said"] == "that is a first edition"
    assert (out / "packet" / "frames" / "fr-0001.jpg").exists()
