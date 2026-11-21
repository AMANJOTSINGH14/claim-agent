"""Re-run selected stages of a saved sweep, without touching its original packet.

  python -m app.replay <sweep_id> [--stages read,catalogue,books,packet] [--refresh read,catalogue]

Defaults: --stages books,packet (pure: geometry/inventory rebuild, totals, report; no network).
- `read` re-reads the saved frames using cached answers only. A cache miss is an error, never a
  silent model call. `--refresh read` deliberately asks the model again.
- `catalogue` re-matches from cached/recorded catalogue responses (offline) unless `--refresh catalogue`.
- `room` measures the original wall photos again with recorded scale and cached corner locations, offline.
Outputs go to data/sweeps/<id>/replays/<replay_id>/ (stages/, packet/, packet.zip, replay.json).
replay.json records which stage results were reused and which made fresh requests, and a comparison
with the original packet.
"""
from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

from . import packet, pipeline, store

STAGES = ("read", "verify", "catalogue", "books", "room", "price", "packet")


def replay(sweep_id: str, stages: list[str], refresh: list[str]) -> dict:
    if "room" in refresh:
        raise ValueError("Room replay uses cached observations. Select --stages room without --refresh room.")
    t_all = time.monotonic()
    original = store.load(sweep_id)
    d = store.sweep_dir(sweep_id)
    rid = datetime.now().strftime("rp-%Y%m%d-%H%M%S")
    out = d / "replays" / rid
    stage_root = out / "stages"
    state = copy.deepcopy(original)
    offline = state["mode"] == "fixture"
    log = {"replay_id": rid, "sweep_id": sweep_id, "started_at": store.now_iso(), "stages": stages,
           "refresh": refresh, "reused": {}, "fresh": {}, "durations_s": {}}

    def count(kind, key):
        log[kind][key] = log[kind].get(key, 0) + 1

    if "read" in stages:
        t0 = time.monotonic()
        for f in state["frames"]:
            if not (d / "stages" / "read" / f"{f['id']}.json").exists():
                continue          # not read in the original sweep (same view / covered by another photo)
            rec = pipeline.read_stage(stage_root, d / "frames" / f"{f['id']}.jpg", f["id"], state["mode"],
                                      refresh="read" in refresh, allow_model="read" in refresh,
                                      usage_log=out / "usage.jsonl", wall_view=f.get("role") == "wall")
            for p in rec["provenance"]:
                count("fresh" if p["cache"] in ("fresh", "refresh") else "reused", f"read:{p['cache']}")
            f["reader_cache"] = [p["cache"] for p in rec["provenance"]]
        log["durations_s"]["read"] = round(time.monotonic() - t0, 3)

    def saved(kind, fid):
        p = stage_root / kind / f"{fid}.json"
        p = p if p.exists() else d / "stages" / kind / f"{fid}.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    if "verify" in stages:
        t0 = time.monotonic()
        for f in state["frames"]:
            rd = saved("read", f["id"])
            if not rd:
                continue
            rec = pipeline.verify_stage(stage_root, d / "frames" / f"{f['id']}.jpg", rd, state["mode"],
                                        refresh="verify" in refresh, allow_model="verify" in refresh,
                                        usage_log=out / "usage.jsonl")
            for p in rec["provenance"]:
                count("fresh" if p.get("cache") in ("fresh", "refresh") else "reused", f"verify:{p.get('cache')}")
        log["durations_s"]["verify"] = round(time.monotonic() - t0, 3)

    if "catalogue" in stages:
        t0 = time.monotonic()
        for f in state["frames"]:
            src = stage_root / "read" / f"{f['id']}.json"
            src = src if src.exists() else d / "stages" / "read" / f"{f['id']}.json"
            if not src.exists():
                continue
            rec = pipeline.catalogue_stage(stage_root, json.loads(src.read_text(encoding="utf-8")),
                                           offline=offline or "catalogue" not in refresh,
                                           refresh="catalogue" in refresh, verify_record=saved("verify", f["id"]))
            for m in rec["matches"].values():
                source = (m or {}).get("lookup_source")
                if source:                     # None = nothing to look up (e.g. title not fully legible)
                    count("fresh" if source == "network" else "reused", f"catalogue:{source}")
        log["durations_s"]["catalogue"] = round(time.monotonic() - t0, 3)

    if "books" in stages or "read" in stages or "verify" in stages or "catalogue" in stages:
        t0 = time.monotonic()
        state["books"], state["statement_status"], state["inventory"] = pipeline.build_books(
            state["frames"], stage_root, state.get("corrections"), fallback_root=d / "stages",
            square_mm=state.get("scale_square_mm"), card_long_mm=state.get("scale_card_long_mm"))
        state["items"] = state["inventory"].pop("items", [])
        log["durations_s"]["books"] = round(time.monotonic() - t0, 3)

    if "room" in stages:
        t0 = time.monotonic()
        # Copy only recorded inputs the replay has not already regenerated.
        stage_root.mkdir(parents=True, exist_ok=True)
        for kind in ("read", "scale", "card", "paper"):
            for src in (d / "stages" / kind).glob("*.json"):
                dest = stage_root / kind / src.name
                if not dest.exists():
                    dest.parent.mkdir(exist_ok=True)
                    shutil.copyfile(src, dest)
        tracked = d / "stages" / "tracking.json"
        if tracked.exists() and not (stage_root / tracked.name).exists():
            shutil.copyfile(tracked, stage_root / tracked.name)
        state["room"] = pipeline.room_stage(stage_root, state["frames"], state["mode"], img_dir=d / "frames",
            square_mm=state.get("scale_square_mm"), paper_mm=state.get("wall_paper_mm"),
            card_long_mm=state.get("scale_card_long_mm"), turns=state.get("room_turns"), allow_model=False)
        for row in state["room"].get("measurements", []):
            if row.get("cache") == "hit":
                count("reused", f"room:{row['kind']}")
        log["durations_s"]["room"] = round(time.monotonic() - t0, 3)

    if "price" in stages and state.get("country"):
        from .pricing import books as books_pricing
        t0 = time.monotonic()
        state["valuations"] = books_pricing.value_books(state["books"], state["country"], refresh="price" in refresh,
                                                        offline="price" not in refresh)
        state["spoken_summary"] = None  # no new readback took place during the replay
        log["durations_s"]["price"] = round(time.monotonic() - t0, 3)
        for v in state["valuations"]["by_book"].values():
            for c in v["pricing"].get("comparables", []):
                count("fresh" if c.get("cache") == "fresh" else "reused", f"price:{c.get('cache')}")

    if "packet" in stages:
        t0 = time.monotonic()
        pkt = packet.write(state, out / "packet", out / "packet.zip",
                           extra={"replay": {"replay_id": rid, "of_sweep": sweep_id, "stages": stages, "refresh": refresh,
                                             "note": "REPLAY output; the original packet is unchanged"}})
        log["durations_s"]["packet"] = round(time.monotonic() - t0, 3)
        orig_path = d / "packet" / "claim_packet.json"
        if orig_path.exists():
            orig = json.loads(orig_path.read_text(encoding="utf-8"))
            keys = ("book_count", "books_identified", "books_unidentified", "books_replacement_cost", "books_used_value")
            log["comparison"] = {k: {"original": orig["totals"].get(k), "replay": pkt["totals"].get(k)} for k in keys}
            log["identical_books"] = [b["observed"]["visible_text"] for b in orig["books"]] == \
                                     [b["observed"]["visible_text"] for b in pkt["books"]]
    log["total_s"] = round(time.monotonic() - t_all, 3)
    out.mkdir(parents=True, exist_ok=True)
    (out / "replay.json").write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    log["out_dir"] = str(out)
    return log


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_id")
    ap.add_argument("--stages", default="books,packet")
    ap.add_argument("--refresh", default="", help="stages to re-request deliberately: read, catalogue")
    a = ap.parse_args(argv)
    stages = [s for s in a.stages.split(",") if s]
    refresh = [s for s in a.refresh.split(",") if s]
    bad = [s for s in stages + refresh if s not in STAGES]
    if bad:
        ap.error(f"unknown stage(s): {bad}; choose from {STAGES}")
    log = replay(a.sweep_id, stages, refresh)
    print(json.dumps(log, indent=2, ensure_ascii=False))
    return log


if __name__ == "__main__":
    main()
