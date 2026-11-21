"""Write claim_packet_strict.json: only the fields of the brief's output contract, derived from claim_packet.json.

The original packet is never changed (it is the evidence of the recorded run). This copy keeps exactly the brief's
fields and shapes: money as numbers rounded to cents, excluded_from_totals as a count. Empty stays empty (null).

Usage: .venv/Scripts/python.exe scripts/strict_packet.py <packet folder>
"""
from __future__ import annotations

import json
import sys
from decimal import Decimal
from pathlib import Path

SWEEP = ["id", "captured_at", "device", "duration_s", "country", "currency"]
ROOM = ["length_m", "width_m", "height_m", "floor_area_m2", "wall_area_m2", "shelved_wall_area_m2", "scale_method", "confidence"]
BOOK = ["id", "shelf", "position", "frame_ref", "status", "title", "author", "edition", "isbn",
        "spine_height_cm", "spine_thickness_cm", "id_confidence"]
BOOK_COST = ["amount", "source", "url", "retrieved_at", "converted"]
BOOK_USED = ["amount", "source", "url", "retrieved_at", "condition_assumed"]
ITEM = ["id", "category", "description", "brand_model", "frame_ref"]
ITEM_COST = ["low", "high", "source", "url", "retrieved_at"]
TOTALS = ["book_count", "books_identified", "books_unidentified", "shelf_run_m", "books_replacement_cost",
          "books_used_value", "items_replacement_cost_low", "items_replacement_cost_high"]
MONEY = {"amount", "low", "high", "books_replacement_cost", "books_used_value",
         "items_replacement_cost_low", "items_replacement_cost_high"}


def value(key, v):
    if key in MONEY and v is not None:
        return float(Decimal(str(v)).quantize(Decimal("0.01")))
    return v


def pick(src: dict | None, keys: list[str]) -> dict | None:
    if src is None:
        return None
    return {k: value(k, src.get(k)) for k in keys}


def strict(p: dict) -> dict:
    books = [{**pick(b, BOOK), "replacement_cost": pick(b.get("replacement_cost"), BOOK_COST),
              "used_value": pick(b.get("used_value"), BOOK_USED)} for b in p["books"]]
    items = []
    for i in p["items"]:
        dims = i.get("dimensions_cm")
        items.append({**pick(i, ITEM), "dimensions_cm": pick(dims, ["w", "h", "d"]), "status": i.get("status"),
                      "replacement_cost": pick(i.get("replacement_cost"), ITEM_COST), "confidence": i.get("confidence")})
    excluded = p["totals"].get("excluded_from_totals")
    totals = {**pick(p["totals"], TOTALS),
              "excluded_from_totals": len(excluded) if isinstance(excluded, list) else excluded}
    return {"sweep": pick(p["sweep"], SWEEP), "room": pick(p["room"], ROOM), "books": books, "items": items,
            "totals": totals, "review_queue": [{"ref_id": q["ref_id"], "reason": q["reason"]} for q in p["review_queue"]]}


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    packet = json.loads((folder / "claim_packet.json").read_text(encoding="utf-8"))
    out = folder / "claim_packet_strict.json"
    out.write_text(json.dumps(strict(packet), indent=2, ensure_ascii=False), encoding="utf-8")
    print(out)
