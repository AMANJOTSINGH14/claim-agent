"""Step 6.1 provider run: price identified books in a market and in a second country (live retailer pages).

Usage:
  .venv/Scripts/python.exe scripts/eval_pricing.py fixture GB        # books of the CC fixture shelf (committable)
  .venv/Scripts/python.exe scripts/eval_pricing.py <sweep_id> US --counts-only   # a real sweep: counts only
"""
import json
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import store  # noqa: E402
from app.pricing import books as bp  # noqa: E402

src, market = sys.argv[1], sys.argv[2]
counts_only = "--counts-only" in sys.argv
if src == "fixture":
    from fastapi.testclient import TestClient
    from app import main
    store.SWEEPS = Path(tempfile.mkdtemp()) / "sweeps"
    c = TestClient(main.app)
    sid = c.post("/api/sweeps", json={"mode": "fixture"}).json()["sweep"]["id"]
    c.post(f"/api/sweeps/{sid}/locale", json={"country": market})
    c.post(f"/api/sweeps/{sid}/frames/fixture")
    while c.get(f"/api/sweeps/{sid}").json()["pending_frames"]:
        time.sleep(0.2)
    books = store.load(sid)["books"]
else:
    d = ROOT / "data" / "sweeps" / src / "replays"
    latest = sorted(d.iterdir())[-1] if d.exists() else None
    books = json.loads((latest / "packet" / "claim_packet.json").read_text(encoding="utf-8"))["books"]

ident = [b for b in books if b["status"] == "identified"]
t0 = time.monotonic()
local = bp.value_books(books, market)
other_market = "US" if market == "GB" else "GB"
other = bp.value_books(ident[:10], other_market)
statuses = Counter(local["by_book"][b["id"]]["pricing"].get("status") for b in ident)
comparison = []
for b in ident[:10]:
    lo, ot = local["by_book"][b["id"]], other["by_book"][b["id"]]
    row = {"book_id": b["id"],
           "local": {k: lo["replacement_cost"][k] for k in ("amount", "currency", "source", "url", "retrieved_at", "converted")} if lo["replacement_cost"] else {"missing": lo["pricing"]["status"]},
           "other": {k: ot["replacement_cost"][k] for k in ("amount", "currency", "source", "url", "retrieved_at", "converted")} if ot["replacement_cost"] else {"missing": ot["pricing"]["status"]}}
    if counts_only:     # real room data: no titles, no URLs (URL slugs reveal titles), only whether a price was found
        row = {"book_id": b["id"], "local": {"priced": "missing" not in row["local"], "converted": row["local"].get("converted")},
               "other": {"priced": "missing" not in row["other"], "converted": row["other"].get("converted")}}
    else:
        row["title"] = b["title"]
    comparison.append(row)
out = {"label": "provider (live retailer pages)" + ("; real sweep, counts only" if counts_only else "; CC fixture shelf"),
       "market": market, "second_market": other_market, "books": len(books), "identified": len(ident),
       "priced_local": sum(1 for b in ident if local["by_book"][b["id"]]["replacement_cost"]),
       "priced_local_converted": sum(1 for b in ident if (local["by_book"][b["id"]]["replacement_cost"] or {}).get("converted")),
       "statuses": dict(statuses), "appraisal": sum(1 for b in ident if local["by_book"][b["id"]]["appraisal_reasons"]),
       "seconds": round(time.monotonic() - t0, 1),
       "second_country": {"books": len(comparison), "priced_both": sum(1 for r in comparison if r["local"].get("priced", "missing" not in r["local"])
                                             and r["other"].get("priced", "missing" not in r["other"])),
                          "rows": comparison}}
name = "fixture" if src == "fixture" else "real_sweep_counts"
(ROOT / "docs" / "provider_checks").mkdir(parents=True, exist_ok=True)
(ROOT / "docs" / "provider_checks" / f"book_pricing_{name}_{market}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "second_country"}, indent=1))
print("second country:", {k: v for k, v in out["second_country"].items() if k != "rows"})
for r in comparison:
    print("  ", r.get("title", r["book_id"])[:40], "|", r["local"].get("amount") or r["local"].get("missing") or r["local"].get("priced"), r["local"].get("currency", ""),
          "|", r["other"].get("amount") or r["other"].get("missing") or r["other"].get("priced"), r["other"].get("currency", ""))
