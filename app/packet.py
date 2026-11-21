"""Build the claim packet: claim_packet.json first, then report.html rendered FROM that JSON.

Rules:
- missing evidence is null, never a guess
- money is Decimal, serialised as a string with 2 decimal places; totals sum only rows that have a
  value, and every row/field left out is listed in totals.excluded_from_totals
- frames referenced by the report are copied into packet/frames/ and linked with relative paths,
  so links work after the zip is downloaded and extracted
"""
from __future__ import annotations

import html
import json
import shutil
import zipfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from . import costs, report, store

SCHEMA_VERSION = "claim-packet-v0.1"
CENTS = Decimal("0.01")


def money(value) -> Decimal | None:
    return None if value is None else Decimal(str(value)).quantize(CENTS, rounding=ROUND_HALF_UP)


def _amount(obj: dict | None, key: str = "amount") -> Decimal | None:
    return money(obj.get(key)) if obj and obj.get(key) is not None else None


def summary_text(p: dict) -> str:
    """The words the agent must say at the end, built only from the packet's own values."""
    t, cur = p["totals"], p["sweep"].get("currency") or ""
    parts = [f"{t['book_count']} books recorded", f"{t['books_identified']} identified",
             f"{t['books_unidentified']} not identified", f"{t.get('books_needs_appraisal', 0)} need expert appraisal"]
    if t.get("books_excluded_by_claimant"):
        parts.append(f"{t['books_excluded_by_claimant']} excluded because you said they are not yours")
    money = (f"replacement value of the books with a verified price: {t['books_replacement_cost']} {cur}"
             if t["books_replacement_cost"] else "no verified book prices yet")
    items = (f"other items: {t['items_replacement_cost_low']} to {t['items_replacement_cost_high']} {cur}"
             if t["items_replacement_cost_low"] else "no priced items")
    return (f"{'; '.join(parts)}; {money}; {items}; {len(p['review_queue'])} entries for human review. "
            "Used values are not included. A person will review this packet; nothing has been submitted or approved.")


def _items(state: dict) -> list[dict]:
    """Items with spec fields; unpriced items are needs_appraisal (with the reason) so they never count."""
    vals = state.get("item_valuations") or {}
    out = []
    for it in state.get("items", []):
        v = vals.get(it["id"]) or {}
        status = {"range": "range", "priced": "priced"}.get(v.get("status"), "needs_appraisal")
        if it["category"] in ("portrait", "framed_art") and it.get("art_status") != "print":
            status = "needs_appraisal"
        out.append({"id": it["id"], "category": it["category"], "description": it["description"],
                    "brand_model": it.get("brand_model"), "material": it.get("material"),
                    "frame_ref": f"frames/{it['frame_id']}.jpg", "dimensions_cm": it.get("dimensions_cm"),
                    "dimensions_basis": it.get("dimensions_basis"), "status": status,
                    "replacement_cost": v.get("replacement_cost"), "confidence": it.get("confidence"),
                    "art_status": it.get("art_status"), "claimant_statements": it.get("claimant_statements", []),
                    "seen_in": it.get("seen_in"), "pricing_note": v.get("reason") or (v.get("status") if status == "needs_appraisal" else None)})
    return out


def compute_totals(books: list[dict], items: list[dict]) -> dict:
    """Decimal-safe totals. A total is null when no row contributes to it."""
    excluded = [{"ref_id": b["id"], "field": "all", "reason": b["excluded"]["reason"]} for b in books if b.get("excluded")]
    claimed = [b for b in books if not b.get("excluded")]

    def total(rows, field, key="amount"):
        acc, any_value = Decimal("0"), False
        for r in rows:
            v = None if r.get("status") == "needs_appraisal" else _amount(r.get(field), key)
            if v is None:
                excluded.append({"ref_id": r["id"], "field": f"{field}.{key}" if key != "amount" else field,
                                 "reason": "needs appraisal" if r.get("status") == "needs_appraisal" else "no verified value"})
            else:
                acc += v; any_value = True
        return str(acc.quantize(CENTS)) if any_value else None

    return {
        "book_count": len(claimed),
        "books_identified": sum(b["status"] == "identified" for b in claimed),
        "books_unidentified": sum(b["status"] == "unidentified" for b in claimed),
        "books_needs_appraisal": sum(b["status"] == "needs_appraisal" for b in claimed),
        "books_excluded_by_claimant": len(books) - len(claimed),
        "shelf_run_m": None,             # filled from inventory in build()
        "books_replacement_cost": total(claimed, "replacement_cost"),
        "books_used_value": total(claimed, "used_value"),
        "items_replacement_cost_low": total(items, "replacement_cost", "low"),
        "items_replacement_cost_high": total(items, "replacement_cost", "high"),
        "excluded_from_totals": excluded,
    }


def build(state: dict) -> dict:
    """Assemble the packet dict from sweep state (pure apart from reading state)."""
    frames = {f["id"]: f for f in state["frames"]}
    vals = (state.get("valuations") or {}).get("by_book", {})
    books = []
    for b in state["books"]:
        b = {**b, "frame_ref": f"frames/{b['frame_id']}.jpg" if b.get("frame_id") in frames else None}
        v = vals.get(b["id"])
        if v:
            b["replacement_cost"], b["used_value"] = v["replacement_cost"], v["used_value"]
            b["pricing"] = v["pricing"] | {"used_value_status": v.get("used_value_status")}
            if v["appraisal_reasons"] and b["status"] != "needs_appraisal":
                b["status"] = "needs_appraisal"
                b["review_reason"] = "; ".join(v["appraisal_reasons"])
            elif v["appraisal_reasons"]:
                b["review_reason"] = (b.get("review_reason") or "") + "; " + "; ".join(v["appraisal_reasons"])
        books.append(b)
    review = []
    for it in _items(state):
        if it["status"] == "needs_appraisal":
            review.append({"ref_id": it["id"], "reason": f"item needs appraisal: {it['pricing_note'] or 'artwork/portrait'}"})
    for r in state.get("statement_status") or []:
        if r["status"] in ("ambiguous", "pending", "unresolved"):
            st = next((c for c in state.get("corrections", []) if c["id"] == r["statement_id"]), {})
            review.append({"ref_id": r["statement_id"], "reason": f"claimant statement {r['status']}: {st.get('said')!r}"
                           + (f"; candidates: {', '.join(r['candidates'])}" if r.get("candidates") else "")})
    for b in books:
        if b.get("excluded"):
            review.append({"ref_id": b["id"], "reason": f"excluded by claimant: {b['excluded'].get('said')!r}"})
            continue
        if b["status"] == "needs_appraisal":
            review.append({"ref_id": b["id"], "reason": b.get("review_reason") or "needs human appraisal"})
            continue
        if b["status"] == "unidentified":
            review.append({"ref_id": b["id"], "reason": b.get("review_reason") or "spine not matched to a catalogue work"})
        if b.get("replacement_cost") is None:
            st = (b.get("pricing") or {}).get("status", "not priced")
            review.append({"ref_id": b["id"], "reason": {"provider_failed": "replacement price: retailer pages blocked or failed (provider failure)",
                                                         "no_offer_found": "replacement price: no verified offer found (missing offer)",
                                                         "no_edition_with_isbn": "replacement price: no catalogue edition with an ISBN",
                                                         "no_equivalent_binding": "replacement price: no edition on sale with the binding seen on the spine"}
                           .get(st, f"no verified replacement price ({st})")})
        if b.get("used_value") is None and b["status"] == "identified":
            review.append({"ref_id": b["id"], "reason": "used value: no authorised used-price source yet"})
    duration = None
    if state["timings"].get("finish_requested_monotonic"):
        duration = round(state["timings"]["finish_requested_monotonic"] - state["timings"]["started_monotonic"], 1)
    return {
        "schema_version": SCHEMA_VERSION,
        "label": "FIXTURE — recorded test data, not a real sweep" if state["mode"] == "fixture" else "live sweep",
        "sweep": {"id": state["id"], "captured_at": state["created_at"], "device": state.get("device"),
                  "duration_s": duration, "country": state.get("country"), "currency": state.get("currency"),
                  "mode": state["mode"]},
        "room": {**{k: None for k in ("length_m", "width_m", "height_m", "floor_area_m2", "floor_area_ft2", "wall_area_m2",
                                      "wall_area_ft2", "shelved_wall_area_m2", "shelved_wall_area_ft2", "scale_method",
                                      "confidence")}, **(state.get("room") or {})},
        "books": books,
        "items": _items(state),
        "totals": {**compute_totals(books, _items(state)),
                   "shelf_run_m": (state.get("inventory") or {}).get("shelf_run_m")},
        "measurement": {"coverage": (state.get("inventory") or {}).get("measurement_coverage"),
                        "regions": (state.get("inventory") or {}).get("regions"),
                        "scale_card_square_mm": state.get("scale_square_mm"),
                        "plain_card_long_mm": state.get("scale_card_long_mm"),
                        "wall_paper_mm": state.get("wall_paper_mm"),
                        "method": "printed ChArUco card on the shelf plane; planar homography per region; "
                                  "withheld where the card is missing, off-plane (parallax) or implausible"},
        "review_queue": review,
        "frames": [{"id": f["id"], "ref": f"frames/{f['id']}.jpg", "received_at": f["received_at"], "sha256": f["sha256"],
                    "width": f.get("width"), "height": f.get("height"), "source": f["source"],
                    "reader_cache": f.get("reader_cache")} for f in state["frames"]],
        "claimant_statements": state.get("corrections", []),
        "statement_status": state.get("statement_status", []),
        "pricing_policy": {"replacement_cost": "lowest verified NEW offer for a currently sold equivalent copy in the claimant's "
                                               "market (same work; ISBN checked on the retailer page); asking prices, dated",
                           "foreign_offers": "used only when no local offer exists; converted at the dated ECB reference rate; flagged",
                           "used_value": "requires an authorised used-price source; none configured -> null, excluded, queued",
                           "appraisal": f"claimant edition/signed statements, spine edition cues, first published before 1900, or "
                                        f"replacement above 250 {state.get('currency')} -> needs_appraisal, excluded from totals",
                           "totals": "sum of rows with a verified value; appraisal rows and rows without a value are listed in "
                                     "excluded_from_totals"},
        "costs": costs.sweep_cost(store.sweep_dir(state["id"]), state.get("live")),
        "spoken_summary": state.get("spoken_summary"),
        "provider_summary": {k: sum((f.get("reader_cache") or []).count(k) for f in state["frames"])
                             for k in ("hit", "fresh", "refresh", "fixture")},
        "stage_latency_s": state["timings"].get("stages", {}),
        "timing": {"finish_requested_at": state["timings"].get("finish_requested_at"),
                   "finish_to_packet_s": state["timings"].get("finish_to_packet_s")},
    }


def _e(v) -> str:
    return "—" if v is None else html.escape(str(v))


def render_html(packet: dict) -> str:
    s, t = packet["sweep"], packet["totals"]
    banner = (f'<p class="fixture">{_e(packet["label"])}</p>' if s["mode"] == "fixture" else "")
    rows = []
    for b in packet["books"]:
        obs = b.get("observed") or {}
        ident = b.get("identification") or {}
        frame = (f'<a href="{_e(b["frame_ref"])}">frame</a> box {_e(obs.get("box_2d"))}' if b.get("frame_ref") else "—")
        rows.append(f"<tr><td>{_e(b['id'])}</td><td>{_e(b.get('position'))}</td><td>{_e(b['status'])}</td>"
                    f"<td class='spine'>{_e(obs.get('visible_text'))}</td><td>{_e(b.get('title'))}</td><td>{_e(b.get('author'))}</td>"
                    f"<td>{_e(ident.get('score'))}</td><td>{frame}</td>"
                    f"<td>{_e((b.get('replacement_cost') or {}).get('amount'))}</td><td>{_e((b.get('used_value') or {}).get('amount'))}</td></tr>")
    review = "".join(f"<li>{_e(r['ref_id'])}: {_e(r['reason'])}</li>" for r in packet["review_queue"]) or "<li>none</li>"
    frames = "".join(f'<figure><a href="{_e(f["ref"])}"><img src="{_e(f["ref"])}" alt="evidence frame {_e(f["id"])}"></a>'
                     f'<figcaption>{_e(f["id"])} · {_e(f["received_at"])} · {_e(f["source"])}</figcaption></figure>'
                     for f in packet["frames"])
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Claim report {_e(s['id'])}</title>
<style>body{{font:15px/1.45 system-ui,sans-serif;margin:16px;color:#1d2125;background:#fff}}table{{border-collapse:collapse;width:100%;font-size:13px}}
td,th{{border:1px solid #d0d5da;padding:4px 6px;vertical-align:top;text-align:left}}th{{background:#f1f3f5}}
.fixture{{background:#fff3cd;border:1px solid #e0b100;padding:8px;font-weight:600}}.spine{{font-family:ui-monospace,monospace}}
figure{{display:inline-block;margin:8px}}img{{max-width:320px;border:1px solid #ccc}}.wrap{{overflow-x:auto}}</style></head><body>
<h1>Home library claim report</h1>{banner}
<p>Sweep <b>{_e(s['id'])}</b> · captured {_e(s['captured_at'])} · {_e(s['country'])} / {_e(s['currency'])} · duration {_e(s['duration_s'])} s</p>
<p>This report is generated from <code>claim_packet.json</code> in the same folder. Values shown as — have no supporting evidence and are excluded from totals.</p>
<h2>Totals</h2><table><tr><th>Books</th><th>Identified</th><th>Unidentified</th><th>Replacement cost</th><th>Used value</th><th>Excluded rows</th></tr>
<tr><td>{t['book_count']}</td><td>{t['books_identified']}</td><td>{t['books_unidentified']}</td><td>{_e(t['books_replacement_cost'])}</td>
<td>{_e(t['books_used_value'])}</td><td>{len(t['excluded_from_totals'])}</td></tr></table>
<h2>Books</h2><div class="wrap"><table><tr><th>ID</th><th>Pos.</th><th>Status</th><th>Spine text (verbatim)</th><th>Catalogue title</th>
<th>Author</th><th>Match score</th><th>Evidence</th><th>Replacement</th><th>Used</th></tr>{''.join(rows)}</table></div>
<h2>Review queue</h2><ul>{review}</ul><h2>Evidence frames</h2>{frames}</body></html>"""


def write(state: dict, out_dir: Path | None = None, zip_path: Path | None = None, *, extra: dict | None = None) -> dict:
    """Write claim_packet.json, report.html and frames/ into out_dir (default: the sweep's packet/)
    and a zip. Replays pass their own out_dir so the original packet is never overwritten."""
    d = store.sweep_dir(state["id"])
    out = out_dir or d / "packet"
    if out.exists():
        shutil.rmtree(out)
    (out / "frames").mkdir(parents=True)
    packet = build(state)
    if extra:
        packet.update(extra)
    for f in packet["frames"]:
        shutil.copy2(d / "frames" / f"{f['id']}.jpg", out / "frames" / f"{f['id']}.jpg")
    (out / "claim_packet.json").write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")
    crops_src = (d / "stages" / "crops")
    for b in packet["books"]:
        ref = (b.get("observed") or {}).get("crop_ref")
        if ref and (crops_src / ref.split("crops/", 1)[-1]).exists():
            dst = out / ref
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(crops_src / ref.split("crops/", 1)[-1], dst)
    (out / "report.html").write_text(report.render(json.loads((out / "claim_packet.json").read_text(encoding="utf-8"))), encoding="utf-8")
    zpath = zip_path or d / "packet.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, Path(state["id"]) / p.relative_to(out))
    return packet
