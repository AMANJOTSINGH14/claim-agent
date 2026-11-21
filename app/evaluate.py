"""Score one sweep against the operator's independent ground truth (Step 7.2 / 8.3). Ground truth is read ONLY here,
never by the app's inference.

  python -m app.evaluate <sweep_id> --truth private/ground_truth [--packet path/to/claim_packet.json] [--label official]

Ground-truth CSVs (templates in evaluation/templates/, guide in docs/evaluation.md):
  books.csv   unit,shelf,position,spine_title,spine_author,legible,orientation,notes   (every physical book)
  spines.csv  unit,shelf,position,title,height_mm,thickness_mm                       (20 ruler-measured spines)
  prices.csv  unit,shelf,position,title,market,new_amount,new_currency,new_url,new_date,new_source_type,
              used_amount,used_currency,used_url,used_date,used_condition,notes      (15 hand-checked books)
  items.csv   item,category,description,brand_model,notes                             (every non-book item)
  room.csv    key,value,notes  keys: floor_length_m, floor_width_m, ceiling_height_m, [floor_area_m2],
              [perimeter_m], [wall_area_m2]
Matching: each predicted shelf row is aligned IN ORDER to a ground-truth shelf (no reordering; a swap of two
adjacent titles therefore scores both wrong); rows and shelves are paired by best alignment score.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import time
from decimal import Decimal
from pathlib import Path

MATCH, MISMATCH, GAP = 2.0, -1.0, -2.5
TITLE_OK = 0.8
TARGETS = {"count": 0.05, "id_correct": 0.70, "id_confidently_wrong": 0.03, "dims": 0.15, "prices": 0.25,
           "items": 0.80, "floor": 0.10, "wall": 0.15, "packet_s": 300}


def norm(t: str | None) -> str:
    t = re.sub(r"[^a-z0-9 ]+", " ", (t or "").lower())
    return re.sub(r"\s+", " ", re.sub(r"^(the|a|an) ", "", t.strip())).strip()


ITEM_STOP = {"the", "and", "with", "its", "for", "black", "white", "brown", "red", "blue", "green", "grey", "gray",
             "orange", "yellow", "pink", "small", "large", "big", "closed", "open", "plastic", "metal", "wooden", "standing"}


def item_similarity(a: str | None, b: str | None) -> float:
    """Share of the shorter description's content words found in the other ('phone' matches 'smartphone';
    colours and sizes are ignored, so 'chair' matches 'black folding chair'). 0 when nothing is shared."""
    def words(s):                        # the thing itself: notes in brackets and "in its box"-type phrases dropped
        s = re.split(r"\b(?:in|on|inside|under|with|for)\b", re.sub(r"\([^)]*\)", " ", (s or "").lower()))[0]
        return {w[:-1] if w.endswith("s") and len(w) > 4 else w
                for w in re.findall(r"[a-z]+", s) if len(w) > 2 and w not in ITEM_STOP}
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return 0.0
    # a word inside a longer one counts only from 5 letters ('phone' in 'smartphone'); official run 2026-11-20: 'face'
    # inside 'surface' paired the face wash with a "white surface"
    hit = lambda w, other: any(w == o or (min(len(w), len(o)) >= 5 and (w in o or o in w)) for o in other)
    small, big = (wa, wb) if len(wa) <= len(wb) else (wb, wa)
    return sum(hit(w, big) for w in small) / len(small)


def main_title(t: str | None) -> str:
    """The title without its subtitle (after a colon) or notes in brackets: 'With: Reimagining ...' -> 'with'."""
    return norm(re.sub(r"\([^)]*\)", " ", t or "").split(":")[0])


def same_title(a: str | None, b: str | None) -> bool:
    a0, b0 = norm(a), norm(b)
    if not a0 or not b0:
        return False
    if a0 == b0 or (len(a0) > 4 and len(b0) > 4 and (a0 in b0 or b0 in a0)) or difflib.SequenceMatcher(None, a0, b0).ratio() >= TITLE_OK:
        return True
    ma, mb = main_title(a), main_title(b)     # a catalogue title often omits the subtitle the claimant wrote down
    return bool(ma) and ma == mb


def pred_text(b: dict) -> str:
    """What the prediction claims the book is: the catalogue title, else what the spine showed (for alignment only)."""
    return b.get("title") or (b.get("observed") or {}).get("title_text") or (b.get("observed") or {}).get("visible_text") or ""


def align(pred: list[dict], truth: list[dict]) -> tuple[float, list[tuple[int | None, int | None]]]:
    """Needleman-Wunsch in order. Returns score and pairs (pred index, truth index); None = gap."""
    n, m = len(pred), len(truth)
    S = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        S[i][0] = i * GAP
    for j in range(1, m + 1):
        S[0][j] = j * GAP
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sc = MATCH if same_title(pred_text(pred[i - 1]), truth[j - 1]["spine_title"]) else MISMATCH
            S[i][j] = max(S[i - 1][j - 1] + sc, S[i - 1][j] + GAP, S[i][j - 1] + GAP)
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sc = MATCH if same_title(pred_text(pred[i - 1]), truth[j - 1]["spine_title"]) else MISMATCH
            if abs(S[i][j] - (S[i - 1][j - 1] + sc)) < 1e-9:
                pairs.append((i - 1, j - 1)); i -= 1; j -= 1; continue
        if i > 0 and abs(S[i][j] - (S[i - 1][j] + GAP)) < 1e-9:
            pairs.append((i - 1, None)); i -= 1; continue
        pairs.append((None, j - 1)); j -= 1
    return S[n][m], pairs[::-1]


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]


def metric(name, num, den, observed, target, passed, **extra):
    return {"metric": name, "numerator": num, "denominator": den, "observed": observed, "target": target,
            "pass": passed, **extra}


def score(p: dict, truth_dir: Path, price_sheet: Path | None = None) -> dict:
    tb = read_csv(truth_dir / "books.csv")
    for r in tb:
        r["position"] = int(r["position"])
        r["legible"] = r.get("legible", "").lower() in ("y", "yes", "true", "1")
    shelves: dict[tuple, list[dict]] = {}
    for r in sorted(tb, key=lambda r: (r["unit"], r["shelf"], r["position"])):
        shelves.setdefault((r["unit"], r["shelf"]), []).append(r)
    rows: dict[str, list[dict]] = {}
    for b in sorted(p["books"], key=lambda b: (b.get("shelf") or "", b.get("position") or 0)):
        rows.setdefault(b.get("shelf") or "unknown", []).append(b)
    # A row's left-to-right order depends on how the phone was turned (practice run 2026-11-20: the phone held the
    # other way round listed the shelf right to left, and in-order pairing scored 0/8). Pair each row in the
    # direction that aligns better with the hand-read shelves; the reversal is reported.
    reversed_rows = []
    for r in rows:
        fwd = max((align(rows[r], shelf)[0] for shelf in shelves.values()), default=0)
        back = max((align(rows[r][::-1], shelf)[0] for shelf in shelves.values()), default=0)
        if back > fwd:
            rows[r] = rows[r][::-1]
            reversed_rows.append(r)
    # pair predicted rows with truth shelves by best alignment score (greedy, one-to-one)
    cands = sorted(((align(rows[r], shelves[s])[0], r, s) for r in rows for s in shelves), reverse=True)
    pairing, used_r, used_s = {}, set(), set()
    for sc, r, s in cands:
        if r not in used_r and s not in used_s and sc > len(shelves[s]) * GAP:
            pairing[s] = r; used_r.add(r); used_s.add(s)
    at: dict[tuple, dict | None] = {}                      # (unit, shelf, position) -> predicted book or None
    extras = [b for r in rows if r not in used_r for b in rows[r]]
    for s, rows_in in shelves.items():
        if s not in pairing:
            for t in rows_in:
                at[(s[0], s[1], t["position"])] = None
            continue
        _, pairs = align(rows[pairing[s]], rows_in)
        for pi, ti in pairs:
            if ti is not None:
                at[(s[0], s[1], rows_in[ti]["position"])] = rows[pairing[s]][pi] if pi is not None else None
            elif pi is not None:
                extras.append(rows[pairing[s]][pi])
    out = {"metrics": [], "pairing": {f"{u}/{sh}": r for (u, sh), r in pairing.items()}, "unpaired_predicted_rows": sorted(used_r ^ set(rows)),
           "rows_paired_in_reverse": reversed_rows}

    # 1 count
    n_true, n_pred = len(tb), len(p["books"])
    err = abs(n_pred - n_true) / n_true if n_true else None
    out["metrics"].append(metric("1. physical book count within 5%", n_pred, n_true, round(err, 4) if err is not None else None,
                                 "<= 0.05", None if not n_true else err <= TARGETS["count"], note="predicted physical books incl. claimant-excluded"))
    # 2 identification
    legible = [t for t in tb if t["legible"]]
    correct = wrong_conf = 0
    rows_2 = []
    for t in legible:
        b = at.get((t["unit"], t["shelf"], t["position"]))
        ok = bool(b and b.get("status") in ("identified", "needs_appraisal") and b.get("title") and same_title(b["title"], t["spine_title"]))
        conf_wrong = bool(b and b.get("status") == "identified" and b.get("title") and not ok)
        correct += ok; wrong_conf += conf_wrong
        rows_2.append({"truth": f"{t['unit']}/{t['shelf']}/{t['position']}", "truth_title": t["spine_title"],
                       "predicted": b["id"] if b else None, "predicted_title": b.get("title") if b else None,
                       "result": "correct" if ok else ("CONFIDENTLY WRONG" if conf_wrong else "not identified / missing")})
    d = len(legible)
    out["metrics"].append(metric("2. identification: >=70% of human-legible spines correct, <=3% confidently wrong",
                                 correct, d, {"correct": round(correct / d, 4) if d else None, "confidently_wrong": round(wrong_conf / d, 4) if d else None,
                                              "confidently_wrong_count": wrong_conf},
                                 ">= 0.70 and <= 0.03", None if not d else (correct / d >= TARGETS["id_correct"] and wrong_conf / d <= TARGETS["id_confidently_wrong"]),
                                 confidence_policy="confident = status identified (independently verified spine text + Open Library match >= 0.86); "
                                                   "denominator = spines the operator marked human-legible", rows=rows_2,
                                 exclusions=f"{len(tb) - d} not human-legible"))
    # 3 dimensions
    rows_3, ok3 = [], 0
    for t in read_csv(truth_dir / "spines.csv"):
        b = at.get((t["unit"], t["shelf"], int(t["position"])))
        h, w = (b or {}).get("spine_height_cm"), (b or {}).get("spine_thickness_cm")
        eh = abs(h * 10 - float(t["height_mm"])) / float(t["height_mm"]) if h is not None else None
        ew = abs(w * 10 - float(t["thickness_mm"])) / float(t["thickness_mm"]) if w is not None else None
        good = eh is not None and ew is not None and eh <= TARGETS["dims"] and ew <= TARGETS["dims"]
        ok3 += good
        rows_3.append({"truth": f"{t['unit']}/{t['shelf']}/{t['position']}", "title": t["title"], "predicted": b["id"] if b else None,
                       "height_mm": [t["height_mm"], h * 10 if h is not None else None], "height_err": round(eh, 3) if eh is not None else None,
                       "thickness_mm": [t["thickness_mm"], w * 10 if w is not None else None], "thickness_err": round(ew, 3) if ew is not None else None,
                       "pass": good})
    out["metrics"].append(metric("3. spine height and thickness within 15%", ok3, len(rows_3), round(ok3 / len(rows_3), 4) if rows_3 else None,
                                 "within 15% on both, per book", None if not rows_3 else ok3 == len(rows_3), rows=rows_3,
                                 share_bar=True,
                                 note="a missing measurement counts as a fail"))
    # 4 prices (new vs new, same currency: comparable source type = retail asking price)
    rows_4, ok4 = [], 0
    for t in read_csv(price_sheet or truth_dir / "prices.csv"):
        if not t.get("new_amount"):
            continue
        b = at.get((t["unit"], t["shelf"], int(t["position"])))
        rc = (b or {}).get("replacement_cost") or {}
        pv = Decimal(rc["amount"]) if rc.get("amount") and rc.get("currency") == t["new_currency"] else None
        tv = Decimal(t["new_amount"]) if t.get("new_amount") else None
        reference_type = (t.get("new_source_type") or "").strip().lower()
        reference_ebay = reference_type in {"ebay", "marketplace", "marketplace asking price"} or "ebay." in (t.get("new_url") or "").lower()
        same_source_type = reference_ebay == (rc.get("source") == "eBay")
        e = abs(pv - tv) / tv if pv is not None and tv and same_source_type else None
        good = e is not None and e <= Decimal(str(TARGETS["prices"]))
        ok4 += good
        rows_4.append({"truth": f"{t['unit']}/{t['shelf']}/{t['position']}", "title": t["title"], "truth_new": f"{t['new_amount']} {t['new_currency']}",
                       "truth_url": t.get("new_url"), "truth_date": t.get("new_date"), "predicted": f"{rc.get('amount')} {rc.get('currency')}" if rc else None,
                       "predicted_url": rc.get("url"), "predicted_date": rc.get("retrieved_at"), "rel_error": round(float(e), 3) if e is not None else None,
                       "pass": good, "missing_quote": pv is None, "source_type_mismatch": bool(rc) and not same_source_type})
    out["metrics"].append(metric("4. book prices within 25% (new asking prices)", ok4, len(rows_4), round(ok4 / len(rows_4), 4) if rows_4 else None,
                                 "within 25% per hand-checked book", None if not rows_4 else ok4 == len(rows_4), rows=rows_4,
                                 share_bar=True,
                                 coverage=f"{sum(not r['missing_quote'] for r in rows_4)}/{len(rows_4)} with a predicted quote"))
    # 5 items
    ti = read_csv(truth_dir / "items.csv")
    from .vision.items import Category
    allowed = {c.value for c in Category}
    out["truth_warnings"] = [f"items.csv: category {t['category']!r} for {t['description']!r} is not one of {sorted(allowed)}"
                             for t in ti if t["category"] not in allowed]
    preds = list(p.get("items") or [])
    pairs = []                                   # one-to-one pairing, best evidence first
    for a, t in enumerate(ti):
        for b, i in enumerate(preds):
            s = item_similarity(t["description"], i["description"])
            same = i["category"] == t["category"]
            # a description match pairs any category; a shared category alone pairs only a specific category
            # ("other" is a catch-all: an umbrella and a wallet are both "other" but not the same thing)
            if s >= 0.5 or (same and t["category"] != "other"):
                tie = difflib.SequenceMatcher(None, norm(i["description"]), norm(t["description"])).ratio()
                pairs.append((s >= 0.5, s, same, tie, a, b))
    pairs.sort(reverse=True)
    match, used = {}, set()
    for by_text, s, same, _, a, b in pairs:
        if a not in match and b not in used:
            match[a] = (b, "description" if by_text else "category only (check by hand)", round(s, 2))
            used.add(b)
    ok5, rows_5 = 0, []
    for a, t in enumerate(ti):
        b, basis, s = match.get(a, (None, None, None))
        i = preds[b] if b is not None else None
        good = bool(i and i["category"] == t["category"])
        ok5 += good
        rows_5.append({"truth": t["description"], "truth_category": t["category"], "predicted": i["id"] if i else None,
                       "predicted_description": i["description"] if i else None,
                       "predicted_category": i["category"] if i else None, "match_basis": basis, "similarity": s, "pass": good,
                       "unmatched_same_category": None if i else [x["description"] for k, x in enumerate(preds)
                                                                  if k not in used and x["category"] == t["category"]]})
    out["metrics"].append(metric("5. >=80% of non-book items found with the correct category", ok5, len(ti), round(ok5 / len(ti), 4) if ti else None,
                                 ">= 0.80", None if not ti else ok5 / len(ti) >= TARGETS["items"], rows=rows_5,
                                 extra_predicted_items=len(preds) - len(used),
                                 note="paired by description; a shared category alone pairs only specific categories, never "
                                      "'other'; unpaired truth items list unpaired predictions of their category for a hand check"))
    # 6/7 room
    room = {r["key"]: r["value"] for r in read_csv(truth_dir / "room.csv")}
    f = lambda k: float(room[k]) if room.get(k) else None
    t_floor = f("floor_area_m2") or ((f("floor_length_m") or 0) * (f("floor_width_m") or 0) or None)
    per = f("perimeter_m") or (2 * (f("floor_length_m") + f("floor_width_m")) if f("floor_length_m") and f("floor_width_m") else None)
    t_wall = f("wall_area_m2") or (per * f("ceiling_height_m") if per and f("ceiling_height_m") else None)
    t_floor = round(t_floor, 3) if t_floor else None
    t_wall = round(t_wall, 3) if t_wall else None
    r = p.get("room") or {}
    wall_name, wall_pred = "7. wall area within 15%", r.get("wall_area_m2")
    if f("walls_shown_width_m") and f("ceiling_height_m") and not per:
        # the operator measured no floor: compare the walls shown (tape width x ceiling height), and say so
        t_wall = round(f("walls_shown_width_m") * f("ceiling_height_m"), 3)
        wall_name, wall_pred = "7. wall area within 15% (walls shown only; no floor measured)", r.get("walls_shown_area_m2")
    for name, tv, pv, tol in (("6. floor area within 10%", t_floor, r.get("floor_area_m2"), TARGETS["floor"]),
                              (wall_name, t_wall, wall_pred, TARGETS["wall"])):
        e = abs(pv - tv) / tv if pv is not None and tv else None
        out["metrics"].append(metric(name, pv, tv, round(e, 4) if e is not None else None, f"<= {tol}", None if not tv else (e is not None and e <= tol),
                                     note=None if pv is not None else f"withheld: {r.get('withheld')}"))
    # 8 time
    fp = (p.get("timing") or {}).get("finish_to_packet_s")
    out["metrics"].append(metric("8. complete packet under 5 minutes after Finish", fp, TARGETS["packet_s"], fp, "< 300 s", fp is not None and fp < TARGETS["packet_s"]))
    # not one of the eight pass bars: the room height alone (the operator may measure only that)
    th, ph = f("ceiling_height_m"), r.get("height_m")
    out["extras"] = {"ceiling_height": {"truth_m": th, "predicted_m": ph,
                                        "rel_error": round(abs(ph - th) / th, 4) if th and ph else None,
                                        "note": None if ph else "; ".join(r.get("withheld") or []) or "not measured"}}
    tf, pf = f("floor_width_m"), r.get("floor_width_m")
    out["extras"]["floor_width"] = {"truth_m": tf, "predicted_m": pf,
                                    "rel_error": round(abs(pf - tf) / tf, 4) if tf and pf else None}
    out["extra_predicted_books"] = [b["id"] for b in extras]
    out["sample_sizes"] = {"books": len(tb), "legible": len(legible), "spines_measured": len(rows_3), "prices_checked": len(rows_4), "items": len(ti)}
    return out


def to_markdown(res: dict) -> str:
    lines = [f"# Evaluation: {res['sweep_id']} ({res['label']})", "", f"Scored {res['scored_at']}. Sample sizes: {res['sample_sizes']}", "",
             "| Metric | Numerator | Denominator | Observed | Target | Pass |", "| --- | --- | --- | --- | --- | --- |"]
    for m in res["metrics"]:
        verdict = "no ground truth" if m["pass"] is None else ("PASS" if m["pass"] else "FAIL")
        if m.get("share_bar") and m["pass"] is not None:
            # The brief sets a per-book tolerance, not a required share of books: report the share, every miss listed below.
            verdict = f"{m['numerator']} of {m['denominator']} within tolerance ({m['numerator'] / m['denominator']:.0%})"
        lines.append(f"| {m['metric']} | {m['numerator']} | {m['denominator']} | {m['observed']} | {m['target']} | {verdict} |")
    ch = (res.get("extras") or {}).get("ceiling_height")
    if ch:
        lines += ["", f"Extra (not a pass bar): ceiling height {ch['predicted_m']} m vs tape {ch['truth_m']} m"
                      + (f", error {ch['rel_error']:.1%}" if ch["rel_error"] is not None else f" ({ch['note']})")]
    fw = (res.get("extras") or {}).get("floor_width")
    if fw and (fw["truth_m"] or fw["predicted_m"]):
        lines += [f"Extra (not a pass bar): floor width at the wall {fw['predicted_m']} m vs tape {fw['truth_m']} m"
                  + (f", error {fw['rel_error']:.1%}" if fw["rel_error"] is not None else "")]
    for m in res["metrics"]:
        if m.get("rows"):
            lines += ["", f"## {m['metric']}", "", "| " + " | ".join(m["rows"][0].keys()) + " |", "|" + " --- |" * len(m["rows"][0])]
            lines += ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in m["rows"]]
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_id")
    ap.add_argument("--truth", default="private/ground_truth")
    ap.add_argument("--price-sheet", type=Path, help="Alternative hand-checked price CSV; empty new_amount rows are pending.")
    ap.add_argument("--packet", help="default: the sweep's original packet (data/sweeps/<id>/packet/claim_packet.json)")
    ap.add_argument("--label", default="official")
    ap.add_argument("--out", default="evaluation/results")
    a = ap.parse_args(argv)
    from . import store
    pk = Path(a.packet) if a.packet else store.sweep_dir(a.sweep_id) / "packet" / "claim_packet.json"
    p = json.loads(pk.read_text(encoding="utf-8"))
    root = Path(__file__).resolve().parents[1]
    shown = pk.resolve().relative_to(root).as_posix() if pk.resolve().is_relative_to(root) else pk.name   # no local user paths
    res = {"sweep_id": a.sweep_id, "label": a.label, "packet": shown, "scored_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "price_sheet": a.price_sheet.name if a.price_sheet else "prices.csv", **score(p, Path(a.truth), a.price_sheet)}
    out = Path(a.out) / f"{a.sweep_id}_{a.label}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "results.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res).split("\n## ")[0])
    return res


if __name__ == "__main__":
    main()
