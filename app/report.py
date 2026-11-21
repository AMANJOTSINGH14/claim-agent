"""Human-readable report rendered ONLY from claim_packet.json (Step 7.1). All links are relative to the packet."""
from __future__ import annotations

import html

CSS = """
:root{--bg:#fff;--fg:#1d2125;--mut:#5f6b76;--line:#d8dde2;--card:#f7f8fa;--ok:#2e7d32;--warn:#b26a00;--bad:#c62828;--fix:#fff3cd}
@media (prefers-color-scheme:dark){:root{--bg:#111417;--fg:#e6e9ec;--mut:#9aa5b1;--line:#2e353d;--card:#1b1f24;--ok:#66bb6a;--warn:#ffb74d;--bad:#ef5350;--fix:#4a3b00}}
*{box-sizing:border-box}body{margin:0 auto;padding:16px;font:15px/1.45 system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:1100px;overflow-wrap:anywhere}
img{max-width:100%;height:auto}
h1{font-size:1.4rem;margin:.2em 0}h2{font-size:1.1rem;margin:1.4em 0 .5em;border-bottom:1px solid var(--line);padding-bottom:4px}
.mut{color:var(--mut);font-size:.9em}.fixture{background:var(--fix);border:1px solid var(--warn);padding:8px;border-radius:6px;font-weight:600}
.kpis{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(150px,46%),1fr));gap:8px}.kpi{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 12px;min-width:0}
.kpi b{display:block;font-size:1.2em}.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(300px,100%),1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;overflow-wrap:anywhere}
.card img.crop{max-height:120px;max-width:45%;object-fit:contain;border:1px solid var(--line);float:right;margin:0 0 6px 8px}
.st{font-size:.75em;font-weight:700;border-radius:4px;padding:1px 6px;border:1px solid}.identified,.range,.priced{color:var(--ok)}
.unidentified{color:var(--warn)}.needs_appraisal{color:var(--bad)}.spine{font-family:ui-monospace,monospace;font-size:.88em}
table{border-collapse:collapse;width:100%;font-size:.9em}td,th{border:1px solid var(--line);padding:4px 6px;text-align:left;vertical-align:top;overflow-wrap:anywhere}
.wrap{overflow-x:auto}figure{display:inline-block;margin:6px}figure img{max-width:260px;border:1px solid var(--line)}
"""


def e(v) -> str:
    return "—" if v is None or v == "" else html.escape(str(v))


def money(obj, key="amount", cur=None) -> str:
    if not obj or obj.get(key) is None:
        return "—"
    return f"{e(obj[key])} {e(obj.get('currency') or cur or '')}"


def link(url, text) -> str:
    return f'<a href="{e(url)}">{e(text)}</a>' if url else e(text)


def book_card(b: dict, cur: str) -> str:
    o = b.get("observed") or {}
    ident = b.get("identification") or {}
    rc, meas = b.get("replacement_cost"), b.get("measurement") or {}
    price = ("<b>" + money(rc) + "</b> · " + link(rc.get("url"), rc.get("source")) + f" · {e((rc.get('retrieved_at') or '')[:10])}"
             + (f" · converted from {money(rc.get('original'))} at {e((rc.get('fx') or {}).get('rate'))} ({e((rc.get('fx') or {}).get('rate_date'))}, ECB)" if rc and rc.get("converted") else "")
             + f"<br><span class=mut>{e(rc.get('match_basis'))}; {e(rc.get('price_type'))}</span>") if rc else \
        f"— <span class=mut>({e((b.get('pricing') or {}).get('status', 'not priced'))})</span>"
    size = (f"{e(b.get('spine_height_cm'))} × {e(b.get('spine_thickness_cm'))} cm <span class=mut>({e(meas.get('basis'))}; {e(meas.get('scale_basis'))})</span>"
            if b.get("spine_height_cm") is not None else f"— <span class=mut>({e(meas.get('withheld'))})</span>")
    seen = ", ".join(link(f"frames/{s['frame_id']}.jpg", s["frame_id"]) for s in b.get("sightings") or [])
    verif = o.get("verification")
    vtxt = ("confirmed by an independent crop reading" if isinstance(verif, dict) and verif.get("verified") else
            f"NOT confirmed (crop reader saw {e(verif.get('verifier_text'))})" if isinstance(verif, dict) else e(verif))
    stmts = "".join(f"<br>Claimant said: “{e(s.get('said'))}” ({e(s.get('kind'))})" for s in b.get("claimant_statements") or [])
    flags = "".join(f"<br><span class=mut>⚑ {e(f)}</span>" for f in b.get("flags") or [])
    excl = f"<br><b>Excluded by claimant</b>: “{e(b['excluded'].get('said'))}”" if b.get("excluded") else ""
    return f"""<div class=card id="{e(b['id'])}"><img class=crop src="{e(o.get('crop_ref'))}" alt="spine crop {e(b['id'])}">
<b>{e(b['id'])}</b> <span class="st {e(b['status'])}">{e(b['status'])}</span> <span class=mut>{e(b.get('shelf'))} #{e(b.get('position'))}</span>
<br>Spine (verbatim): <span class=spine>{e(o.get('visible_text'))}</span><br><span class=mut>{e(o.get('legibility'))} · {e(o.get('pose'))} · {vtxt}</span>
<br>Catalogue: <b>{e(b.get('title'))}</b> {('by ' + e(b.get('author'))) if b.get('author') else ''} <span class=mut>(Open Library {link('https://openlibrary.org' + ident['work_key'] if ident.get('work_key') else None, ident.get('work_key'))}, score {e(b.get('id_confidence'))}; edition {e(b.get('edition'))}; ISBN {e(b.get('isbn'))})</span>
<br>Size: {size}<br>Replacement: {price}<br>Used value: — <span class=mut>{e((b.get('pricing') or {}).get('used_value_status'))}</span>
<br>Seen in: {seen}{stmts}{flags}{excl}{('<br><span class=mut>Review: ' + e(b.get('review_reason')) + '</span>') if b.get('review_reason') else ''}</div>"""


def render(p: dict) -> str:
    s, t, r, cur = p["sweep"], p["totals"], p.get("room") or {}, p["sweep"].get("currency") or ""
    banner = f"<p class=fixture>{e(p['label'])}</p>" if s.get("mode") == "fixture" else ""
    if p.get("replay"):
        banner += f"<p class=fixture>REPLAY {e(p['replay']['replay_id'])} of {e(p['replay']['of_sweep'])}: not the original packet</p>"
    k = lambda label, v: f"<div class=kpi><span class=mut>{label}</span><b>{v}</b></div>"
    kpis = "".join([k("Books (claimed)", e(t["book_count"])), k("Identified", e(t["books_identified"])),
                    k("Unidentified", e(t["books_unidentified"])), k("Needs appraisal", e(t.get("books_needs_appraisal"))),
                    k("Books replacement", f"{e(t['books_replacement_cost'])} {cur}"), k("Books used value", f"{e(t['books_used_value'])} {cur}"),
                    k("Items (low–high)", f"{e(t['items_replacement_cost_low'])}–{e(t['items_replacement_cost_high'])} {cur}" if t['items_replacement_cost_low'] else "—"),
                    k("Shelf run", f"{e(t.get('shelf_run_m'))} m"), k("Floor area", f"{e(r.get('floor_area_m2'))} m² / {e(r.get('floor_area_ft2'))} ft²")])
    # exactly the brief's room fields (output contract), m² and ft² where the brief asks for both
    def area(m2, ft2):
        return f"{e(m2)} m² / {e(ft2)} ft²" if m2 is not None else "—"
    wall = area(r.get("wall_area_m2"), r.get("wall_area_ft2"))
    if r.get("wall_area_m2") is None and r.get("walls_shown_area_m2") is not None:
        wall = f"{area(r['walls_shown_area_m2'], r.get('walls_shown_area_ft2'))} <span class=mut>(walls shown)</span>"
    width = e(r.get("width_m")) + (f" <span class=mut>({e(r['width_basis'])})</span>" if r.get("width_basis") else "")
    floor_width = e(r.get("floor_width_m"))
    if r.get("floor_width_photo"):
        frame = r["floor_width_photo"]
        floor_width += f" <span class=mut>({link(f'frames/{frame}.jpg', frame)})</span>"
    room_rows = "".join(f"<tr><td>{e(a)}</td><td>{v}</td></tr>" for a, v in [
        ("Room length (m)", e(r.get("length_m"))), ("Room width (m)", width), ("Ceiling height (m)", e(r.get("height_m"))),
        ("Floor width at the wall (m)", floor_width),
        ("Floor area (m² / ft²)", area(r.get("floor_area_m2"), r.get("floor_area_ft2"))), ("Wall area (m² / ft²)", wall),
        ("Shelved wall area (m²)", e(r.get("shelved_wall_area_m2"))), ("Scale method", e(r.get("scale_method"))),
        ("Confidence", e(r.get("confidence")))])
    withheld = "".join(f"<li>{e(w)}</li>" for w in r.get("withheld") or [])
    wall_sizes = "".join(f"<li>{link(f'frames/{w.get('photo')}.jpg', w.get('photo'))} · "
                         f"{e(w.get('width_m'))} m wide × {e(w.get('height_m'))} m high · "
                         f"{e(w.get('area_m2'))} m²</li>" for w in r.get("walls_shown") or [])
    books = "".join(book_card(b, cur) for b in sorted(p["books"], key=lambda b: (str(b.get("shelf")), b.get("position") or 0)))
    items = "".join(f"<tr><td>{e(i['id'])}</td><td><span class='st {e(i['status'])}'>{e(i['status'])}</span></td><td>{e(i['category'])}</td>"
                    f"<td>{e(i['description'])}<br><span class=mut>brand/model: {e(i.get('brand_model'))}; material: {e(i.get('material'))}; "
                    f"art: {e(i.get('art_status'))}</span></td><td>{e((i.get('dimensions_cm') or {}).get('w'))} × {e((i.get('dimensions_cm') or {}).get('h'))} cm"
                    f"<br><span class=mut>{e(i.get('dimensions_basis'))}</span></td><td>"
                    + ("".join(f"{e(ev['end'])}: {link(ev['url'], ev['amount'] + ' ' + cur)} <span class=mut>{e(ev['name'])}, {e((ev.get('retrieved_at') or '')[:10])}</span><br>"
                               for ev in (i.get('replacement_cost') or {}).get('evidence', [])) or f"— <span class=mut>{e(i.get('pricing_note'))}</span>")
                    + f"</td><td>{link('frames/' + i['frame_ref'].split('/')[-1], i['frame_ref'].split('/')[-1]) if i.get('frame_ref') else '—'}</td></tr>"
                    for i in p.get("items") or [])
    review = "".join(f"<li>{link('#' + q['ref_id'], q['ref_id'])}: {e(q['reason'])}</li>" for q in p["review_queue"]) or "<li>none</li>"
    stm = "".join(f"<li>{e(x.get('id'))} [{e(x.get('kind'))}, {e(x.get('via'))}]: “{e(x.get('said'))}”</li>" for x in p.get("claimant_statements") or []) or "<li>none</li>"
    cost = p.get("costs") or {}
    frames = "".join(f'<figure><a href="{e(f["ref"])}"><img src="{e(f["ref"])}" loading=lazy alt="photo {e(f["id"])}"></a>'
                     f'<figcaption class=mut>{e(f["id"])} · {e(f["received_at"])} · {e(f["source"])}</figcaption></figure>' for f in p["frames"])
    meas = p.get("measurement") or {}
    return f"""<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Claim report {e(s['id'])}</title><style>{CSS}</style></head><body>
<h1>Home library claim report</h1>{banner}
<p class=mut>Sweep <b>{e(s['id'])}</b> · captured {e(s['captured_at'])} · {e(s['country'])} / {e(s['currency'])} · walk {e(s['duration_s'])} s ·
packet ready {e((p.get('timing') or {}).get('finish_to_packet_s'))} s after Finish · device {e((s.get('device') or '')[:60])}</p>
<p class=mut>Generated from <code>claim_packet.json</code> in this folder. “—” means no supporting evidence: such values are excluded from
totals and listed in the review queue. Prices are dated asking prices for equivalent new copies, not the claimant's exact copies.</p>
<div class=kpis>{kpis}</div>
<h2>Room</h2><div class=wrap><table>{room_rows}</table></div>
{('<h3>Measured walls</h3><ul>' + wall_sizes + '</ul>') if wall_sizes else ''}
{('<ul class=mut>' + withheld + '</ul>') if withheld else ''}
<h2>Books ({len(p['books'])} physical, incl. excluded)</h2><p class=mut>Measurement coverage: {e((meas.get('coverage') or {}).get('measured'))} of {e((meas.get('coverage') or {}).get('books'))} books measured; scale card square {e(meas.get('scale_card_square_mm')) if meas.get('scale_card_square_mm') else 'not entered (nominal 30 mm)'}.</p>
<div class=cards>{books}</div>
<h2>Other items</h2><div class=wrap><table><tr><th>ID</th><th>Status</th><th>Category</th><th>Description</th><th>Size</th><th>Replacement range (evidence)</th><th>Photo</th></tr>{items}</table></div>
<h2>Review queue</h2><ul>{review}</ul><h2>Claimant statements (verbatim)</h2><ul>{stm}</ul>
<h2>Cost and timing</h2><p>Actual charge: {e(cost.get('actual_charge'))}. Paid-equivalent estimate: USD {e(cost.get('paid_equivalent_usd'))}
<span class=mut>(prices as of {e(cost.get('prices_as_of'))}; unknown: {e(', '.join(cost.get('unknown_price_models') or []) or 'none')})</span></p>
<p class=mut>Stage latency (s): {e(p.get('stage_latency_s'))}</p>
<h2>Evidence photos</h2>{frames}</body></html>"""
