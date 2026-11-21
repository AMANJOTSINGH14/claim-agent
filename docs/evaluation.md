# Evaluation: ground truth and scoring

Ground truth is collected by hand, kept in `private/ground_truth/` (git-ignored), and read **only** by
`app/evaluate.py`. No runtime module reads it (checked by `tests/test_evaluate.py::test_runtime_never_reads_ground_truth`).

## 1. Create the sheets

```
python scripts/init_ground_truth.py          # copies evaluation/templates/*.csv -> private/ground_truth/ (never overwrites)
```

Open them in Excel, Numbers or a text editor. Save as CSV (UTF-8). One row per thing. Leave unknown cells empty.

## 2. What goes where

Name every shelf with a **unit** (bookcase) and a **shelf** (row, counted from the top: S1, S2, …). Count **position**
from the left (1, 2, …). For a stack of lying books, use one shelf name for the stack and count from the top.

| File | One row per | Columns you fill |
| --- | --- | --- |
| `books.csv` | every physical book, including illegible ones | `unit, shelf, position, spine_title` (as printed, or empty if you cannot read it), `spine_author`, `legible` = yes/no (could a person read the title from where the camera stood?), `orientation` = upright/lying, `notes` |
| `spines.csv` | 20 sampled books (or every book if fewer) | `unit, shelf, position, title, height_mm, thickness_mm`. Ruler: height = spine top to bottom; thickness = spine width at the middle |
| `prices.csv` | 15 sampled books (or every priced book if fewer) | `new_amount, new_currency, new_url, new_date` = the lowest **new** price you found yourself for the same work in your country (open the listing; record the date). `new_source_type` = retail/marketplace. Used columns are optional |
| `items.csv` | every non-book item in the room | `category` must be one of: shelving, furniture, appliance, lamp, portrait, framed_art, rug, electronics, decor, other. decor = objects kept for display (vases, clocks, plants, ornaments); everyday things (cups, bottles, toiletries, food, bags, an umbrella, a closed wallet, …) = other. Fixed light fittings and smoke detectors are part of the building; the measuring card and wall pages are not items. `description` = a few words (e.g. "black floor lamp"). List everything you see, not only what the app is likely to find. Installed doors and windows are part of the building, not contents (an assumption: the brief asks for contents) |
| `room.csv` | one value per key | tape: `floor_length_m`, `floor_width_m`, `ceiling_height_m`. For an L-shaped room also fill `floor_area_m2` and `perimeter_m` |

Do not look at the app's output while you fill these in. Pick the 20 spine and 15 price samples **before** the
sweep (for example every third book), not after seeing which ones the app got right.

### How to measure (you only measure and type; the scorer calculates the areas)

| What | Tool | How |
| --- | --- | --- |
| Card square | ruler, mm | Measure across **5 squares in a row** and divide by 5 (e.g. 150 mm / 5 = 30.0 mm). Type it in the app's **Measured card square (mm)** box. |
| Books | your eyes | Shelf by shelf, top shelf first, left to right. Write the title exactly as printed on the spine. If the spine is blank or you could not read it from where the phone will be, leave `spine_title` empty and set `legible` = no. The book still counts. |
| Spine height | ruler, mm | From the top of the spine to the bottom. |
| Spine thickness | ruler, mm | Across the spine at its middle, from the front cover to the back cover. |
| New price | browser | **Answer sheet only, by hand, never during the claim:** the app never asks the claimant to scan a barcode, type an ISBN or take a book off the shelf (brief, "Do not"). For your hand-check, look up your own copy (its ISBN is printed on the back cover) in the one shop the app uses for your market (US: Barnes & Noble; UK: Bookshop.org UK). Use a **new** copy in the same format as yours (paperback or hardback). Copy the lowest price, the page link and today's date. If no new copy is on sale, leave the price empty and explain in `notes`. |
| Items | your eyes | Every non-book thing in the room, one row each, with a category from the list above. |
| Room | tape, m | `floor_length_m`: along the floor at the bottom of one wall, from corner to corner. `floor_width_m`: the same along the wall next to it. `ceiling_height_m`: from the floor to the ceiling, in a corner. If furniture is in the way, measure higher up the wall, keeping the tape level. |

**Fewer books than the official minimum** (60 books, two shelving units, 8 non-book items): run it anyway. Measure
the spine of **every** book if you have fewer than 20, and price **every** book if you have fewer than 15. The
scores use your actual numbers, and the results state which minimums were not met.

## 3. Score

```
python -m app.evaluate <sweep_id> --truth private/ground_truth --label official
```

Writes `evaluation/results/<sweep_id>_official/results.json` and `results.md`. A replay is scored with
`--packet data/sweeps/<id>/replays/<replay_id>/packet/claim_packet.json --label replay-<replay_id>`, into a separate
folder; the original scores are never overwritten by a replay.

## 4. How matching and the pass bars work

- **Matching by shelf and position.** Each predicted shelf row (`region-N/row-M`, left to right) is aligned *in order*
  to one ground-truth shelf with Needleman–Wunsch (match +2, mismatch −1, gap −2.5). No reordering is allowed, so if
  two adjacent titles are swapped, both positions score wrong (tested). A missing book is a gap; it does not shift
  the rest of the shelf. Predicted rows that pair with no truth shelf are reported as extra books.
- **1. Count:** |predicted − true| / true ≤ 5%. Predicted = every physical book in the packet, including books the
  claimant excluded.
- **2. Identification:** denominator = spines marked `legible = yes`. Correct = the book at that position has a
  catalogue title that matches the printed title (≥ 0.8 similarity, articles ignored). **Confidently wrong** = status
  `identified` (spine text independently verified by a second model AND Open Library match ≥ 0.86) with the wrong
  title. `unidentified` books are not confident; they count as not identified. Pass: ≥ 70% correct and ≤ 3%
  confidently wrong.
- **3. Dimensions:** per-book height and thickness error. A book passes when both are within 15%. A missing
  measurement fails. The bar is read as **every** sampled spine within 15%. The share is reported as well.
- **4. Prices:** predicted replacement cost (lowest verified new offer) vs your new price, same currency. A missing
  quote fails and is counted in coverage. The bar is read as every sampled book within 25%, with the share reported.
- **5. Items:** each truth item is paired with the best unused predicted item (same category first, then description
  similarity). It passes only with the correct category. Extra predicted items are reported.
- **6/7. Room:** floor area vs length × width (or your `floor_area_m2`); wall area vs perimeter × ceiling height
  (openings are not subtracted on either side). A withheld value fails, and the reason is shown.
- **Height only:** if only `ceiling_height_m` is filled in (no floor lengths), metrics 6 and 7 have no ground truth and
  say so, and the results show the predicted ceiling height against the tape beside the pass bars (not a pass bar).
- **Walls shown, no floor:** with `walls_shown_width_m` (tape: the total width of the walls shown whole) and
  `ceiling_height_m` but no floor lengths, metric 7 compares the area of those walls (width × height each, from the
  packet's `walls_shown_area_m2`) and its name says "walls shown only". This is narrower than the brief's room wall area.
- **8. Time:** `timing.finish_to_packet_s` in the packet must be under 300 s.

For a smaller rehearsal, the actual denominators are used and shown. Label it `--label rehearsal`.
