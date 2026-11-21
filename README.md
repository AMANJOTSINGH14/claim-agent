# Library Contents Claim Agent

**Test space:** the brief asks for at least 60 books on two shelving units. A library did not allow filming for
privacy reasons, so the demo uses 8 borrowed books with readable spines.

A policyholder walks through a home library once with their phone. While they talk,
a live voice agent guides the camera, takes corrections, and updates an on-screen
inventory. After the walk, the app produces an itemized, priced insurance claim packet:
`claim_packet.json` plus an HTML report, with evidence frames, measurements,
confidence, and a review queue.

## Recorded demo results

The original packet from the iPhone Safari run `sw-20261120-232219-4ca088` was scored against hand-collected
ground truth. The sweep covered 8 books on one shelving unit, one door wall, and 9 non-book items.

| Pass bar | Result |
| --- | --- |
| Book count within 5% | **8 / 8 — PASS** |
| Titles: ≥70% correct, ≤3% confidently wrong | **7 / 8 correct, 0 confidently wrong — PASS** |
| Spine height and thickness within 15% | **6 of 8 within tolerance** (two thicknesses off; see the failure log) |
| Prices within 25% (same source type) | **6 of 8 within tolerance** (two editions not determinable from the spine: blank, in review) |
| Non-book items, correct category | **8 / 9 — PASS** |
| Floor area within 10% | not measured (one wall photographed; needs two) |
| Total wall area within 15% | Total wall area unavailable. The door wall measured **2.31 vs 2.16 m² (+7.1%)**. |
| Packet under 5 minutes after Finish | **84.8 s — PASS** |

The iPhone screen recording is silent. The operator heard the agent on the phone during the walk. The video
shows the agent's captions, and the saved sweep contains the conversation transcript.

Claim packet, report, frames, ground truth and results: [`deliverables/`](deliverables/README.md).

The sweep cost USD 0.00 on the free tier, with a USD 0.04 paid-equivalent estimate. See the [failure log](docs/failure_log.md).

Built with AI coding assistants (Claude Code and OpenAI Codex), as the brief allows; all code was reviewed and
can be explained line by line.

## Run it end to end (VS Code terminal)

In VS Code: **File → Open Folder** (this repository), then **Terminal → New Terminal**. Below, `PY` means
`.venv/Scripts/python.exe` on Windows (PowerShell or Git Bash) and `.venv/bin/python` on macOS or Linux.

**1. Install [uv](https://docs.astral.sh/uv/) once** (it installs Python 3.12 for the project), then open a new terminal:

```bash
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"      # Windows
curl -LsSf https://astral.sh/uv/install.sh | sh                  # macOS / Linux
```

**2. Create the environment and install the packages:**

```bash
uv venv --python 3.12 .venv
uv pip install --python PY -r requirements.txt
```

**3. Add your free Google AI Studio key** (https://aistudio.google.com/apikey): `cp .env.example .env`, then put the
key after `GOOGLE_API_KEY=` in `.env`. The file is git-ignored; the key never leaves the server.

**4. Run the tests** (offline, about 1.5 minutes): `PY -m pytest -q`

**5a. Without a phone:** start the server and open http://127.0.0.1:8000/. **Offline fixture sweep (test data)** runs
the whole pipeline on recorded test data (no key or network needed, labelled FIXTURE) and ends with the report.

```bash
PY -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**5b. A live sweep on a phone** (same Wi-Fi; HTTPS is needed for the camera and microphone):

```bash
PY scripts/serve_phone.py --code 123456       # prints the phone URL; allow the firewall prompt on private networks
```

On the phone, open the printed URL, accept the self-signed certificate warning once, enter the code, then
**Start sweep → Start call**. Follow the one-page [cue sheet](docs/cue_sheet.md): card flat on the spines, then removed;
one slow pan; items; the wall with its page, ceiling line and floor line in one photo; **Finish**. When "Packet
ready" appears, tap **Open report**.

**6. Outputs** of every sweep are in `data/sweeps/<sweep id>/` (git-ignored): `packet/claim_packet.json`,
`packet/report.html`, the evidence frames, and `packet.zip`. A copy with only the brief's output fields:
`PY scripts/strict_packet.py data/sweeps/<sweep id>/packet`.

**7. Replay a saved sweep** without new model calls (written to a separate `replays/` folder; the original stays):

```bash
PY -m app.replay <sweep id> --stages read,catalogue,books,packet
```

**8. Second-country prices** for the test shelf's books (UK here): `PY scripts/eval_pricing.py fixture GB`

## Evaluation and the official take

- **One-page preflight and cue sheet for the official take: [`docs/cue_sheet.md`](docs/cue_sheet.md)**
- Ground truth and scoring rules: [`docs/evaluation.md`](docs/evaluation.md)

```bash
.venv/Scripts/python.exe scripts/init_ground_truth.py          # blank sheets -> private/ground_truth/ (git-ignored)
.venv/Scripts/python.exe -m app.evaluate YOUR_SWEEP_ID --truth private/ground_truth --label official --out private/scores
```

Architecture: [`docs/architecture.md`](docs/architecture.md). Failure log: [`docs/failure_log.md`](docs/failure_log.md).

## Models, services and cost

| Job | Model / service | Tier |
| --- | --- | --- |
| Voice agent (guidance, corrections, read-back) | Gemini Live `gemini-3.8-live` | free |
| Spine and item reading, corner pointing | `gemini-3.1-flash-lite` (fallbacks `gemini-3.5-flash-lite`, `gemini-3.8-flash`) | free |
| Independent check of each spine reading | a different Flash Lite model than the reader | free |
| Book identity and editions | Open Library (public API) | free |
| Prices | Barnes & Noble (US) / Bookshop.org UK product pages, structured data only | free |
| Geometry (tracking, scale, measurement) | OpenCV, NumPy | local |

Actual charge per sweep: $0 (free tier). Each packet records model usage, a paid-equivalent cost estimate and the
latency of every stage (`costs`, `stage_latency_s`).

## Evidence and assumptions

- **Evidence.** The app sends unreadable spines to review and takes prices from dated retailer or marketplace listings.
  The report links each price to its source and each inventory entry to a saved frame.
- **Replacement cost** = dated asking price of an equivalent **new** copy (same work, translation and visible
  binding) from one retail store per market, not the claimant's exact copy. Used values are left empty: no authorised
  used-price source.
- **Scale** comes from a reference the claimant already has: the back of a bank-card-size card (ISO/IEC 7810 ID-1)
  on the spines, and a page of measured size on the wall. See the [scale setup guide](docs/scale/README.md).
- **A book's edition** is asserted only when the spine shows it; otherwise the book is priced as the newest equivalent
  edition or left in the review queue. The app never asks for barcodes or ISBNs.
- **Room shape**: rectangular from two adjacent walls; floor area is withheld when only one wall is measured.

## Known limits

- Very thin neighbouring spines (under ~10 mm) can be swapped between photos (alignment drift ≈ a thin spine's width).
- Generic titles ("Holy Bible") and one-word titles with several catalogue books ("Mark") stay unpriced or
  unidentified by design.
- Floor area needs two walls each photographed whole; in a narrow hallway only height, wall width and floor width
  along the wall are measured.
- Free-tier rate limits bound how many photos are read per minute; the agent asks the claimant to slow down.

## What we took from the reference app

We ran the [Insurance Claim Live Agent Team example](https://github.com/Shubhamsaboo/awesome-llm-apps/tree/main/voice_ai_agents/insurance_claim_live_agent_team)
before building the library agent.

- **Kept.** We recreated the server-side Gemini Live connection, voice interruption, and background tools
  that let the conversation continue while the claim builds.
- **Changed.** The phone sends lightweight frames for live guidance and saves selected high-resolution photos
  for reading spines and measuring surfaces. The app saves the photos, transcript, stage results, and
  completed packet under `data/sweeps/` so a reviewer can inspect the evidence and replay a sweep.
- **Left out.** We left out the mock policy lookup, incident sketches, and avatar. The library agent has its own
  instructions and pipeline for counting, identifying, measuring, and pricing contents. It generates the HTML
  report from the JSON packet and flags uncertain entries for human review.
