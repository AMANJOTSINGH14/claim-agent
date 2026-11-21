# Deliverables

From the recorded sweep `sw-20261120-232219-4ca088` (the run in the demo video).

| Deliverable | Where |
| --- | --- |
| Claim packet: `claim_packet.json`, readable report, saved frames | [`claim_packet/`](claim_packet/): `claim_packet.json` (original, unchanged), `report.html`, `frames/`, `crops/`; `claim_packet_strict.json` is the same packet with only the brief's output fields |
| Ground truth and results | [`ground_truth_and_results/`](ground_truth_and_results/): hand-collected `books.csv`, `spines.csv`, `prices.csv`, `items.csv`, `room.csv`; the system's numbers against each pass bar in `results.md` (and `results.json`) |
| Second-country prices for the same books | [`second_country/`](second_country/) |
| Architecture note | [`../docs/architecture.md`](../docs/architecture.md) |
| Failure log | [`../docs/failure_log.md`](../docs/failure_log.md) |
| Demo video | linked in the submission email |

Open `claim_packet/report.html` in a browser after cloning; its frame links work offline.
