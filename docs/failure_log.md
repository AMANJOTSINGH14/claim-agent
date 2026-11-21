# Failure log

**Real-phone recording `sw-20261120-232219-4ca088`.** The sweep covered eight books on one shelving unit and one door wall. The brief calls for at least 60 books, two units and an enclosed room. The recording also lacks audible dialogue and a spoken correction.

### 1. The sweep ended before the agent could measure the room

Both wall photos (`fr-0013`, `fr-0014`) showed the same door wall. The packet reported **2.31 m² for that wall** against 2.156 m² by tape (+7.1%). With one wall the agent lacked the adjacent span needed for floor area and perimeter. The shelving shot also cut off the unit's upper corners. Floor area, total wall area and shelved wall area were all blank. I would track those missing views during the walk and ask for the adjacent wall and the whole shelving unit while the claimant can still turn back.

### 2. A folding chair added $50–$125 to the claim on weak evidence

The agent recognized a black folding chair (`it-0009`, `fr-0012`), then priced it from IKEA's dining-chair category. The matcher accepted "chair" alone. Both endpoint listings had prices and dates, but neither established that the chair folded. An offline check of the same 24 listings found that requiring "fold" in the saved product name left zero candidates. I would require evidence of the folding mechanism and send the item for review if no comparable qualifies. The chair's true replacement cost remains unknown.

### 3. Two spine widths were wrong by more than a quarter

*The Hiding Place* measured **13 mm against 18 mm** by ruler (28% low). The NKJV Bible measured **46 mm against 35 mm** (31% high). Six of eight spines met the 15% tolerance, and all eight heights were within 11%. The saved frames show both causes. The phone looked slightly down on the row, so the top of the Bible's dark cover showed above its dark spine. Its box took in that strip, and edge refinement could not separate dark from dark. The small Hiding Place paperback sits under the overhanging edge of the larger *Ikigai Journey*. That hid part of its white spine in all three views used. I would measure thickness only from the view most square to each spine. I would also withhold a thickness when a neighbour's box overlaps the spine's edge band.

**Measured fix from an earlier real-phone take.** In `sw-20261120-223718-b445f3`, a malformed item box interrupted inventory processing and prevented a valid wall photo from reaching measurement. After skipping malformed boxes and processing wall evidence independently, replay `rp-20261120-225100` recovered **2.26 m²** for the door wall, previously blank (+4.8% against tape).

**Cost and latency for the recorded run.** $0.00 charged on the free tier. The paid-equivalent estimate was $0.0403 for 41 successful vision requests, excluding live audio. Capture took 122.5 s and the live session lasted 214.1 s. Reading and verifying a photo took 17.9 s (median), room measurement 13.4 s, cached pricing 0.3 s and packet assembly 1.4 s. **Finish to packet took 84.8 s**, including pending photos. Stages overlapped.

**With two more weeks,** I would test the capture prompts in an unfamiliar room against tape measurements and audit the item price ranges against hand-picked local equivalents.
