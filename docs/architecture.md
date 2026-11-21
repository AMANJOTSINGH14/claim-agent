# Architecture

A phone records one sweep while the claimant talks to a live agent. The phone sends **two streams**: live audio
and light frames for the conversation, and sharp full-resolution stills for the inventory and evidence. The agent
reads the live inventory and asks for a better view while the claimant is still standing there.

```text
PHONE (browser)                        LAPTOP: FastAPI app                          OUTSIDE
mic + light frames (1 fps) <== WS ==>  live bridge <============================> Gemini Live (voice agent)
speaker <==========================    |   ^ app state: blur, glare, missed shelf, count
                                       |   | -> "slow down", "step closer", "show that shelf again"
sharp stills ======== upload ======>   saved frames -> triage (skip duplicate views)
                                       |
                    +------------------+-------------------+
                    v                                      v
            spine reader (vision model)            item detector (vision model)
                    v
            independent checker (2nd vision model)
                    v
            catalogue match ------------------------------------------------> Open Library
                    v
            tracking + metric scale (OpenCV: card on spines, page on wall)
                    v
            LIVE INVENTORY on the phone (the agent reads counts from here)
                    |
                 Finish
                    v
            room geometry -> prices (ISBN -> store page, dated) -------------> Barnes & Noble / IKEA
                    v
            totals computed in Python
            REVIEW QUEUE: unidentified books, missing prices, appraisal flags, withheld sizes
                    v
            claim_packet.json + report.html + evidence frames
```

## Who does what

| Part | Responsibility |
| --- | --- |
| [Gemini Live](../app/live.py) `gemini-3.8-live` | Talks to the user, confirms currency, and takes corrections. |
| [Spine reader](../app/vision/spines.py) `gemini-3.1-flash-lite` | Reads visible spine text, boxes and binding, word for word. |
| [Item detector](../app/vision/items.py) `gemini-3.1-flash-lite` | Finds non-book items, their category and size; runs alongside the spine reader. |
| [Independent checker](../app/vision/verify.py) `gemini-3.5-flash-lite` | Re-reads each spine crop; a title it cannot confirm is not identified. |
| [Open Library](../app/catalogue.py) | Matches verified spine text to a book and looks up edition records. |
| [OpenCV and Python](../app/measure.py) | Aligns overlapping photos, tracks physical books, and measures from known references. |
| [Packet builder](../app/packet.py) | Computes totals in code and writes the JSON, report, evidence links, and review queue. |

## How measurements and prices are sourced

- **Spines.** The demo used a card held flat against the spines (`fr-0001.jpg`). OpenCV maps pixels to centimetres using the assumed standard card size of 85.60 × 53.98 mm.
- **Room.** The demo used a measured 180 × 240 mm sheet taped to the door (`fr-0013.jpg`). The model locates edges and OpenCV uses the sheet to set the scale. A rectangular floor area needs two measured adjacent walls. [Room measurement code](../app/room.py)
- **Prices.** Code looks up matching print ISBNs and reads dated new offers from Barnes & Noble in the US or Bookshop.org in the UK. IKEA listings supply item ranges. Foreign fallback prices use a dated ECB exchange rate. **No language model produces or chooses a price**; every price has its store URL and retrieval date. [Book pricing](../app/pricing/books.py) · [Item pricing](../app/pricing/items.py)

**Pricing limits.** Used values are missing. The second-country comparison is not in the official packet; the app produced it live in practice run 7 (same books, US and UK prices): [`deliverables/second_country/`](../deliverables/second_country/). Stock status is recorded but is not an acceptance check. Books flagged for appraisal can display a quote, which is excluded from totals.
