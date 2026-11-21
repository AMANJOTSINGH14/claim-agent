"""Gemini Live bridge: phone ⇄ our WebSocket ⇄ Gemini Live. The API key never leaves the server.

Client → server (JSON text frames):
  {"type":"audio","data":<base64 PCM16 mono 16 kHz>}     microphone, ~100 ms chunks
  {"type":"frame","data":<base64 JPEG>}                  light live frame (≤1 fps, ~640 px)
  {"type":"text","text":"..."}                           typed fallback
  {"type":"end"}                                         client is closing (Finish)
Server → client:
  ready | audio{data, 24 kHz PCM16} | interrupted | transcript{speaker,text,final} | turn_complete
  | tool{name,args,result} | state{...} | notice{text} | error{message}

Queues are bounded: audio waits in a capped queue (oldest dropped if the agent link stalls),
frames are latest-only, outbound messages are capped (the socket is closed if the phone cannot
keep up). Every limit hit is counted in the sweep's live stats.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import WebSocket, WebSocketDisconnect
from google.genai import types

from . import config, gemini, store

log = logging.getLogger(__name__)

AUDIO_MAX_BYTES = 64_000            # one chunk; 100 ms at 16 kHz is 3,200 bytes
FRAME_MAX_BYTES = 400_000
FRAME_MIN_INTERVAL_S = 0.9          # Gemini Live accepts at most ~1 frame per second
AUDIO_QUEUE_MAX = 60                # ~6 s of 100 ms chunks
OUTBOUND_QUEUE_MAX = 600
TEXT_PER_MINUTE = 20
RECONNECTS_MAX = 3

ACTIVE: dict[str, "LiveBridge"] = {}


def active(sweep_id: str) -> "LiveBridge | None":
    """The open call for this sweep, ignoring one that is closing down."""
    b = ACTIVE.get(sweep_id)
    return b if b is not None and not b.closed else None
GUIDANCE_MIN_GAP_S = 8          # at most one spoken guidance every 8 s
GUIDANCE_SAME_KEY_S = 30        # and the same advice at most every 30 s
FINISH_WORDS = ("finish", "finished", "done", "that's all", "that is all", "that's everything", "that is everything",
                "complete", "wrap up", "end the", "we're finished", "i'm finished")

# What a claimant might say for each supported country. set_locale is accepted only when the
# claimant's own recent words name the country (the model once set "US" with no speech at all).
COUNTRY_WORDS = {
    "GB": ["united kingdom", "uk", "u k", "britain", "great britain", "england", "scotland", "wales", "northern ireland", "gb"],
    "US": ["united states", "america", "the states"],      # plus the case-sensitive abbreviations below
    "CA": ["canada"], "AU": ["australia"], "IE": ["ireland", "eire"], "DE": ["germany", "deutschland"], "IN": ["india"],
}


ABBREVIATIONS = {"US": r"(?<![A-Za-z])U\.?S\.?(?:A\.?)?(?![A-Za-z])"}   # "US", "U.S.", "USA" but not the pronoun "us"


def claimant_named(code: str, text: str) -> bool:
    import re
    code = code.upper()
    words = " " + re.sub(r"[^a-z]+", " ", text.lower()) + " "
    if any(f" {w} " in words for w in COUNTRY_WORDS.get(code, [])):
        return True
    return bool(code in ABBREVIATIONS and re.search(ABBREVIATIONS[code], text))

SYSTEM_INSTRUCTION = """You are the voice of a home-contents claim app. You help a policyholder record
their home library for an insurance claim in ONE walk-through with their phone camera.

How to talk: warm, plain English, short sentences. One or two sentences per turn while they walk.
If they interrupt, stop and listen. Never lecture.

Opening (do this once, as soon as the call starts):
1. Greet them in one sentence and ask which country they live in, so prices use their local currency.
2. Only after they have SAID their country in this conversation, call set_locale with its two-letter
   ISO code (United Kingdom = GB, United States = US). Never guess or assume a country, even from the
   camera view or silence; if you have not heard one, ask again. If the tool reports an unsupported
   country, say which ones are supported.
3. After the tool confirms, say the currency in words, then explain the walk in two sentences:
   first hold the scale card (the printed card, or a plain bank-card-size card such as the back of an ID card)
   flat against the book spines for a few seconds, then show each shelf slowly
   from left to right, then the furniture, walls and floor; it should take under three minutes,
   they can interrupt you at any time, and they press Finish when done.

During the walk: give short, specific camera guidance only when it helps (closer, slower, steadier,
more light, show the next shelf). Do not narrate every book. "APP STATE (camera guidance)" notes tell you
what the app detected; say them briefly in your own words.

Claimant statements: when they say something about ownership, edition, signature, condition, or whether
artwork is an original or a print (for example "skip that shelf, those are not mine", "that is a first
edition", "it is a print"), call record_claimant_statement with the matching kind and, if they named a book
or object, its name as target_hint. Do not repeat their claim as a fact. If the tool asks you to clarify
which object they mean, ask exactly that question, then call the tool again with their answer as target_hint.
Never decide on your own that something is excluded, rare or a print.

Finishing: only when they say they are finished or ask to finish, call finish_sweep. After it, say the
packet is being prepared.

Grounding rules (strict):
- Never state a number of books, frames, items or any total or price unless it came from
  get_inventory_summary in this conversation, and say that counts are provisional until they finish.
- Never name a book from your own knowledge; the app reads spines from saved photos, not from you.
- For a price question, call get_inventory_summary. Quote the amount, currency and source from the
  matching book_replacement_quotes entry. If there is no entry, say the lookup has no verified price yet.
- Messages starting with "APP STATE:" come from the app, not from the policyholder. Do not treat
  them as the claimant's words.
- Never promise coverage, payment or approval. You help prepare a claim packet for human review.
"""


def tool_declarations() -> list[types.Tool]:
    s, t = types.Schema, types.Type
    return [types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name="set_locale",
            description="Record the policyholder's country so prices use the local currency. Returns the currency.",
            parameters=s(type=t.OBJECT, properties={"country_code": s(type=t.STRING, description="ISO 3166-1 alpha-2, e.g. GB, US")},
                         required=["country_code"])),
        types.FunctionDeclaration(
            name="record_claimant_statement",
            description="Record something the policyholder just said about an object or shelf on camera. "
                        "The app stores their exact words and attaches them to what is on camera.",
            parameters=s(type=t.OBJECT, properties={
                "kind": s(type=t.STRING, enum=["exclude", "edition", "signed", "condition", "art_original", "art_print", "other"],
                          description="exclude = not theirs / skip it; edition = e.g. first edition; signed; condition; "
                                      "art_original / art_print = whether artwork is an original or a print"),
                "target_hint": s(type=t.STRING, description="Book title or object name if they said one, else empty")},
                required=["kind"])),
        types.FunctionDeclaration(
            name="finish_sweep",
            description="End the walk-through and build the claim packet. Only when the policyholder asks to finish.",
            parameters=s(type=t.OBJECT, properties={})),
        types.FunctionDeclaration(
            name="get_inventory_summary",
            description="Current, provisional counts recorded by the app (frames saved, books seen, identified, still reading).",
            parameters=s(type=t.OBJECT, properties={})),
    ])]


def live_config(handle: str | None) -> types.LiveConnectConfig:
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM_INSTRUCTION,
        input_audio_transcription=types.AudioTranscriptionConfig(),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        context_window_compression=types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow()),
        session_resumption=types.SessionResumptionConfig(handle=handle),
        realtime_input_config=types.RealtimeInputConfig(activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS),
        tools=tool_declarations(),
    )


def connect(handle: str | None):
    """Separate function so tests can substitute a fake Live session."""
    return gemini.client().aio.live.connect(model=config.LIVE_MODEL, config=live_config(handle))


class LiveBridge:
    def __init__(self, sweep_id: str, ws: WebSocket, tools, resume_handle: str | None = None, resumed: bool = False):
        self.sweep_id, self.ws, self.tools = sweep_id, ws, tools   # tools: name -> callable(args) -> dict (sync)
        self.loop = asyncio.get_running_loop()
        self.audio_q: asyncio.Queue[bytes] = asyncio.Queue(AUDIO_QUEUE_MAX)
        self.frame_slot: bytes | None = None
        self.frame_event = asyncio.Event()
        self.text_q: asyncio.Queue[str] = asyncio.Queue(10)
        self.out_q: asyncio.Queue[dict] = asyncio.Queue(OUTBOUND_QUEUE_MAX)
        self.session = None
        self.session_ready = asyncio.Event()
        self.handle: str | None = resume_handle     # Gemini session-resumption handle (valid ~2 h)
        self.resumed_call = resumed                   # the phone reconnected to an existing sweep call
        self.closed = False
        self.finished = threading.Event()     # set when the call has fully ended and its records are saved
        self.last_frame_at = 0.0
        self.text_times: deque[float] = deque()
        self.pending = {"Claimant": "", "Agent": ""}
        self.claimant_recent: deque[str] = deque(maxlen=3)
        self.claimant_last_at = 0.0
        self.words_used_at = 0.0          # claimant words already consumed by a statement/finish tool
        self.last_live_frame: tuple[float, bytes] | None = None
        self.tool_tasks: set = set()
        self.turn_done = asyncio.Event()
        self.agent_audio_at = 0.0
        self.guidance_at: dict[str, float] = {}
        self.quality_bad: dict[str, int] = {}
        self.stats = {"audio_chunks_in": 0, "audio_bytes_in": 0, "audio_dropped": 0, "frames_in": 0,
                      "frames_sent": 0, "frames_skipped_rate": 0, "frames_bytes_max": 0, "audio_chunks_out": 0,
                      "audio_bytes_out": 0, "interruptions": 0, "rejected": 0, "reconnects": 0, "tool_calls": 0}
        self.usage: list[dict] = []
        self.started = time.monotonic()

    # ---------- outbound ----------
    def emit(self, msg: dict) -> None:
        try:
            self.out_q.put_nowait(msg)
        except asyncio.QueueFull:
            self.closed = True       # the phone is not reading; stop rather than grow without bound

    async def sender(self):
        while not self.closed:
            msg = await self.out_q.get()
            await self.ws.send_text(json.dumps(msg))

    # ---------- inbound from phone ----------
    async def reader(self):
        while not self.closed:
            raw = await self.ws.receive_text()
            if len(raw) > 700_000:
                self.stats["rejected"] += 1
                self.emit({"type": "error", "message": "message too large"})
                continue
            try:
                msg = json.loads(raw)
                kind = msg.get("type")
                if kind == "audio":
                    data = base64.b64decode(msg.get("data", ""), validate=True)
                    if not data or len(data) > AUDIO_MAX_BYTES or len(data) % 2:
                        raise ValueError("audio must be PCM16 mono 16 kHz chunks under 64 KB")
                    self.stats["audio_chunks_in"] += 1
                    self.stats["audio_bytes_in"] += len(data)
                    if self.audio_q.full():
                        self.audio_q.get_nowait()
                        self.stats["audio_dropped"] += 1
                    self.audio_q.put_nowait(data)
                elif kind == "frame":
                    data = base64.b64decode(msg.get("data", ""), validate=True)
                    if not data.startswith(b"\xff\xd8\xff") or len(data) > FRAME_MAX_BYTES:
                        raise ValueError("live frames must be JPEG under 400 KB")
                    self.stats["frames_in"] += 1
                    self.stats["frames_bytes_max"] = max(self.stats["frames_bytes_max"], len(data))
                    self.frame_slot = data                     # latest-only
                    self.last_live_frame = (time.monotonic(), data)
                    self.frame_event.set()
                elif kind == "text":
                    text = str(msg.get("text", "")).strip()[:2000]
                    now = time.monotonic()
                    while self.text_times and now - self.text_times[0] > 60:
                        self.text_times.popleft()
                    if not text or len(self.text_times) >= TEXT_PER_MINUTE:
                        raise ValueError("empty text or too many typed messages")
                    self.text_times.append(now)
                    self.claimant_recent.append(text)
                    self.claimant_last_at = time.monotonic()
                    await self.text_q.put(text)
                    self.emit({"type": "transcript", "speaker": "Claimant", "text": text, "final": True})
                    await asyncio.to_thread(self.record_turn, "Claimant", text, "typed")
                elif kind == "quality":
                    await self.on_quality(msg)
                elif kind == "end":
                    self.closed = True
                    return
                else:
                    raise ValueError("unknown message type")
            except (ValueError, TypeError) as e:
                self.stats["rejected"] += 1
                self.emit({"type": "error", "message": str(e)})

    # ---------- to Gemini ----------
    async def audio_pump(self):
        while not self.closed:
            data = await self.audio_q.get()
            await self.session_ready.wait()
            with contextlib.suppress(Exception):
                await self.session.send_realtime_input(audio=types.Blob(data=data, mime_type="audio/pcm;rate=16000"))

    async def frame_pump(self):
        while not self.closed:
            await self.frame_event.wait()
            self.frame_event.clear()
            wait = FRAME_MIN_INTERVAL_S - (time.monotonic() - self.last_frame_at)
            if wait > 0:
                self.stats["frames_skipped_rate"] += 1
                await asyncio.sleep(wait)
            data, self.frame_slot = self.frame_slot, None
            if data is None:
                continue
            await self.session_ready.wait()
            with contextlib.suppress(Exception):
                await self.session.send_realtime_input(video=types.Blob(data=data, mime_type="image/jpeg"))
                self.stats["frames_sent"] += 1
                self.last_frame_at = time.monotonic()

    async def text_pump(self):
        while not self.closed:
            text = await self.text_q.get()
            await self.session_ready.wait()
            await self.session.send_client_content(turns=types.Content(role="user", parts=[types.Part(text=text)]),
                                                   turn_complete=True)

    async def guide(self, key: str, text: str):
        """Spoken camera guidance: rate-limited, never over the claimant or the agent."""
        now = time.monotonic()
        if self.closed or not self.session_ready.is_set():
            return
        if now - max(self.guidance_at.values(), default=0) < GUIDANCE_MIN_GAP_S or now - self.guidance_at.get(key, 0) < GUIDANCE_SAME_KEY_S:
            self.stats["guidance_suppressed"] = self.stats.get("guidance_suppressed", 0) + 1
            return
        if now - self.agent_audio_at < 2.0 or now - self.claimant_last_at < 1.5 or self.pending["Claimant"]:
            self.stats["guidance_suppressed"] = self.stats.get("guidance_suppressed", 0) + 1
            return
        self.guidance_at[key] = now
        self.stats["guidance_given"] = self.stats.get("guidance_given", 0) + 1
        self.emit({"type": "guidance", "key": key})
        await self.notify(f"(camera guidance) {text}", respond=True)

    async def on_quality(self, m: dict):
        """Phone-side image checks, sampled every ~2 s. Act only when a problem persists (3 samples)."""
        checks = {"dark": float(m.get("bright", 128)) < 45, "glare": float(m.get("glare", 0)) > 0.08,
                  "blur": float(m.get("sharp", 100)) < 25}
        for k, bad in checks.items():
            self.quality_bad[k] = self.quality_bad.get(k, 0) + 1 if bad else 0
        texts = {"dark": "The camera image is too dark. Ask them to turn on a light or move closer to the light.",
                 "glare": "There is strong glare in the camera image. Ask them to tilt the phone slightly.",
                 "blur": "The camera image is blurry. Ask them to slow down and hold the phone steady."}
        for k in ("dark", "glare", "blur"):
            if self.quality_bad[k] >= 3:
                self.quality_bad[k] = 0
                await self.guide(k, texts[k])
                break

    async def speak_and_end(self, text: str, timeout: float = 40.0):
        """Final summary at Finish: say it, wait for the turn to complete (or time out), then end the call."""
        try:
            self.turn_done.clear()
            self.emit({"type": "summary"})
            await self.notify(text, respond=True)
            await asyncio.wait_for(self.turn_done.wait(), timeout)
            await asyncio.sleep(1.5)          # let the last audio reach the phone
        except Exception:
            pass
        self.closed = True
        with contextlib.suppress(Exception):
            await self.ws.close(code=1000)

    async def notify(self, text: str, respond: bool = False):
        """App-state note for the agent (never presented as the claimant's words)."""
        await self.session_ready.wait()
        await self.session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=f"APP STATE: {text}")]), turn_complete=respond)

    # ---------- from Gemini ----------
    async def receiver(self):
        while not self.closed:
            async for m in self.session.receive():
                if m.session_resumption_update and m.session_resumption_update.new_handle:
                    self.handle = m.session_resumption_update.new_handle
                    await asyncio.to_thread(self.save_handle)
                if m.go_away:
                    self.emit({"type": "notice", "text": "Agent connection refreshing…"})
                if m.usage_metadata:
                    u = m.usage_metadata
                    self.usage.append({"prompt": u.prompt_token_count, "response": u.response_token_count, "total": u.total_token_count})
                if m.tool_call:
                    for fc in m.tool_call.function_calls or []:
                        task = asyncio.create_task(self.run_tool(fc))
                        self.tool_tasks.add(task)
                        task.add_done_callback(self.tool_tasks.discard)
                sc = m.server_content
                if not sc:
                    continue
                if sc.interrupted:
                    self.stats["interruptions"] += 1
                    self.emit({"type": "interrupted"})
                    await self.finalize("Agent")
                for speaker, chunk in (("Claimant", sc.input_transcription), ("Agent", sc.output_transcription)):
                    if chunk and chunk.text and not (speaker == "Agent" and sc.interrupted):
                        if speaker == "Agent":
                            await self.finalize("Claimant")
                        self.pending[speaker] += chunk.text
                        self.emit({"type": "transcript", "speaker": speaker, "text": self.pending[speaker], "final": False})
                if sc.model_turn and not sc.interrupted:
                    for part in sc.model_turn.parts or []:
                        if part.inline_data and part.inline_data.data and (part.inline_data.mime_type or "").startswith("audio/pcm"):
                            self.stats["audio_chunks_out"] += 1
                            self.agent_audio_at = time.monotonic()
                            self.stats["audio_bytes_out"] += len(part.inline_data.data)
                            self.emit({"type": "audio", "data": base64.b64encode(part.inline_data.data).decode()})
                if sc.turn_complete:
                    await self.finalize("Claimant")
                    await self.finalize("Agent")
                    self.emit({"type": "turn_complete"})
                    self.turn_done.set()

    async def run_tool(self, fc):
        self.stats["tool_calls"] += 1
        name, args = fc.name or "", dict(fc.args or {})
        fn = self.tools.get(name)
        if name in ("record_claimant_statement", "finish_sweep", "set_locale"):
            # Gemini can send the tool call before the transcript of the words that caused it (seen 2026-11-19):
            # wait up to 2.5 s for claimant words newer than the last ones a tool consumed.
            end = time.monotonic() + 2.5
            while time.monotonic() < end and not (self.claimant_last_at > self.words_used_at or self.pending["Claimant"].strip()):
                await asyncio.sleep(0.1)
        heard = " ".join([*self.claimant_recent, self.pending["Claimant"]])
        try:
            said_recently = (self.claimant_last_at > self.words_used_at and time.monotonic() - self.claimant_last_at < 30) \
                or self.pending["Claimant"].strip()
            last_words = (self.pending["Claimant"].strip() or (self.claimant_recent[-1] if self.claimant_recent else ""))
            if name == "record_claimant_statement":
                if not said_recently or not last_words:
                    result = {"ok": False, "error": "No recent words from the policyholder to record. Ask them."}
                else:
                    self.words_used_at = time.monotonic()
                    lf = self.last_live_frame
                    args = {**args, "said": last_words, "via": "voice",
                            "live_frame": lf[1] if lf and time.monotonic() - lf[0] < 4 else None}
                    result = await asyncio.to_thread(fn, args)
                    if result.get("note", "").startswith("Recorded; the app will take a photo"):
                        self.emit({"type": "capture_now", "reason": "statement"})
            elif name == "finish_sweep":
                if not any(w in heard.lower() for w in FINISH_WORDS):
                    result = {"ok": False, "error": "The policyholder has not asked to finish. Do not finish on your own."}
                else:
                    self.words_used_at = time.monotonic()
                    self.emit({"type": "finish_by_voice"})
                    result = {"ok": True, "note": "The app is finishing the sweep and building the packet."}
            elif name == "set_locale" and not claimant_named(str(args.get("country_code", "")), heard):
                self.stats["locale_rejected_unspoken"] = self.stats.get("locale_rejected_unspoken", 0) + 1
                result = {"ok": False, "error": "The policyholder has not said this country yet. Ask them which "
                                                "country they live in and wait for their answer; do not assume."}
            else:
                result = await asyncio.to_thread(fn, args) if fn else {"error": f"unknown tool {name}"}
        except Exception as e:  # report to the model instead of crashing the call
            result = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        self.emit({"type": "tool", "name": name, "args": {k: v for k, v in args.items() if k != "live_frame"}, "result": result})
        await self.session.send_tool_response(function_responses=[types.FunctionResponse(id=fc.id, name=name, response=result)])

    async def finalize(self, speaker: str):
        text, self.pending[speaker] = self.pending[speaker].strip(), ""
        if text and speaker == "Claimant":
            self.claimant_recent.append(text)
            self.claimant_last_at = time.monotonic()
        if text:
            self.emit({"type": "transcript", "speaker": speaker, "text": text, "final": True})
            await asyncio.to_thread(self.record_turn, speaker, text, "voice")

    def record_turn(self, speaker: str, text: str, via: str):
        with store.lock(self.sweep_id):
            state = store.load(self.sweep_id)
            state.setdefault("transcript", []).append({"at": store.now_iso(), "speaker": speaker, "text": text[:2000], "via": via})
            state["transcript"] = state["transcript"][-500:]
            store.save(state)

    def save_handle(self):
        with store.lock(self.sweep_id):
            state = store.load(self.sweep_id)
            state["live_handle"] = self.handle
            store.save(state)

    def save_stats(self):
        with store.lock(self.sweep_id):
            state = store.load(self.sweep_id)
            prev = state.get("live") or {}
            calls = prev.get("calls", []) + [{"seconds": round(time.monotonic() - self.started, 1), "resumed": self.resumed_call,
                                               "stats": self.stats, "usage_last": self.usage[-1] if self.usage else None}]
            state["live"] = {"model": config.LIVE_MODEL, "calls": calls, "seconds": sum(c["seconds"] for c in calls),
                             "stats": self.stats, "usage_last": self.usage[-1] if self.usage else None,
                             "usage_reports": len(self.usage)}
            store.save(state)
        d = store.sweep_dir(self.sweep_id)
        with (d / "usage.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": store.now_iso(), "stage": "live", "model": config.LIVE_MODEL, "outcome": "session_end",
                                "usage": self.usage[-1] if self.usage else None, "stats": self.stats}) + "\n")

    # ---------- lifecycle ----------
    async def run(self):
        ACTIVE[self.sweep_id] = self
        tasks = [asyncio.create_task(c()) for c in (self.sender, self.reader, self.audio_pump, self.frame_pump, self.text_pump)]
        phone_side = tasks[:2]          # sender, reader: if either ends, the phone is gone or finished
        greeted = self.resumed_call
        try:
            attempt = 0
            while not self.closed:
                recv = None
                try:
                    async with connect(self.handle) as session:
                        self.session = session
                        self.session_ready.set()
                        self.emit({"type": "ready", "model": config.LIVE_MODEL, "resumed": greeted})
                        if not greeted:
                            greeted = True
                            await self.notify("The policyholder has just opened the app and the call is live. "
                                              "Greet them now and ask which country they live in.", respond=True)
                        elif self.resumed_call and not getattr(self, "_told_resumed", False):
                            self._told_resumed = True
                            await self.notify("The phone connection dropped and is now restored. Do not greet again; "
                                              "briefly say you're back and continue where you left off.", respond=True)
                        recv = asyncio.create_task(self.receiver())
                        await asyncio.wait([recv, *phone_side], return_when=asyncio.FIRST_COMPLETED)
                except Exception as e:  # connect failed or the agent link broke
                    log.warning("Live connection error: %s", type(e).__name__)
                finally:
                    self.session_ready.clear()
                    if recv and not recv.done():
                        recv.cancel()
                    elif recv and not recv.cancelled() and recv.exception():
                        # a normal close (1000) surfaces as APIError; read it so asyncio does not log
                        # "Task exception was never retrieved" (seen on the first iPhone run)
                        log.info("Live receiver ended: %s", type(recv.exception()).__name__)
                if self.closed or any(t.done() for t in phone_side):
                    break                    # phone disconnected or sent "end": stop, do not reconnect
                attempt += 1                 # the Gemini side ended on its own (GoAway, error, close)
                if attempt > RECONNECTS_MAX:
                    self.emit({"type": "error", "message": "The agent could not reconnect. Use the buttons to continue; your photos are saved."})
                    break
                self.stats["reconnects"] += 1
                self.emit({"type": "notice", "text": "Reconnecting the agent…"})
                await asyncio.sleep(min(4, attempt))
        finally:
            self.closed = True
            try:
                for t in tasks:
                    t.cancel()
                # save first, with no await in between: a dropped socket can cancel this handler at any await, and the
                # call's transcript and stats must survive that (a few ms of file writes on the event loop)
                for speaker in ("Claimant", "Agent"):          # keep words cut off by a drop in the saved transcript
                    text, self.pending[speaker] = self.pending[speaker].strip(), ""
                    if text:
                        self.record_turn(speaker, text + " [cut off]", "voice")
                self.save_stats()
                await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                # leave ACTIVE only after the call's transcript and stats are saved, so a replacement socket (which
                # waits for this) and anyone reading the sweep afterwards see the finished call (a race seen in tests)
                if ACTIVE.get(self.sweep_id) is self:
                    ACTIVE.pop(self.sweep_id, None)
                self.finished.set()
