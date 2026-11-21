// Phone client: one continuous camera + microphone session with the voice agent (via our server),
// light live frames to the agent, sharp full-resolution stills saved as evidence, live inventory.
const $ = (id) => document.getElementById(id);
const LIVE_FRAME_MS = 1000, LIVE_FRAME_WIDTH = 640, LIVE_FRAME_QUALITY = 0.6;
const STILL_CHECK_MS = 1500, STILL_MIN_GAP_MS = 4000, STILL_QUALITY = 0.9, STILLS_IN_FLIGHT_MAX = 2;
const BACKLOG_MAX = 5;   // photos queued/reading on the server; above this, wait (the agent asks the claimant to slow down)
let backlog = 0;
const SEND_BUFFER_MAX = 1_000_000;   // bytes queued in the socket before we drop live media (bounded)

let sweep = null, ws = null, stream = null, ctx = null, micNode = null, micSource = null;
let frameTimer = null, stillTimer = null, pollTimer = null;
let finishing = false, reconnects = 0;
let localeConfirmed = false, stillsInFlight = 0, lastStillAt = 0, lastStillThumb = null, forceStill = false, qualityTick = 0;
const sharpHistory = [];
const playing = new Set();
let playAt = 0;
const turns = [];  // {speaker, text, final}
const stats = { audioSent: 0, framesSent: 0, framesDropped: 0, stillsSent: 0, stillsSkippedBlur: 0, stillsSkippedSame: 0, stillsSkippedBacklog: 0, audioRecv: 0, qualitySent: 0, guidance: 0 };
window.lccaStats = stats;  // inspected by automated browser checks

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(path, opts = {}) {
  const headers = { ...(opts.headers || {}) };
  if (sweep) headers["X-Sweep-Token"] = sweep.token;
  if (opts.json) { headers["Content-Type"] = "application/json"; opts.body = JSON.stringify(opts.json); }
  const res = await fetch(path, { ...opts, headers });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
  return body;
}

function status(text, cls = "") { $("callStatus").textContent = text; $("callStatus").className = `pill ${cls}`; }

// ---------- sweep lifecycle ----------
async function start(mode) {
  try {
    const r = await api("/api/sweeps", { method: "POST", json: { mode, device: navigator.userAgent, access_code: $("accessCode").value || null } });
    sweep = { id: r.sweep.id, token: r.token, mode };
    sessionStorage.setItem("lccaSweep", JSON.stringify(sweep));
    showSweep();
    $("agentSays").textContent = mode === "fixture"
      ? "Fixture mode: no call. Choose a country and use the fixture frame below."
      : "Press Start call. Your browser will ask for the camera and microphone.";
    if (mode === "fixture") { $("callBtn").hidden = true; $("fallback").open = true; }
    poll();
  } catch (e) { alert(e.message); }
}

function showSweep() {
  $("startPanel").hidden = true;
  for (const id of ["callPanel", "transcriptPanel", "inventoryPanel"]) $(id).hidden = false;
  $("sweepId").textContent = sweep.id;
  $("modeBadge").hidden = sweep.mode !== "fixture";
  $("modeBadge").textContent = "FIXTURE — test data";
  $("fixtureFrame").hidden = sweep.mode !== "fixture";
}

// ---------- call ----------
async function startCall() {
  $("callBtn").disabled = true;
  try {
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    await ctx.resume();
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      // 4K when the camera allows it: whole-wall photos need the scale card large enough to detect
      video: { facingMode: { ideal: "environment" }, width: { ideal: 3840 }, height: { ideal: 2160 } },
    });
  } catch (e) {
    const denied = e.name === "NotAllowedError" || /denied|permission/i.test(e.message);
    $("agentSays").textContent = denied
      ? "Camera or microphone permission was denied. Allow it in your browser's site settings, or use the buttons below."
      : `Could not start the camera or microphone: ${e.message}. You can use the buttons below.`;
    $("fallback").open = true; $("callBtn").disabled = false; status("No media", "warn");
    return;
  }
  $("preview").srcObject = stream;
  connectSocket(true);
  $("callBtn").textContent = "Call running";
}

// One continuous camera/mic session; only the socket is re-opened if the network drops.
function connectSocket(first) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/live?sweep=${encodeURIComponent(sweep.id)}&token=${encodeURIComponent(sweep.token)}`);
  status(first ? "Connecting…" : "Reconnecting…", first ? "" : "warn");
  ws.onmessage = (ev) => { const m = JSON.parse(ev.data); if (m.type === "ready") reconnects = 0; onServer(m); };
  ws.onerror = () => status("Connection problem", "warn");
  ws.onclose = () => {
    if (finishing) { stopMedia(); status("Call ended", ""); return; }
    if (reconnects < 3) {                // keep the camera and mic running; retry 1 s, 2 s, 4 s
      const wait = 1000 * 2 ** reconnects++;
      status(`Connection lost — retrying in ${wait / 1000} s`, "warn");
      setTimeout(() => connectSocket(false), wait);
      return;
    }
    status("Call ended", "warn"); stopMedia(); $("callBtn").disabled = false; $("callBtn").textContent = "Reconnect call";
    $("fallback").open = true;
    $("captureStatus").textContent = "The connection keeps dropping. Your photos are saved; use the buttons below or Reconnect call.";
  };
  ws.onopen = async () => {
    if (!first) return;                  // media pipelines already running
    startFrames();                       // camera keeps working even if the microphone path fails
    try { await startMic(); }
    catch (e) {
      console.error("microphone pipeline failed", e);
      $("captureStatus").textContent = `Microphone problem: ${e.name || ""} ${e.message}. You can type to the assistant below.`;
      $("fallback").open = true;
    }
  };
}

async function startMic() {
  micSource = ctx.createMediaStreamSource(stream);
  const sink = ctx.createGain(); sink.gain.value = 0; sink.connect(ctx.destination);
  let buf = [], n = 0;
  const flushAt = Math.round(ctx.sampleRate * 0.1);    // ~100 ms chunks
  const onBlock = (block) => {
    buf.push(block); n += block.length;
    if (n < flushAt) return;
    const all = new Float32Array(n); let o = 0; for (const b of buf) { all.set(b, o); o += b.length; }
    buf = []; n = 0;
    sendJSON({ type: "audio", data: b64(pcm16(resample(all, ctx.sampleRate, 16000)).buffer) }, () => stats.audioSent++);
  };
  if (ctx.audioWorklet) {
    await ctx.audioWorklet.addModule("/static/pcm-worklet.js");
    micNode = new AudioWorkletNode(ctx, "pcm-capture");
    micNode.port.onmessage = (e) => onBlock(e.data);
  } else {  // older browsers
    micNode = ctx.createScriptProcessor(4096, 1, 1);
    micNode.onaudioprocess = (e) => onBlock(e.inputBuffer.getChannelData(0).slice(0));
  }
  micSource.connect(micNode); micNode.connect(sink);
}

function startFrames() {
  frameTimer = setInterval(() => {
    const v = $("preview"); if (!v.videoWidth) return;
    const c = $("work"), h = Math.round(v.videoHeight * LIVE_FRAME_WIDTH / v.videoWidth);
    c.width = LIVE_FRAME_WIDTH; c.height = h; c.getContext("2d").drawImage(v, 0, 0, c.width, h);
    const data = c.toDataURL("image/jpeg", LIVE_FRAME_QUALITY).split(",")[1];
    sendJSON({ type: "frame", data }, () => stats.framesSent++, () => stats.framesDropped++);
  }, LIVE_FRAME_MS);
  stillTimer = setInterval(maybeStill, STILL_CHECK_MS);
}

function sendJSON(obj, ok, dropped) {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  if (ws.bufferedAmount > SEND_BUFFER_MAX) { dropped && dropped(); return; }   // bounded: never queue without limit
  ws.send(JSON.stringify(obj)); ok && ok();
}

async function withRetry(fn, tries = 3) {   // network or server hiccups: retry 1.5 s, 3 s
  for (let i = 0; ; i++) {
    try { return await fn(); }
    catch (e) {
      const retryable = e instanceof TypeError || /\((5\d\d|429)\)/.test(e.message);
      if (i >= tries - 1 || !retryable) throw e;
      stats.retries = (stats.retries || 0) + 1;
      await new Promise((r) => setTimeout(r, 1500 * 2 ** i));
    }
  }
}

function stopMedia() {
  clearInterval(frameTimer); clearInterval(stillTimer);
  try { micSource && micSource.disconnect(); micNode && micNode.disconnect(); } catch (_) {}
  stream && stream.getTracks().forEach((t) => t.stop());
  stopPlayback();
}

// ---------- server messages ----------
function onServer(m) {
  if (m.type === "ready") status(m.resumed ? "Live (reconnected)" : "Live", "live");
  else if (m.type === "audio") { stats.audioRecv++; playPcm24(m.data); }
  else if (m.type === "interrupted") stopPlayback();
  else if (m.type === "transcript") addTurn(m.speaker, m.text, m.final);
  else if (m.type === "tool") {
    if (m.name === "set_locale" && m.result && m.result.ok) { localeConfirmed = true; $("captureStatus").textContent = `Prices in ${m.result.currency}.`; }
  } else if (m.type === "notice") status(m.text, "warn");
  else if (m.type === "capture_now") { forceStill = true; maybeStill(); }
  else if (m.type === "finish_by_voice") finish();
  else if (m.type === "guidance") stats.guidance++;
  else if (m.type === "error") $("captureStatus").textContent = m.message;
}

function addTurn(speaker, text, final) {
  const last = turns[turns.length - 1];
  if (last && last.speaker === speaker && !last.final) { last.text = text; last.final = final; }
  else turns.push({ speaker, text, final });
  if (speaker === "Agent") $("agentSays").textContent = text;
  $("transcript").innerHTML = turns.slice(-30).map((t) =>
    `<li class="${t.final ? "" : "partial"}"><span class="who">${t.speaker === "Agent" ? "Assistant" : "You"}</span>${esc(t.text)}</li>`).join("");
  $("transcript").scrollTop = 1e9;
}

// ---------- playback (24 kHz PCM16 from the agent) ----------
function playPcm24(b64data) {
  const bytes = Uint8Array.from(atob(b64data), (c) => c.charCodeAt(0));
  const pcm = new Int16Array(bytes.buffer, 0, bytes.byteLength >> 1);
  const buf = ctx.createBuffer(1, pcm.length, 24000);
  const ch = buf.getChannelData(0); for (let i = 0; i < pcm.length; i++) ch[i] = pcm[i] / 32768;
  const src = ctx.createBufferSource(); src.buffer = buf; src.connect(ctx.destination);
  const at = Math.max(ctx.currentTime, playAt); src.start(at); playAt = at + buf.duration;
  playing.add(src); src.onended = () => playing.delete(src);
}
function stopPlayback() {   // barge-in: the server already sent seconds of audio ahead; drop all of it
  for (const s of playing) { try { s.stop(); } catch (_) {} }
  playing.clear(); playAt = ctx ? ctx.currentTime : 0;
}

// ---------- audio helpers ----------
function resample(input, from, to) {
  if (from === to) return input;
  const ratio = from / to, out = new Float32Array(Math.floor(input.length / ratio));
  for (let i = 0; i < out.length; i++) { const x = i * ratio, a = Math.floor(x), b = Math.min(a + 1, input.length - 1), w = x - a; out[i] = input[a] * (1 - w) + input[b] * w; }
  return out;
}
function pcm16(f32) { const o = new Int16Array(f32.length); for (let i = 0; i < f32.length; i++) { const s = Math.max(-1, Math.min(1, f32[i])); o[i] = s < 0 ? s * 0x8000 : s * 0x7fff; } return o; }
function b64(buffer) { const u = new Uint8Array(buffer); let s = ""; for (let i = 0; i < u.length; i += 0x8000) s += String.fromCharCode.apply(null, u.subarray(i, i + 0x8000)); return btoa(s); }

// ---------- evidence stills: sharp, changed, full resolution ----------
function grayAt(v, w) {
  const c = document.createElement("canvas"), h = Math.round(v.videoHeight * w / v.videoWidth);
  c.width = w; c.height = h; const g = c.getContext("2d", { willReadFrequently: true }); g.drawImage(v, 0, 0, w, h);
  const d = g.getImageData(0, 0, w, h).data, out = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) out[i] = 0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2];
  return { px: out, w, h };
}
function brightness({ px }) {   // mean luminance and fraction of blown-out pixels (glare)
  let sum = 0, hot = 0; for (let i = 0; i < px.length; i++) { sum += px[i]; if (px[i] > 250) hot++; }
  return { bright: sum / px.length, glare: hot / px.length };
}
function sharpness({ px, w, h }) {   // variance of the Laplacian: low = blurry
  let sum = 0, sq = 0, n = 0;
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, l = 4 * px[i] - px[i - 1] - px[i + 1] - px[i - w] - px[i + w];
    sum += l; sq += l * l; n++;
  }
  return sq / n - (sum / n) ** 2;
}
function changed(thumb) {
  if (!lastStillThumb) return 99;
  let d = 0; for (let i = 0; i < thumb.px.length; i++) d += Math.abs(thumb.px[i] - lastStillThumb.px[i]);
  return d / thumb.px.length;
}
async function maybeStill() {
  const v = $("preview");
  if (!v.videoWidth) return;
  const g = grayAt(v, 320), s = sharpness(g);
  if (++qualityTick % 2 === 0) {        // image quality hints for spoken guidance (server rate-limits them)
    const q = brightness(g);
    sendJSON({ type: "quality", sharp: Math.round(s), bright: Math.round(q.bright), glare: +q.glare.toFixed(3) }, () => stats.qualitySent++);
  }
  const forced = forceStill;
  if (!forced && (!localeConfirmed || stillsInFlight >= STILLS_IN_FLIGHT_MAX || Date.now() - lastStillAt < STILL_MIN_GAP_MS)) return;
  if (!forced && backlog >= BACKLOG_MAX) {
    stats.stillsSkippedBacklog++; $("captureStatus").textContent = "Hold this view — still reading earlier photos."; return;
  }
  sharpHistory.push(s); if (sharpHistory.length > 20) sharpHistory.shift();
  const median = [...sharpHistory].sort((a, b) => a - b)[sharpHistory.length >> 1];
  if (!forced && (s < 30 || s < 0.7 * median)) { stats.stillsSkippedBlur++; return; }
  const thumb = grayAt(v, 32);
  if (!forced && changed(thumb) < 10) { stats.stillsSkippedSame++; return; }
  forceStill = false;
  const c = document.createElement("canvas"); c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext("2d").drawImage(v, 0, 0);
  const blob = await new Promise((r) => c.toBlob(r, "image/jpeg", STILL_QUALITY));
  lastStillAt = Date.now(); lastStillThumb = thumb; stillsInFlight++;
  try {
    const f = await withRetry(() => { const form = new FormData(); form.append("file", blob, "still.jpg");
                                      return api(`/api/sweeps/${sweep.id}/frames?source=camera_still`, { method: "POST", body: form }); });
    stats.stillsSent++; if (typeof f.pending === "number") backlog = f.pending;
    $("captureStatus").textContent = `Saved ${f.id} (${f.width}×${f.height}).`;
  } catch (e) { $("captureStatus").textContent = `Photo not saved: ${e.message}`; }
  finally { stillsInFlight--; }
}

// ---------- fallback controls ----------
async function confirmLocale() {
  const country = $("country").value; if (!country) return;
  try {
    const s = await api(`/api/sweeps/${sweep.id}/locale`, { method: "POST", json: { country } });
    localeConfirmed = true;
    $("captureStatus").textContent = `Prices in ${s.currency}.` + (s.pricing_configured ? "" : " Price sources for this country are not configured yet.");
  } catch (e) { alert(e.message); }
}
async function sendPhoto(file) {
  const form = new FormData(); form.append("file", file, "frame.jpg");
  try { const f = await api(`/api/sweeps/${sweep.id}/frames`, { method: "POST", body: form }); $("captureStatus").textContent = `Saved ${f.id}.`; poll(); }
  catch (e) { $("captureStatus").textContent = e.message; }
}
async function fixtureFrame() {
  try { const f = await api(`/api/sweeps/${sweep.id}/frames/fixture`, { method: "POST" }); $("captureStatus").textContent = `Saved ${f.id} (fixture image).`; poll(); }
  catch (e) { $("captureStatus").textContent = e.message; }
}
function sendText(e) {
  e.preventDefault(); const text = $("textInput").value.trim(); if (!text) return;
  if (ws && ws.readyState === WebSocket.OPEN) { ws.send(JSON.stringify({ type: "text", text })); $("textInput").value = ""; }
  else $("captureStatus").textContent = "Start the call first to talk to the assistant.";
}

async function finish() {
  if (finishing) return;                 // repeated Finish (button + voice) never starts twice
  finishing = true;
  $("finishBtn").disabled = true;
  try {
    // stop the camera; keep the call open so the assistant can read the final summary from the packet
    clearInterval(frameTimer); clearInterval(stillTimer);
    if (!ws || ws.readyState !== WebSocket.OPEN) stopMedia();
    await api(`/api/sweeps/${sweep.id}/finish`, { method: "POST" });
    $("packetPanel").hidden = false; $("packetStatus").textContent = "Building your claim packet…";
    poll();
  } catch (e) { finishing = false; $("finishBtn").disabled = false; alert(e.message); }
}

// ---------- inventory ----------
function render(s) {
  const books = s.books || [];
  if (s.country) localeConfirmed = true;
  const identified = books.filter((b) => b.status === "identified").length;
  if (typeof s.pending_frames === "number") backlog = s.pending_frames;
  $("counts").textContent = `${books.length} books · ${identified} identified · ${s.pending_frames} photo(s) reading`;
  const wall = (s.frames || []).filter(f => f.wall_feedback).at(-1);
  const coverage = s.inventory?.measurement_coverage;
  const measurements = [];
  if (coverage?.books) measurements.push(`Spine dimensions available for ${coverage.measured} of ${coverage.books} books.`);
  if (s.status === "capturing" && Object.values(s.inventory?.regions || {}).some(
      region => Object.keys(region.withheld_books || {}).length > 0)) {
    measurements.push("The card hides some spine ends. Remove the card and your hand, then keep the same row in view until a new photo is saved.");
  }
  if (wall) measurements.push(`${wall.id}: ${wall.wall_feedback}`);
  $("measurementStatus").textContent = measurements.join(" ");
  $("measurementStatus").hidden = measurements.length === 0;
  $("frames").innerHTML = (s.frames || []).slice(-12).map((f) =>
    `<li>${esc(f.id)} · ${esc(f.status)}${f.spines != null ? ` · ${f.spines} spines` : ""}${f.error ? ` · ${esc(f.error)}` : ""}</li>`).join("");
  $("books").innerHTML = books.map((b) =>
    `<li><span class="status ${esc(b.status)}">${esc(b.status)}</span><span class="spine">${esc(b.observed?.visible_text || "(no readable text)")}</span>` +
    (b.title ? ` → <b>${esc(b.title)}</b>${b.author ? ` · ${esc(b.author)}` : ""}` : "") +
    ` <span class="muted">${esc(b.id)} · ${esc(b.frame_id)} #${esc(b.position)}</span></li>`).join("");
  if (s.status !== "capturing") $("packetPanel").hidden = false;
  if (s.packet?.ready) {
    $("packetStatus").textContent = `Packet ready ${s.timings?.finish_to_packet_s ?? "?"} s after Finish.`;
    $("reportLink").href = `/api/sweeps/${s.id}/packet/report.html`; $("zipLink").href = `/api/sweeps/${s.id}/packet.zip`;
    $("packetLinks").hidden = false;
  } else if (s.packet && !s.packet.ready) $("packetStatus").textContent = `Packet failed: ${s.packet.error}`;
}
async function poll() {
  clearTimeout(pollTimer);
  try {
    const s = await api(`/api/sweeps/${sweep.id}`); render(s);
    if (!(s.packet && s.packet.ready)) pollTimer = setTimeout(poll, s.status === "capturing" ? 2000 : 1000);
  } catch (e) { pollTimer = setTimeout(poll, 4000); }
}

// ---------- wiring ----------
$("startLive").onclick = () => start("live");
$("startFixture").onclick = () => start("fixture");
$("callBtn").onclick = startCall;
$("finishBtn").onclick = finish;
$("confirmLocale").onclick = confirmLocale;
$("frameInput").onchange = (e) => { if (e.target.files[0]) sendPhoto(e.target.files[0]); e.target.value = ""; };
$("fixtureFrame").onclick = fixtureFrame;
$("snapBtn").onclick = () => { forceStill = true; maybeStill(); };
$("textForm").onsubmit = sendText;
async function saveScale() {
  const num = (id) => { const v = parseFloat($(id).value); return Number.isFinite(v) ? v : null; };
  try { const r = await api(`/api/sweeps/${sweep.id}/scale`, { method: "POST", json: { square_mm: num("squareMm"), card_long_mm: num("cardLongMm"),
                                                                                        paper_w_mm: num("paperW"), paper_h_mm: num("paperH") } });
        $("captureStatus").textContent = [r.square_mm ? `Scale card square saved: ${r.square_mm} mm.` : "",
                                          r.card_long_mm ? `Plain card long side saved: ${r.card_long_mm} mm.` : "",
                                          r.paper_mm ? `Wall page saved: ${r.paper_mm[0]} × ${r.paper_mm[1]} mm.` : ""].join(" ").trim(); }
  catch (err) { $("captureStatus").textContent = err.message; }
}
$("scaleForm").onsubmit = (e) => { e.preventDefault(); saveScale(); };
// Sizes can come in the link, typed by the operator: ?page=210x297 (wall page width x height, mm), ?card=85.6 (plain
// card long side, mm), ?square=29.6 (printed card square, mm). They fill the boxes and are saved for each sweep.
const prefilled = (() => {
  const q = new URLSearchParams(location.search), ok = (v) => v !== null && Number.isFinite(parseFloat(v));
  const page = (q.get("page") || "").toLowerCase().split(/[x×*]/);
  let any = false;
  if (page.length === 2 && ok(page[0]) && ok(page[1])) { $("paperW").value = page[0]; $("paperH").value = page[1]; any = true; }
  if (ok(q.get("card"))) { $("cardLongMm").value = q.get("card"); any = true; }
  if (ok(q.get("square"))) { $("squareMm").value = q.get("square"); any = true; }
  return any;
})();
const _start = start;
start = async (mode) => { await _start(mode); if (prefilled && sweep) saveScale(); };
fetch("/api/health").then((r) => r.json()).then((h) => { $("accessRow").hidden = !h.access_required; }).catch(() => {});
try {   // resume after a reload in the same tab (the call itself must be restarted by a tap)
  const saved = JSON.parse(sessionStorage.getItem("lccaSweep") || "null");
  // a finished sweep is not resumed: its call cannot restart (the server refuses it), so the page starts fresh
  if (saved) { sweep = saved; api(`/api/sweeps/${sweep.id}`).then((s) => {
                 if (s.status !== "capturing") { sessionStorage.removeItem("lccaSweep"); sweep = null; return; }
                 showSweep(); render(s); poll(); if (prefilled) saveScale(); })
                                                     .catch(() => { sessionStorage.removeItem("lccaSweep"); sweep = null; }); }
} catch (_) {}
