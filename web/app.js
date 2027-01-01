// Page logic: recording, playback and the board. The model itself runs in worker.js.
const $ = (id) => document.getElementById(id);
const SR = 16000, MAX_REC = 120, MAX_FILE = 600, mb = (n) => (n / 1e6).toFixed(1);
const board = $("board"), out = $("text"), note = $("note"), rec = $("rec");
let ready = false, job = 0, playUrl = null;

const say = (t, bad = false) => { note.textContent = t; note.classList.toggle("bad", bad); };
function setState(s) {          // loading | empty | recording | working | done. Nothing can be used until the model is ready.
  board.dataset.state = s;
  rec.disabled = out.disabled = !ready; $("pick").disabled = $("sample").disabled = !ready || s === "recording"; $("loading").hidden = ready;
}
function loading(text, sub) { $("loadtext").textContent = text; $("loadnote").textContent = sub; }
function showText(t) { out.value = t; fit(); const has = !!t.trim(); $("copy").hidden = $("clear").hidden = !has; }
function fit() { out.style.height = "auto"; out.style.height = out.scrollHeight + "px"; }

function showLive(done, open) {      // settled words are dark, words that may still change are grey
  const a = document.createElement("span"), b = document.createElement("span"); a.textContent = done && open ? done + " " : done; b.textContent = open; b.className = "open";
  $("live").replaceChildren(a, b); board.classList.toggle("speaking", !!(done || open)); $("live").scrollTop = $("live").scrollHeight;
}

let timer = 0;
function watch(sec) { clearTimeout(timer); timer = setTimeout(failed, sec * 1000); }      // never wait in silence: no news for this long means it is stuck
function failed() {
  clearTimeout(timer); worker.terminate(); retry = start; $("bar").hidden = true; $("retry").hidden = false;
  loading("The model didn't load", "Check your connection, then press Try again.");
}
// ---- model: downloaded once, then kept in this browser
let worker, retry = null;
function start() {
  retry = null; ready = false; $("bar").hidden = $("retry").hidden = true; setState("loading");
  loading("Checking for the model", "If it isn't in this browser yet, the 34 MB download starts by itself."); worker = new Worker("worker.js?v=7"); watch(20);
  worker.onmessage = ({ data: m }) => {
    if (!ready) watch(m.type === "starting" ? 90 : 30);
    if (m.type === "progress") {
      $("bar").hidden = false; $("bar").value = m.got / m.total;
      loading(`Downloading the model: ${Math.floor(100 * m.got / m.total)}%`, `The model isn't in this browser yet. ${mb(m.got)} of ${mb(m.total)} MB downloaded. Recording unlocks when it finishes.`);
    } else if (m.type === "starting") { $("bar").hidden = true; loading("Starting the model", "Almost ready."); }
    else if (m.type === "ready") {
      ready = true; clearTimeout(timer); setState("empty");
      $("model").textContent = m.saved ? "Model saved in this browser" : "Model ready. This browser didn't save it, so it will download again next time.";
      $("forget").hidden = !m.saved;
      window.__model = m;
    } else if (m.type === "load-error") {
      console.error(m.message); failed();
    } else if (m.id !== job) return;
    else if (m.type === "partial") showText(m.text);
    else if (m.type === "live") showLive(m.done, m.open);
    else if (m.type === "live-error") { console.error(m.message); liveOn = false; }        // the whole recording is transcribed after Stop instead
    else if (m.type === "error") { setState("empty"); say("That recording couldn't be transcribed. Try a shorter one.", true); console.error(m.message); }
    else if (m.type === "result") {
      window.__last = m; setState(m.text ? "done" : "empty"); showText(m.text);
      if (m.text && m.live) say(`${m.sec.toFixed(1)} seconds of speech. You can edit the text.`);
      else say(m.text ? `${m.sec.toFixed(1)} seconds of audio, written in ${(m.ms / 1000).toFixed(1)} seconds. You can edit the text.`
                 : "Nothing was recognised. Please say it again, a little closer to the microphone.");
    }
  };
  worker.onerror = (e) => { e.preventDefault(); console.error(e.message); if (!ready) failed(); };      // the worker's own files didn't load
  worker.postMessage({ type: "load" });
}
$("retry").onclick = () => { if (retry) retry(); };
$("forget").onclick = async () => { await caches.delete("urdu-model"); $("forget").hidden = true; $("model").textContent = "Saved model removed. It will download again on your next visit."; };

function send(audio) { worker.postMessage({ type: "transcribe", id: job, audio }, [audio.buffer]); say("Writing"); }

// ---- audio
function readWav16k(ab) {          // 16 kHz mono PCM16 WAV: read samples exactly (no browser resampling)
  const dv = new DataView(ab);
  if (ab.byteLength < 44 || dv.getUint32(0, false) !== 0x52494646 || dv.getUint32(8, false) !== 0x57415645) return null;
  let p = 12, fmt = null;
  while (p + 8 <= ab.byteLength) {
    const id = dv.getUint32(p, false), size = dv.getUint32(p + 4, true);
    if (id === 0x666d7420) fmt = { ch: dv.getUint16(p + 10, true), sr: dv.getUint32(p + 12, true), bits: dv.getUint16(p + 22, true), tag: dv.getUint16(p + 8, true) };
    else if (id === 0x64617461) {
      if (!fmt || fmt.tag !== 1 || fmt.ch !== 1 || fmt.sr !== SR || fmt.bits !== 16) return null;
      const n = Math.min(size, ab.byteLength - p - 8) >> 1, out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = dv.getInt16(p + 8 + 2 * i, true) / 32768;
      return out;
    }
    p += 8 + size + (size & 1);
  }
  return null;
}

async function toMono16k(ab) {
  const direct = readWav16k(ab); if (direct) return direct.slice(0, MAX_FILE * SR);
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  let buf; try { buf = await ctx.decodeAudioData(ab); } finally { ctx.close(); }
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(Math.min(buf.duration, MAX_FILE) * SR)), SR);
  const src = off.createBufferSource(); src.buffer = buf; src.connect(off.destination); src.start();
  return (await off.startRendering()).getChannelData(0).slice();
}
async function use(blob) {
  if (!ready) return;
  job++; const mine = job; showText(""); setState("working"); say("Reading the audio");
  if (playUrl) URL.revokeObjectURL(playUrl);
  playUrl = URL.createObjectURL(blob); $("player").src = playUrl; $("player").hidden = false;
  let audio;
  try { audio = await toMono16k(await blob.arrayBuffer()); }
  catch { if (mine === job) { setState("empty"); $("player").hidden = true; say("That file couldn't be read. Try an MP3, M4A or WAV file.", true); } return; }
  if (mine !== job) return;
  if (audio.length < SR * 0.4) { setState("empty"); say("That was too short. Record at least one second.", true); return; }
  send(audio);
}

// ---- recording, with the voice drawn in the text field
let mr = null, stopDraw = null, liveOn = false;
async function listen(stream, id) {      // send the microphone to the model while the person speaks; returns a function that ends it
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  try {
    await ctx.audioWorklet.addModule("mic.js?v=7"); await ctx.resume();
    const src = ctx.createMediaStreamSource(stream), node = new AudioWorkletNode(ctx, "mic", { numberOfOutputs: 1 }); let ended;
    const end = new Promise((r) => { ended = r; });
    node.port.onmessage = ({ data: a }) => { if (!a) ended(); else if (a.length) worker.postMessage({ type: "live-audio", id, audio: a }, [a.buffer]); };
    worker.postMessage({ type: "live-start", id }); src.connect(node); node.connect(ctx.destination);      // the node is silent
    return async () => { node.port.postMessage("end"); await Promise.race([end, new Promise((r) => setTimeout(r, 500))]); ctx.close(); };
  } catch (e) { ctx.close(); throw e; }
}
function draw(stream) {
  const cv = $("wave"), g = cv.getContext("2d"), ctx = new (window.AudioContext || window.webkitAudioContext)(), an = ctx.createAnalyser();
  an.fftSize = 1024; ctx.createMediaStreamSource(stream).connect(an);
  const buf = new Float32Array(an.fftSize), levels = [], r = Math.min(devicePixelRatio || 1, 2); let raf, last = 0;
  cv.width = cv.clientWidth * r; cv.height = cv.clientHeight * r;
  const ink = getComputedStyle(document.documentElement).getPropertyValue("--accent");
  const step = (t) => {
    raf = requestAnimationFrame(step); if (t - last < 45) return; last = t;
    an.getFloatTimeDomainData(buf); let e = 0; for (const v of buf) e += v * v;
    levels.unshift(Math.min(1, Math.sqrt(e / buf.length) * 7)); const gap = 7 * r, n = Math.ceil(cv.width / gap); levels.length = Math.min(levels.length, n);
    g.clearRect(0, 0, cv.width, cv.height); g.fillStyle = ink;
    levels.forEach((l, i) => { const h = Math.max(2 * r, l * cv.height), x = cv.width - (i + 1) * gap; g.beginPath(); g.roundRect ? g.roundRect(x, (cv.height - h) / 2, 4 * r, h, 2 * r) : g.rect(x, (cv.height - h) / 2, 4 * r, h); g.fill(); });   // new sound enters at the right
  };
  raf = requestAnimationFrame(step);
  return () => { cancelAnimationFrame(raf); ctx.close(); };
}
rec.onclick = async () => {
  if (mr && mr.state === "recording") { mr.stop(); return; }
  if (!navigator.mediaDevices || !window.MediaRecorder) { say("This browser can't record. Choose an audio file instead.", true); return; }
  let stream; rec.disabled = true;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } }); }
  catch (e) { say(e.name === "NotAllowedError" ? "Microphone access is blocked. Allow it in your browser's site settings, then press Record." : "No microphone was found. Connect one, or choose an audio file.", true); return; }
  finally { rec.disabled = false; }
  const chunks = [], t0 = Date.now(), mine = ++job; $("player").pause(); showLive("", "");
  let stopLive = null; const starting = listen(stream, mine).then((f) => { stopLive = f; liveOn = true; }, (e) => { console.error(e); liveOn = false; });
  mr = new MediaRecorder(stream); mr.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  const clock = () => { const s = Math.floor((Date.now() - t0) / 1000); $("time").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; if (s >= MAX_REC) mr.stop(); };
  const tick = setInterval(clock, 250);
  mr.onstop = async () => {
    clearInterval(tick); stopDraw(); rec.disabled = true; await starting; if (stopLive) await stopLive(); rec.disabled = !ready; stream.getTracks().forEach((t) => t.stop()); rec.setAttribute("aria-pressed", "false"); $("reclabel").textContent = "Record";
    const blob = new Blob(chunks, { type: mr.mimeType });
    if (!liveOn || mine !== job) { worker.postMessage({ type: "live-cancel" }); if (mine === job) use(blob); return; }
    if (playUrl) URL.revokeObjectURL(playUrl);
    playUrl = URL.createObjectURL(blob); $("player").src = playUrl; $("player").hidden = false;
    setState("working"); say("Finishing the last words"); worker.postMessage({ type: "live-stop", id: mine });
  };
  showText(""); $("player").hidden = true; setState("recording"); rec.setAttribute("aria-pressed", "true"); $("reclabel").textContent = "Stop"; clock(); say("Listening. Grey words can still change, black words are final. Press Stop when you finish.");
  stopDraw = draw(stream); mr.start(1000);
  if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});   // ask the browser not to clear the model
};

$("pick").onclick = () => $("file").click();
$("file").onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) use(f); };
$("sample").onclick = async () => { try { use(await (await fetch("assets/sample.wav")).blob()); } catch { say("The sample didn't load. Check your connection.", true); } };
$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText(out.value); } catch { out.select(); document.execCommand("copy"); }
  $("copy").textContent = "Copied"; setTimeout(() => ($("copy").textContent = "Copy text"), 1600);
};
$("clear").onclick = () => { job++; showText(""); $("player").hidden = true; setState("empty"); say(""); rec.focus(); };
out.oninput = fit; addEventListener("resize", fit);
addEventListener("dragover", (e) => e.preventDefault());
addEventListener("drop", (e) => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f && !(mr && mr.state === "recording")) use(f); });

if (window.Worker && window.WebAssembly && window.DecompressionStream && window.crypto && crypto.subtle) start();
else { setState("loading"); loading("This browser can't run the model", "Update it, or open the page in Chrome, Edge, Firefox or Safari."); }
if ("serviceWorker" in navigator) navigator.serviceWorker.register("sw.js").catch(() => {});
