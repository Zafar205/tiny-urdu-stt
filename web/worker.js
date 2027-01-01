// Runs in a Web Worker: downloads the model once, keeps it in the browser's Cache Storage, and turns audio into Urdu text.
importScripts("assets/tinyasr.js?v=7", "tinyasr.js?v=7");
const SR = 16000, STORE = "urdu-model";
let engine = null, live = null;

// ---- download once, then always read from the browser's storage
async function gunzip(buf) { return new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer(); }
async function sha256(buf) { return [...new Uint8Array(await crypto.subtle.digest("SHA-256", buf))].map((x) => x.toString(16).padStart(2, "0")).join(""); }
async function openStore() { try { return await caches.open(STORE); } catch { return null; } }     // null: storage blocked, still works without saving

async function getAsset(a, store, onBytes) {
  const url = new URL(a.url, self.location.href).href, hit = store && await store.match(url);
  if (hit) { const b = await hit.arrayBuffer(); if (b.byteLength === a.bytes) return { buf: b, saved: true }; await store.delete(url); }
  onBytes(0);                                                        // tell the page a download is starting
  const res = await fetch(url, { cache: "no-store" });               // our own copy is the only one we keep
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const parts = [], rd = res.body.getReader();
  for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); onBytes(value.length); }
  const buf = await new Blob(parts).arrayBuffer();
  if (await sha256(buf) !== a.sha256) throw new Error("The download was incomplete");
  let saved = false;
  if (store) try { await store.put(url, new Response(buf.slice(0), { headers: { "Content-Type": "application/octet-stream" } })); saved = true; } catch { /* storage full or private window */ }
  return { buf, saved };
}

// A tiny module using relaxed SIMD: browsers that accept it get the faster engine
const RELAXED = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 15, 1, 13, 0, 65, 1, 253, 15, 65, 2, 253, 15, 253, 128, 2, 11]);

async function load() {
  const kind = WebAssembly.validate(RELAXED) ? "relaxed" : "engine";
  const A = [self.ASSETS[kind], self.ASSETS.model, self.ASSETS.vad], store = await openStore(), total = A.reduce((s, a) => s + a.bytes, 0);
  const urls = new Set(Object.values(self.ASSETS).map((a) => new URL(a.url, self.location.href).href));
  let got = 0;
  const parts = await Promise.all(A.map((a) => getAsset(a, store, (n) => { got += n; postMessage({ type: "progress", got, total }); })));
  if (store) for (const q of await store.keys()) if (!urls.has(q.url)) await store.delete(q);      // drop older model versions
  postMessage({ type: "starting" });
  const [wasm, model, vad] = await Promise.all(parts.map((p) => gunzip(p.buf)));
  engine = await createTinyASR(wasm, new Uint8Array(model), new Uint8Array(vad));
  postMessage({ type: "ready", saved: parts.every((p) => p.saved), downloaded: got, total, engine: kind });
}

function transcribe(id, audio) {
  const t0 = performance.now(), text = engine.transcribe(audio, (t) => postMessage({ type: "partial", id, text: t }));
  postMessage({ type: "result", id, text, ms: performance.now() - t0, sec: audio.length / SR });
}

// ---- live: sound arrives while the person speaks. If this device falls behind, waiting pieces are joined and done together.
function liveStart(id) { if (live) live.s.cancel(); live = { id, s: engine.live(), wait: [], all: [], timer: 0, ms: 0 }; }
function liveAudio(id, a) { if (!live || live.id !== id) return; live.wait.push(a); live.all.push(a); if (!live.timer) live.timer = setTimeout(liveStep, 0); }
function join(list) { const o = new Float32Array(list.reduce((n, a) => n + a.length, 0)); let p = 0; for (const a of list) { o.set(a, p); p += a.length; } return o; }
function liveStep() {
  const L = live; if (!L) return; L.timer = 0; if (!L.wait.length) return;
  const t0 = performance.now(), r = L.s.push(join(L.wait.splice(0))); L.ms += performance.now() - t0;
  postMessage({ type: "live", id: L.id, ...r });
}
function liveStop(id) {
  const L = live; if (!L || L.id !== id) return; const t0 = performance.now();
  clearTimeout(L.timer); liveStep(); let text = L.s.finish(); live = null;
  const audio = join(L.all); if (!text && audio.length) text = engine.transcribe(audio);      // nothing heard live: one more try with the whole recording
  postMessage({ type: "result", id, text, ms: performance.now() - t0, sec: audio.length / SR, live: true, busy: L.ms / (audio.length / SR * 1000) });
}

let queue = Promise.resolve();
onmessage = ({ data }) => {
  const id = data.id;
  try {
    if (data.type === "live-start") liveStart(id);
    if (data.type === "live-audio") liveAudio(id, data.audio);
    if (data.type === "live-stop") liveStop(id);
    if (data.type === "live-cancel" && live) { live.s.cancel(); clearTimeout(live.timer); live = null; }
  } catch (e) { live = null; postMessage({ type: "live-error", id, message: String(e && e.message || e) }); }
  if (data.type === "load") load().catch((e) => postMessage({ type: "load-error", message: String(e && e.message || e) }));
  if (data.type === "transcribe") queue = queue.then(() => transcribe(data.id, data.audio)).catch((e) => postMessage({ type: "error", id: data.id, message: String(e && e.message || e) }));
};
