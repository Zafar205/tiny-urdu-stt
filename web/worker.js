// Runs in a Web Worker: downloads the model once, keeps it in the browser's Cache Storage, and turns audio into Urdu text.
importScripts("assets/tinyasr.js?v=4", "tinyasr.js?v=4");
const SR = 16000, STORE = "urdu-model";
let recognize = null;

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
  const engine = WebAssembly.validate(RELAXED) ? "relaxed" : "engine";
  const A = [self.ASSETS[engine], self.ASSETS.model, self.ASSETS.vad], store = await openStore(), total = A.reduce((s, a) => s + a.bytes, 0);
  const urls = new Set(Object.values(self.ASSETS).map((a) => new URL(a.url, self.location.href).href));
  let got = 0;
  const parts = await Promise.all(A.map((a) => getAsset(a, store, (n) => { got += n; postMessage({ type: "progress", got, total }); })));
  if (store) for (const q of await store.keys()) if (!urls.has(q.url)) await store.delete(q);      // drop older model versions
  postMessage({ type: "starting" });
  const [wasm, model, vad] = await Promise.all(parts.map((p) => gunzip(p.buf)));
  recognize = await createTinyASR(wasm, new Uint8Array(model), new Uint8Array(vad));
  postMessage({ type: "ready", saved: parts.every((p) => p.saved), downloaded: got, total, engine });
}

function transcribe(id, audio) {
  const t0 = performance.now(), text = recognize(audio, (t) => postMessage({ type: "partial", id, text: t }));
  postMessage({ type: "result", id, text, ms: performance.now() - t0, sec: audio.length / SR });
}

let queue = Promise.resolve();
onmessage = ({ data }) => {
  if (data.type === "load") load().catch((e) => postMessage({ type: "load-error", message: String(e && e.message || e) }));
  if (data.type === "transcribe") queue = queue.then(() => transcribe(data.id, data.audio)).catch((e) => postMessage({ type: "error", id: data.id, message: String(e && e.message || e) }));
};
