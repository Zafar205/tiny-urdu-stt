// Runs in a Web Worker: downloads the model once, keeps it in the browser's Cache Storage, and turns audio into Urdu text.
importScripts("assets/manifest.js?v=3", "vendor/ort.wasm.min.js");
const SR = 16000, NFFT = 400, HOP = 160, NBIN = NFFT / 2 + 1, CHUNK_SEC = 25, STORE = "urdu-model";
let session = null, meta = null, fb = null, COS = null, SIN = null, WIN = null, LM = null;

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

function unblob(buf) {                       // [u32 header length][JSON][data]
  const n = new DataView(buf).getUint32(0, true);
  return [JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))), 4 + n];
}
function expandModel(buf) {                  // float16 weights -> the original float32 ONNX file
  const [h, o] = unblob(buf), src = new Uint8Array(buf), out = new Uint8Array(h.size), n = h.halfBytes / 2;
  const table = new Float32Array(65536);
  for (let i = 0; i < 65536; i++) { const s = i & 0x8000 ? -1 : 1, e = (i >> 10) & 31, m = i & 1023; table[i] = e ? s * 2 ** (e - 15) * (1 + m / 1024) : s * 2 ** -14 * (m / 1024); }
  let k = 0, r = o + h.halfBytes, p = 0;
  for (const [s, e] of h.ranges) {
    out.set(src.subarray(r, r + s - p), p); r += s - p;
    const w = new Float32Array((e - s) / 4); for (let i = 0; i < w.length; i++, k++) w[i] = table[(src[o + k] << 8) | src[o + n + k]];
    out.set(new Uint8Array(w.buffer), s); p = e;
  }
  out.set(src.subarray(r), p);
  return [out, h.meta];
}

async function load() {
  const A = self.ASSETS, store = await openStore(), total = Object.values(A).reduce((s, a) => s + a.bytes, 0);
  const urls = new Set(Object.values(A).map((a) => new URL(a.url, self.location.href).href));
  let got = 0;
  const parts = await Promise.all(["runtime", "speech", "lm"].map((k) => getAsset(A[k], store, (n) => { got += n; postMessage({ type: "progress", got, total }); })));
  if (store) for (const q of await store.keys()) if (!urls.has(q.url)) await store.delete(q);      // drop older model versions
  postMessage({ type: "starting" });
  const [wasm, speech, lm] = await Promise.all(parts.map((p) => gunzip(p.buf)));
  let model; [model, meta] = expandModel(speech);
  ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = wasm;
  ort.env.wasm.wasmPaths = { mjs: new URL("vendor/ort-wasm-simd-threaded.mjs", self.location.href).href };
  session = await ort.InferenceSession.create(model, { executionProviders: ["wasm"] });
  fb = meta.mel_fb.map((r) => Float32Array.from(r));
  WIN = new Float32Array(NFFT); COS = new Float32Array(NBIN * NFFT); SIN = new Float32Array(NBIN * NFFT);
  for (let n = 0; n < NFFT; n++) WIN[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / NFFT);   // periodic Hann, like torch.hann_window
  for (let k = 0; k < NBIN; k++) for (let n = 0; n < NFFT; n++) { const a = (2 * Math.PI * k * n) / NFFT; COS[k * NFFT + n] = Math.cos(a); SIN[k * NFFT + n] = Math.sin(a); }
  const [m, off] = unblob(lm), T = { float32: Float32Array, uint32: Uint32Array, uint16: Uint16Array }, D = {};
  for (const [k, v] of Object.entries(m.layout)) D[k] = new T[v.dtype](lm, off + v.offset, v.length);
  LM = { ...m, A: D, id: new Map(m.words.map((w, i) => [w, i])), cache: new Map() };
  postMessage({ type: "ready", saved: parts.every((p) => p.saved), downloaded: got, total });
}

// ---- features: torch.stft(center=True, reflect pad) -> power -> mel (librosa slaney) -> log -> per-utterance mean/std norm
function logMel(x) {
  const pad = NFFT / 2, L = x.length, P = new Float32Array(L + 2 * pad);
  for (let i = 0; i < P.length; i++) {
    let j = i - pad;
    if (j < 0) j = -j; else if (j >= L) j = 2 * (L - 1) - j;
    P[i] = x[Math.min(Math.max(j, 0), L - 1)];
  }
  const T = Math.floor(L / HOP) + 1, M = meta.n_mels, feats = new Float32Array(T * M);
  const seg = new Float32Array(NFFT), pow = new Float32Array(NBIN);
  for (let t = 0; t < T; t++) {
    const o = t * HOP;
    for (let n = 0; n < NFFT; n++) seg[n] = P[o + n] * WIN[n];
    for (let k = 0; k < NBIN; k++) {
      let re = 0, im = 0; const b = k * NFFT;
      for (let n = 0; n < NFFT; n++) { re += seg[n] * COS[b + n]; im -= seg[n] * SIN[b + n]; }
      pow[k] = re * re + im * im;
    }
    for (let m = 0; m < M; m++) {
      let s = 0; const row = fb[m];
      for (let k = 0; k < NBIN; k++) s += row[k] * pow[k];
      feats[t * M + m] = Math.log(s + 1e-6);
    }
  }
  for (let m = 0; m < M; m++) {
    let mean = 0; for (let t = 0; t < T; t++) mean += feats[t * M + m]; mean /= T;
    let v = 0; for (let t = 0; t < T; t++) { const d = feats[t * M + m] - mean; v += d * d; }
    const std = Math.sqrt(v / T) + 1e-5;
    for (let t = 0; t < T; t++) feats[t * M + m] = (feats[t * M + m] - mean) / std;
  }
  return { feats, T };
}

function greedy(lp, T4, V) {
  let prev = -1, out = "";
  for (let t = 0; t < T4; t++) {
    let best = 0, bv = -Infinity;
    for (let v = 0; v < V; v++) { const x = lp[t * V + v]; if (x > bv) { bv = x; best = v; } }
    if (best !== prev && best !== 0) out += meta.vocab[best];
    prev = best;
  }
  return out.replace(/\s+/g, " ").trim();
}

function bsearch(arr, lo, hi, x) { while (lo < hi) { const mid = (lo + hi) >> 1; if (arr[mid] < x) lo = mid + 1; else hi = mid; } return lo < arr.length && arr[lo] === x ? lo : -1; }
function lmLogp(u, v, w) {             // ids (or -1 for unknown words); natural log p(w | u v)
  const key = u * 1e10 + v * 1e5 + w, hit = LM.cache.get(key); if (hit !== undefined) return hit;
  const { A, W, D2, D3 } = LM;
  const p1 = w >= 0 ? A.p1[w] : LM.p_unk;
  let p2 = p1;
  if (v >= 0 && A.t2[v] > 0) {
    let c = 0; if (w >= 0) { const i = bsearch(A.b_w, A.b_off[v], A.b_off[v + 1], w); if (i >= 0) c = A.b_c[i]; }
    p2 = Math.max(c - D2, 0) / A.t2[v] + (D2 * A.ty2[v] / A.t2[v]) * p1;
  }
  let p3 = p2;
  if (u >= 0 && v >= 0) {
    const ci = bsearch(A.c_key, 0, A.c_key.length, u * W + v);
    if (ci >= 0) {
      let c = 0; if (w >= 0) { const i = bsearch(A.t_w, A.c_off[ci], A.c_off[ci + 1], w); if (i >= 0) c = A.t_c[i]; }
      p3 = Math.max(c - D3, 0) / A.c_tot[ci] + (D3 * A.c_ty[ci] / A.c_tot[ci]) * p2;
    }
  }
  const r = Math.log(p3); LM.cache.set(key, r); return r;
}
const wid = (w) => (LM.id.has(w) ? LM.id.get(w) : -1);
function wordLM(prev, w) {
  const u = prev.length >= 2 ? wid(prev[prev.length - 2]) : LM.bos, v = prev.length >= 1 ? wid(prev[prev.length - 1]) : LM.bos;
  return lmLogp(u, v, w === "</s>" ? LM.eos : wid(w));
}
const NEG = -1e30;
function lae(a, b) { if (a < b) { const t = a; a = b; b = t; } return b <= NEG ? a : a + Math.log1p(Math.exp(b - a)); }
const splitWords = (s) => s.split(" ").filter(Boolean);
function beamDecode(lp, T4, V) {
  const { alpha, beta, beam, topk } = LM, vocab = meta.vocab;
  let beams = new Map([["", [0, NEG, 0]]]);
  const idx = Array.from({ length: V }, (_, i) => i);
  for (let t = 0; t < T4; t++) {
    const o = t * V, row = (i) => lp[o + i];
    const cand = idx.slice().sort((a, b) => row(b) - row(a)).slice(0, topk);
    const nxt = new Map();
    const add = (p, pb, pnb, lms) => { const e = nxt.get(p); if (!e) nxt.set(p, [pb, pnb, lms]); else { e[0] = lae(e[0], pb); e[1] = lae(e[1], pnb); e[2] = lms; } };
    for (const [pfx, [pb, pnb, lms]] of beams) {
      const tot = lae(pb, pnb);
      add(pfx, tot + row(0), NEG, lms);
      const last = pfx ? pfx[pfx.length - 1] : "";
      for (const c of cand) {
        if (c === 0) continue;
        const ch = vocab[c], p = row(c); let base;
        if (ch === last) { add(pfx, NEG, pnb + p, lms); base = pb + p; } else base = tot + p;
        if (ch === " ") {
          if (!pfx || last === " ") continue;
          const ws = splitWords(pfx);
          add(pfx + " ", NEG, base, lms + alpha * wordLM(ws.slice(0, -1), ws[ws.length - 1]) + beta);
        } else add(pfx + ch, NEG, base, lms);
      }
    }
    beams = new Map([...nxt.entries()].sort((a, b) => (lae(b[1][0], b[1][1]) + b[1][2]) - (lae(a[1][0], a[1][1]) + a[1][2])).slice(0, beam));
  }
  let best = "", bs = -Infinity;
  for (const [pfx, [pb, pnb, lms]] of beams) {
    const ws = splitWords(pfx); let s = lae(pb, pnb) + lms;
    if (pfx && !pfx.endsWith(" ")) s += alpha * wordLM(ws.slice(0, -1), ws[ws.length - 1]) + beta;
    s += alpha * wordLM(ws, "</s>");
    if (s > bs) { bs = s; best = pfx; }
  }
  return best.replace(/\s+/g, " ").trim();
}

// ---- long audio is cut at quiet points, because the model was trained on clips under 28 s
function pieces(x) {
  const out = [], max = CHUNK_SEC * SR; let s = 0;
  while (x.length - s > max) {
    let best = s + max, low = Infinity;
    for (let i = s + max - 6 * SR; i < s + max - 1600; i += 800) { let e = 0; for (let j = i; j < i + 1600; j++) e += x[j] * x[j]; if (e < low) { low = e; best = i + 800; } }
    out.push(x.subarray(s, best)); s = best;
  }
  if (x.length - s >= 1600) out.push(x.subarray(s));
  return out;
}
async function transcribe(id, audio) {
  const t0 = performance.now(), P = pieces(audio), done = [], raw = [];
  for (const [i, p] of P.entries()) {
    const { feats, T } = logMel(p);
    const { logprobs: lp } = await session.run({ feats: new ort.Tensor("float32", feats, [1, T, meta.n_mels]) });
    const [, T4, V] = lp.dims, g = greedy(lp.data, T4, V);
    raw.push(g);
    if (g.replace(/ /g, "").length > 1) done.push(beamDecode(lp.data, T4, V));   // silence gives a stray letter that the LM would turn into a word
    if (LM.cache.size > 400000) LM.cache.clear();
    if (i < P.length - 1) postMessage({ type: "partial", id, text: done.join(" ") });
  }
  postMessage({ type: "result", id, text: done.join(" "), raw: raw.join(" "), ms: performance.now() - t0, sec: audio.length / SR });
}

let queue = Promise.resolve();
onmessage = ({ data }) => {
  if (data.type === "load") load().catch((e) => postMessage({ type: "load-error", message: String(e && e.message || e) }));
  if (data.type === "transcribe") queue = queue.then(() => transcribe(data.id, data.audio)).catch((e) => postMessage({ type: "error", id: data.id, message: String(e && e.message || e) }));
};
