// Tiny Urdu ASR in the browser: log-mel front end (same as the PyTorch LogMel) + ONNX Conformer-CTC + greedy CTC decoding.
const $ = (id) => document.getElementById(id);
const SR = 16000, NFFT = 400, HOP = 160, NBIN = NFFT / 2 + 1, MAX_SEC = 60;
let session = null, meta = null, fb = null, COS = null, SIN = null, WIN = null;

function setStatus(t) { $("status").textContent = t; }

async function init() {
  try {
    ort.env.wasm.numThreads = 1;
    meta = await (await fetch("model/meta.json")).json();
    fb = meta.mel_fb.map((r) => Float32Array.from(r));
    WIN = new Float32Array(NFFT); COS = new Float32Array(NBIN * NFFT); SIN = new Float32Array(NBIN * NFFT);
    for (let n = 0; n < NFFT; n++) WIN[n] = 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / NFFT);   // periodic Hann, like torch.hann_window
    for (let k = 0; k < NBIN; k++) for (let n = 0; n < NFFT; n++) {
      const a = (2 * Math.PI * k * n) / NFFT; COS[k * NFFT + n] = Math.cos(a); SIN[k * NFFT + n] = Math.sin(a);
    }
    setStatus("Loading model (18 MB)…");
    session = await ort.InferenceSession.create("model/student.onnx", { executionProviders: ["wasm"] });
    $("rec").disabled = false; $("rec").textContent = "● Record"; $("selftest").disabled = false;
    setStatus(`Model ready · ${(meta.params / 1e6).toFixed(2)}M parameters · loading language model…`);
    try { await loadLM(); $("uselm").disabled = false; setStatus(`Ready · ${(meta.params / 1e6).toFixed(2)}M-parameter model + 3-gram language model (${LM.W.toLocaleString()} words)`); }
    catch (e) { $("uselm").checked = false; setStatus("Model ready (language model failed to load: " + e + ")"); }
  } catch (e) { setStatus("Failed to load model: " + e); console.error(e); }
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

// ---- 3-gram word LM (interpolated Kneser-Ney, built from teacher transcripts) + CTC prefix beam search (same as the Python decoder)
let LM = null;
async function loadLM() {
  const [m, bin] = await Promise.all([fetch("model/lm_meta.json").then((r) => r.json()), fetch("model/lm.bin").then((r) => r.arrayBuffer())]);
  const T = { float32: Float32Array, uint32: Uint32Array, uint16: Uint16Array }, A = {};
  for (const [k, v] of Object.entries(m.layout)) A[k] = new T[v.dtype](bin, v.offset, v.length);
  LM = { ...m, A, id: new Map(m.words.map((w, i) => [w, i])), cache: new Map() };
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

async function transcribe(audio) {
  const t0 = performance.now();
  const { feats, T } = logMel(audio);
  const t1 = performance.now();
  const res = await session.run({ feats: new ort.Tensor("float32", feats, [1, T, meta.n_mels]) });
  const lp = res.logprobs, [, T4, V] = lp.dims;
  const text = greedy(lp.data, T4, V);
  const t2 = performance.now();
  const useLM = LM && $("uselm").checked;
  const text_lm = useLM ? beamDecode(lp.data, T4, V) : null;
  const t3 = performance.now(), dur = audio.length / SR;
  return { text, text_lm, dur, feat_ms: t1 - t0, model_ms: t2 - t1, lm_ms: t3 - t2, rtf: (t3 - t0) / 1000 / dur };
}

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

async function toMono16k(arrayBuffer) {
  const direct = readWav16k(arrayBuffer);
  if (direct) return direct.subarray(0, MAX_SEC * SR);
  const ctx = new (window.AudioContext || window.webkitAudioContext)();
  const buf = await ctx.decodeAudioData(arrayBuffer); ctx.close();
  const secs = Math.min(buf.duration, MAX_SEC);
  const off = new OfflineAudioContext(1, Math.max(1, Math.ceil(secs * SR)), SR);
  const src = off.createBufferSource(); src.buffer = buf; src.connect(off.destination); src.start(0, 0, secs);
  return (await off.startRendering()).getChannelData(0);
}

async function run(arrayBuffer, blobForPlayer) {
  try {
    setStatus("Transcribing…");
    if (blobForPlayer) { const p = $("player"); p.src = URL.createObjectURL(blobForPlayer); p.hidden = false; }
    const audio = await toMono16k(arrayBuffer);
    if (audio.length < SR * 0.3) { setStatus("Too short: record at least half a second."); return null; }
    const r = await transcribe(audio);
    const main = r.text_lm !== null ? r.text_lm : r.text;
    $("out").classList.toggle("empty", !main);
    $("out").textContent = main || "(no speech recognized)";
    $("alt").textContent = r.text_lm !== null ? "Without the language model: " + (r.text || "–") : "";
    $("meta").textContent = `${r.dur.toFixed(1)} s audio · features ${r.feat_ms.toFixed(0)} ms · model ${r.model_ms.toFixed(0)} ms` +
      (r.text_lm !== null ? ` · LM beam search ${r.lm_ms.toFixed(0)} ms` : "") + ` · ${(1 / r.rtf).toFixed(0)}× faster than real time`;
    setStatus("Done.");
    return r;
  } catch (e) { setStatus("Error: " + e); console.error(e); return null; }
}

// ---- recording
let recorder = null, chunks = [], tStart = 0, tick = null;
$("rec").onclick = async () => {
  if (recorder && recorder.state === "recording") { recorder.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
    recorder = new MediaRecorder(stream); chunks = [];
    recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    recorder.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop()); clearInterval(tick);
      $("rec").classList.remove("on"); $("rec").textContent = "● Record";
      const blob = new Blob(chunks, { type: recorder.mimeType });
      await run(await blob.arrayBuffer(), blob);
    };
    recorder.start(); tStart = Date.now();
    $("rec").classList.add("on"); $("rec").textContent = "■ Stop"; setStatus("Recording… speak Urdu");
    tick = setInterval(() => {
      const s = Math.floor((Date.now() - tStart) / 1000);
      $("timer").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
      if (s >= MAX_SEC) recorder.stop();
    }, 250);
  } catch (e) { setStatus("Microphone not available: " + e.message); }
};

$("file").onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  await run(await f.arrayBuffer(), f); e.target.value = "";
};

// ---- self-test: bundled benchmark clip vs the PyTorch transcript
$("selftest").onclick = async () => {
  const [wav, ref] = await Promise.all([fetch("model/test.wav").then((r) => r.arrayBuffer()), fetch("model/test_ref.json").then((r) => r.json())]);
  const r = await run(wav, new Blob([wav], { type: "audio/wav" }));
  const okG = r && r.text === ref.text, okL = r && (r.text_lm === null || r.text_lm === ref.text_lm);
  if (r) setStatus(okG && okL ? "Self-test passed: identical to the Python output" + (r.text_lm !== null ? " (with and without the LM)." : ".")
                              : "Self-test differs from Python → " + (okG ? ref.text_lm : ref.text));
  window.__selftest = { ok: okG && okL, got: r && r.text, want: ref.text, got_lm: r && r.text_lm, want_lm: ref.text_lm };
};

init();
