// TinyASR's WebAssembly engine: loads the model and turns 16 kHz mono audio into Urdu text. Used by worker.js.
const LANG = "ur", BEAM = 4;      // the same settings as in our accuracy tests
const PAUSE = 0.4;                // seconds of quiet after which live text is settled

// Quiet recordings are made louder before recognition, exactly as in the accuracy tests
function louder(x, target = -20, maxGain = 30) {
  const n = Math.floor(x.length / 400); if (!n) return x;
  const rms = new Float64Array(n);
  for (let i = 0; i < n; i++) { let e = 0; for (let j = i * 400; j < (i + 1) * 400; j++) e += x[j] * x[j]; rms[i] = Math.sqrt(e / 400); }
  rms.sort(); const p = 0.9 * (n - 1), k = Math.floor(p), loud = rms[k] + (p - k) * (rms[Math.min(k + 1, n - 1)] - rms[k]);
  const gain = 10 ** (Math.min(Math.max(target - 20 * Math.log10(loud + 1e-6), 0), maxGain) / 20);
  return x.map((v) => Math.min(1, Math.max(-1, v * gain)));
}

// The same idea for live sound, where the whole recording isn't known yet: follow the speaker's level, ignore silence
function liveGain(target = -20, maxGain = 30) {
  let level = null, quiet = 0;      // quiet: seconds since the last sound near the speaker's level
  return (x) => {
    let top = 0; const F = [];
    for (let i = 0; i + 400 <= x.length; i += 400) { let e = 0; for (let j = i; j < i + 400; j++) e += x[j] * x[j]; F.push(e / 400); top = Math.max(top, e / 400); }
    const db = 10 * Math.log10(top + 1e-12);
    if (db > -75) level = level === null || db > level ? db : level + 0.03 * (db - level);      // up at once, down slowly
    for (const e of F) quiet = level !== null && 10 * Math.log10(e + 1e-12) > level - 22 ? 0 : quiet + 0.025;
    const gain = level === null ? 1 : 10 ** (Math.min(Math.max(target - level, 0), maxGain) / 20);
    return { sound: gain === 1 ? x : x.map((v) => Math.min(1, Math.max(-1, v * gain))), quiet };
  };
}
const joinWords = (ws) => ws.reduce((t, w) => t + (w.join ? "" : " ") + w.text, "");

async function createTinyASR(wasm, model, vad) {
  const { instance } = await WebAssembly.instantiate(wasm, { env: { now: () => performance.now() / 1000 } }), x = instance.exports;
  const mem = () => new Uint8Array(x.memory.buffer);              // ask each time: the memory moves when it grows
  const put = (b) => { const p = x.tinyasr_alloc(b.length); mem().set(b, p); return p; };
  const str = (p) => { const m = mem(); let e = p; while (m[e]) e++; return new TextDecoder().decode(m.slice(p, e)); };
  const withError = (make) => {
    const err = put(new Uint8Array(512)), r = make(err, 512), why = r ? "" : str(err); x.tinyasr_dealloc(err, 512);
    if (!r) throw new Error(why || "TinyASR failed"); return r;
  };
  const a = put(model), v = put(vad);
  const models = withError((e, n) => x.tinyasr_load(a, model.length, v, vad.length, e, n));
  x.tinyasr_dealloc(a, model.length); x.tinyasr_dealloc(v, vad.length);

  const withAudio = (a, use) => {
    const p = x.tinyasr_alloc(a.length * 4); new Float32Array(x.memory.buffer, p, a.length).set(a);
    try { return use(p, a.length); } finally { x.tinyasr_dealloc(p, a.length * 4); }
  };
  const withLang = (use) => { const code = new TextEncoder().encode(LANG + "\0"), l = put(code); try { return use(l); } finally { x.tinyasr_dealloc(l, code.length); } };

  // Live text: push() sound as it is spoken and get { done, open } back. "open" can still change; it becomes "done"
  // at a pause of PAUSE seconds (or sooner, when the engine sees a new sentence start).
  // The 1 below is the engine's light mode: as accurate in our tests, with much less work.
  function live() {
    const start = () => withLang((l) => withError((e, n) => x.tinyasr_session_new(models, l, x.tinyasr_clock(), BEAM, 1, e, n)));
    const gain = liveGain(); let s = start(), done = "", open = "";
    const read = (p) => {
      for (const e of JSON.parse(str(p))) {
        if (e.type === "commit") { done += joinWords(e.words); open = ""; }
        else if (e.type === "partial") open = joinWords(e.open) + joinWords(e.tail);
      }
      return done.trim();
    };
    const end = () => { try { return read(x.tinyasr_session_finish(s)); } finally { x.tinyasr_session_free(s); s = 0; open = ""; } };
    return {
      push: (a) => {
        const { sound, quiet } = gain(a); withAudio(sound, (p, n) => read(x.tinyasr_session_push(s, p, n)));
        if (open && quiet >= PAUSE) { end(); s = start(); }
        return { done: done.trim(), open: open.trim() };
      },
      finish: end,
      cancel: () => { if (s) x.tinyasr_session_free(s); s = 0; },
    };
  }

  function transcribe(audio, onPartial = () => {}) {
    const pcm = louder(audio); let f = 0, text = "";
    const drain = () => { for (let r; (r = x.tinyasr_file_next(f));) { text += joinWords(JSON.parse(str(r))); onPartial(text.trim()); } };
    try {
      f = withLang((l) => withError((e, n) => x.tinyasr_file_new(models, l, BEAM, e, n)));
      for (let i = 0; i < pcm.length; i += 16000) { withAudio(pcm.subarray(i, i + 16000), (p, n) => x.tinyasr_file_push(f, p, n)); drain(); }
      x.tinyasr_file_finish(f); drain();
    } finally { if (f) x.tinyasr_file_free(f); }
    return text.trim();
  }
  return { transcribe, live };
}
