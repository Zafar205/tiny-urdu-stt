// TinyASR's WebAssembly engine: loads the model and turns 16 kHz mono audio into Urdu text. Used by worker.js.
const LANG = "ur", BEAM = 4;      // the same settings as in our accuracy tests

// Quiet recordings are made louder before recognition, exactly as in the accuracy tests
function louder(x, target = -20, maxGain = 30) {
  const n = Math.floor(x.length / 400); if (!n) return x;
  const rms = new Float64Array(n);
  for (let i = 0; i < n; i++) { let e = 0; for (let j = i * 400; j < (i + 1) * 400; j++) e += x[j] * x[j]; rms[i] = Math.sqrt(e / 400); }
  rms.sort(); const p = 0.9 * (n - 1), k = Math.floor(p), loud = rms[k] + (p - k) * (rms[Math.min(k + 1, n - 1)] - rms[k]);
  const gain = 10 ** (Math.min(Math.max(target - 20 * Math.log10(loud + 1e-6), 0), maxGain) / 20);
  return x.map((v) => Math.min(1, Math.max(-1, v * gain)));
}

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

  return function transcribe(audio, onPartial = () => {}) {
    const code = new TextEncoder().encode(LANG + "\0"), l = put(code), pcm = louder(audio);
    let f = 0, text = "";
    const drain = () => {
      for (let r; (r = x.tinyasr_file_next(f));) { for (const w of JSON.parse(str(r))) text += (w.join ? "" : " ") + w.text; onPartial(text.trim()); }
    };
    try {
      f = withError((e, n) => x.tinyasr_file_new(models, l, BEAM, e, n));
      for (let i = 0; i < pcm.length; i += 16000) {
        const part = pcm.subarray(i, i + 16000), p = x.tinyasr_alloc(part.length * 4);
        new Float32Array(x.memory.buffer, p, part.length).set(part); x.tinyasr_file_push(f, p, part.length); x.tinyasr_dealloc(p, part.length * 4);
        drain();
      }
      x.tinyasr_file_finish(f); drain();
    } finally { if (f) x.tinyasr_file_free(f); x.tinyasr_dealloc(l, code.length); }
    return text.trim();
  };
}
