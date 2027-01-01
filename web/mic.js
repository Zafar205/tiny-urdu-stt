// Runs on the browser's audio thread: microphone sound -> 16 kHz mono pieces of 0.128 s, sent to the page.
class Mic extends AudioWorkletProcessor {
  constructor() {
    super();
    const r = this.step = sampleRate / 16000, cut = Math.min(1, 1 / r) * 0.95, half = this.half = Math.ceil(16 * Math.max(1, r)), N = this.N = 64;
    this.K = Array.from({ length: N + 1 }, (_, f) => {          // low-pass filters, one for each position between two samples
      const k = new Float32Array(2 * half); let sum = 0;
      for (let i = 0; i < 2 * half; i++) { const t = i - half + 1 - f / N, a = Math.PI * t * cut, w = Math.abs(t) < half ? 0.5 + 0.5 * Math.cos(Math.PI * t / half) : 0; sum += k[i] = (a ? Math.sin(a) / a : 1) * w; }
      return k.map((v) => v / sum);
    });
    this.buf = new Float32Array(half - 1); this.at = half - 1; this.out = new Float32Array(2048); this.n = 0; this.on = true;
    this.port.onmessage = () => { this.on = false; this.feed(new Float32Array(this.half + 1)); this.port.postMessage(this.out.slice(0, this.n)); this.port.postMessage(null); };
  }
  feed(x) {
    const b = new Float32Array(this.buf.length + x.length); b.set(this.buf); b.set(x, this.buf.length);
    let p = this.at; const h = this.half;
    for (; Math.floor(p) + h < b.length; p += this.step) {
      const i = Math.floor(p), k = this.K[Math.round((p - i) * this.N)], o = i - h + 1; let s = 0;
      for (let j = 0; j < 2 * h; j++) s += b[o + j] * k[j];
      this.out[this.n++] = s; if (this.n === 2048) { this.port.postMessage(this.out.slice()); this.n = 0; }
    }
    const drop = Math.max(0, Math.floor(p) - h + 1); this.buf = b.slice(drop); this.at = p - drop;
  }
  process([input]) {
    if (!this.on) return false;
    if (input.length) { const c = input.length, m = Float32Array.from(input[0]); for (let k = 1; k < c; k++) for (let i = 0; i < m.length; i++) m[i] += input[k][i]; if (c > 1) for (let i = 0; i < m.length; i++) m[i] /= c; this.feed(m); }
    return true;
  }
}
registerProcessor("mic", Mic);
