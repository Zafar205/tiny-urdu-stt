"""Tiny Urdu ASR: Urdu speech to text with a 4.48M-parameter Conformer-CTC and a small word 3-gram language model.

    pip install -r requirements.txt
    python tiny_urdu_asr.py audio.wav [more.wav ...]        # add --no-lm to skip the language model

In Python:
    from tiny_urdu_asr import TinyUrduASR
    asr = TinyUrduASR(".")
    print(asr.transcribe("audio.wav"))
"""
import json, math, sys
from pathlib import Path
import numpy as np, onnxruntime as ort

SR, CHUNK_SEC, NEG = 16000, 25, -1e30


def _add(a, b):                                   # log(exp(a) + exp(b))
    if a < b: a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


class WordLM:
    """Interpolated Kneser-Ney 3-gram stored as sorted arrays."""
    def __init__(self, folder):
        m = json.loads((folder / "lm.json").read_text(encoding="utf-8")); raw = (folder / "lm.bin").read_bytes()
        self.a = {k: np.frombuffer(raw, v["dtype"], v["length"], v["offset"]) for k, v in m["layout"].items()}
        self.id = {w: i for i, w in enumerate(m["words"])}; self.m, self.cache = m, {}

    @staticmethod
    def _find(arr, lo, hi, x):
        i = lo + int(np.searchsorted(arr[lo:hi], arr.dtype.type(x)))
        return i if i < hi and arr[i] == x else -1

    def _logp(self, u, v, w):                     # ids, -1 = unknown word; natural log p(w | u v)
        if (u, v, w) in self.cache: return self.cache[u, v, w]
        a, m = self.a, self.m
        p = float(a["p1"][w]) if w >= 0 else m["p_unk"]
        if v >= 0 and a["t2"][v] > 0:
            i = self._find(a["b_w"], int(a["b_off"][v]), int(a["b_off"][v + 1]), w) if w >= 0 else -1
            c, t = float(a["b_c"][i]) if i >= 0 else 0.0, float(a["t2"][v])
            p = max(c - m["D2"], 0) / t + m["D2"] * float(a["ty2"][v]) / t * p
            k = self._find(a["c_key"], 0, len(a["c_key"]), u * m["W"] + v) if u >= 0 else -1
            if k >= 0:
                i = self._find(a["t_w"], int(a["c_off"][k]), int(a["c_off"][k + 1]), w) if w >= 0 else -1
                c, t = float(a["t_c"][i]) if i >= 0 else 0.0, float(a["c_tot"][k])
                p = max(c - m["D3"], 0) / t + m["D3"] * float(a["c_ty"][k]) / t * p
        r = self.cache[u, v, w] = math.log(p)
        return r

    def __call__(self, prev, word):
        g, bos = lambda w: self.id.get(w, -1), self.m["bos"]
        return self._logp(g(prev[-2]) if len(prev) > 1 else bos, g(prev[-1]) if prev else bos, self.m["eos"] if word == "</s>" else g(word))


class TinyUrduASR:
    def __init__(self, folder=".", use_lm=True):
        folder = Path(folder)
        self.cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.vocab, self.fb = self.cfg["vocab"], np.array(self.cfg["mel_fb"], np.float32)
        self.win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
        self.session = ort.InferenceSession(str(folder / "model.onnx"), providers=["CPUExecutionProvider"])
        self.lm = WordLM(folder) if use_lm else None

    def features(self, x):                        # log-mel, normalised per clip
        x = np.pad(x, 200, mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160] * self.win
        f = np.log((np.abs(np.fft.rfft(frames, axis=1)) ** 2) @ self.fb.T + 1e-6)
        return ((f - f.mean(0)) / (f.std(0) + 1e-5)).astype(np.float32)

    def greedy(self, lp):
        ids = lp.argmax(1); keep = np.r_[True, ids[1:] != ids[:-1]] & (ids != 0)
        return " ".join("".join(self.vocab[i] for i in ids[keep]).split())

    def beam(self, lp):
        m, lm, vocab = self.lm.m, self.lm, self.vocab
        alpha, beta, beams = m["alpha"], m["beta"], {"": (0.0, NEG, 0.0)}      # text -> (log p blank, log p non-blank, LM score)
        for row, top in zip(lp.tolist(), np.argsort(-lp, axis=1, kind="stable")[:, :m["topk"]].tolist()):
            new = {}
            def put(t, b, n, s):
                o = new.get(t); new[t] = (b, n, s) if o is None else (_add(o[0], b), _add(o[1], n), s)
            for t, (b, n, s) in beams.items():
                tot, last = _add(b, n), t[-1:]
                put(t, tot + row[0], NEG, s)
                for c in top:
                    if c == 0: continue
                    ch, p = vocab[c], row[c]
                    if ch == last: put(t, NEG, n + p, s); score = b + p
                    else: score = tot + p
                    if ch != " ": put(t + ch, NEG, score, s)
                    elif t and last != " ":
                        ws = t.split(); put(t + " ", NEG, score, s + alpha * lm(ws[:-1], ws[-1]) + beta)
            beams = dict(sorted(new.items(), key=lambda kv: -(_add(kv[1][0], kv[1][1]) + kv[1][2]))[:m["beam"]])
        def final(kv):
            t, (b, n, s) = kv; ws = t.split(); s += _add(b, n)
            if t and t[-1] != " ": s += alpha * lm(ws[:-1], ws[-1]) + beta
            return s + alpha * lm(ws, "</s>")
        return " ".join(max(beams.items(), key=final)[0].split())

    @staticmethod
    def load_audio(path):
        import soundfile as sf
        x, sr = sf.read(str(path), dtype="float32", always_2d=True); x = x.mean(1)
        if sr != SR:
            import soxr
            x = soxr.resample(x, sr, SR)
        return x

    @staticmethod
    def split(x):                                 # the model was trained on clips under 28 s: cut long audio at quiet points
        out, n, s = [], CHUNK_SEC * SR, 0
        while len(x) - s > n:
            starts = range(s + n - 6 * SR, s + n - 1600, 800)
            cut = min(starts, key=lambda i: float(np.dot(x[i:i + 1600], x[i:i + 1600]))) + 800
            out.append(x[s:cut]); s = cut
        if len(x) - s >= 1600: out.append(x[s:])
        return out

    def transcribe(self, audio):
        """audio: a file path, or a mono float32 array at 16 kHz."""
        x = self.load_audio(audio) if isinstance(audio, (str, Path)) else np.asarray(audio, np.float32)
        out = []
        for part in self.split(x):
            lp = self.session.run(["logprobs"], {"feats": self.features(part)[None]})[0][0]
            text = self.greedy(lp)
            if self.lm: text = self.beam(lp) if len(text.replace(" ", "")) > 1 else ""      # one stray letter means silence
            out.append(text)
        return " ".join(t for t in out if t)


if __name__ == "__main__":
    files = [a for a in sys.argv[1:] if a != "--no-lm"]
    if not files: sys.exit(__doc__)
    asr = TinyUrduASR(Path(__file__).resolve().parent, use_lm="--no-lm" not in sys.argv)
    for f in files: print(f"{f}\t{asr.transcribe(f)}" if len(files) > 1 else asr.transcribe(f))
