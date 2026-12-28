"""Pack web/model/* into small, content-hashed files in web/assets (what the website downloads).

    python3 tools/pack_web_model.py path/to/ort-wasm-simd-threaded.wasm

Speech model: float32 weights are stored as float16 and expanded back in the browser. LM and runtime: gzip only.
Run it again after replacing web/model/student.onnx or the LM: file names change, so browsers fetch the new version once.
"""
import gzip, hashlib, json, struct, sys
from pathlib import Path
WEB = Path(__file__).resolve().parent.parent / "web"; SRC, DST = WEB / "model", WEB / "assets"

def varint(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 127) << s; s += 7
        if c < 128: return r, i
def fields(b, i, end):
    while i < end:
        t, i = varint(b, i); f, w = t >> 3, t & 7
        if w == 0: v, i = varint(b, i); yield f, v, None
        elif w == 1: i += 8
        elif w == 5: i += 4
        elif w == 2: n, i = varint(b, i); yield f, i, i + n; i += n
def float_weights(b):                      # byte ranges of big float32 initializers in the ONNX file
    for f, s, e in fields(b, 0, len(b)):
        if f == 7 and e:
            for g, s2, e2 in fields(b, s, e):
                if g == 5 and e2:
                    dt = raw = None
                    for h, x, y in fields(b, s2, e2):
                        if h == 2 and y is None: dt = x
                        if h == 9 and y: raw = (x, y)
                    if dt == 1 and raw and raw[1] - raw[0] >= 1024: yield raw
def blob(head, *parts):                    # [u32 header length][JSON header, padded to 4 bytes][data]
    h = json.dumps(head, ensure_ascii=False, separators=(",", ":")).encode(); h += b" " * (-len(h) % 4)
    return struct.pack("<I", len(h)) + h + b"".join(parts)
def write(name, data):
    z = gzip.compress(data, 9, mtime=0); f = f"{name}.{hashlib.sha256(z).hexdigest()[:12]}.bin"
    for old in DST.glob(f"{name}.*.bin"): old.unlink()
    (DST / f).write_bytes(z); print(f"{f}: {len(data)/1e6:.1f} -> {len(z)/1e6:.2f} MB")
    return {"url": f"assets/{f}", "bytes": len(z), "sha256": hashlib.sha256(z).hexdigest()}

b = (SRC / "student.onnx").read_bytes(); R = sorted(float_weights(b)); rest, half, p = [], [], 0
for s, e in R:
    n = (e - s) // 4; rest.append(b[p:s]); half.append(struct.pack(f"<{n}e", *struct.unpack(f"<{n}f", b[s:e]))); p = e
rest.append(b[p:]); h = b"".join(half)
print(f"{len(R)} weight tensors, {len(h)//2} values")
meta = json.loads((SRC / "meta.json").read_text())
lm = json.loads((SRC / "lm_meta.json").read_text())
A = {"speech": write("speech", blob({"meta": meta, "ranges": R, "size": len(b), "halfBytes": len(h)}, h[1::2], h[0::2], *rest)),
     "lm": write("lm", blob(lm, (SRC / "lm.bin").read_bytes())),
     "runtime": write("runtime", Path(sys.argv[1]).read_bytes())}
(DST / "manifest.js").write_text("self.ASSETS = " + json.dumps(A, indent=1) + ";\n")
print("first visit download:", round(sum(a["bytes"] for a in A.values()) / 1e6, 1), "MB")
