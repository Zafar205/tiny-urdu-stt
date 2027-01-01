"""Pack the blended TinyASR model for the website: small, content-hashed files in web/assets, listed in web/assets/tinyasr.js.

    python3 tools/pack_tinyasr_model.py tinyasr-urdu-blend.tzf.gz silero_vad.onnx tinyasr.wasm tinyasr-relaxed.wasm

The voice detector is Silero VAD v5.1.2 (the one used in all our tests). The two .wasm files are in the web/ folder of
github.com/dkaraush/tinyasr at commit c2e03f26442ab2e4b9e14c3919a85eede2f86d84.
Run it again with a new model: the file names change, so browsers fetch the new version once.
"""
import gzip, hashlib, json, sys
from pathlib import Path
DST = Path(__file__).resolve().parent.parent / "web/assets"

def write(name, src):
    raw = Path(src).read_bytes(); z = raw if raw[:2] == b"\x1f\x8b" else gzip.compress(raw, 9, mtime=0)
    h = hashlib.sha256(z).hexdigest(); f = f"{name}.{h[:12]}.bin"
    for old in DST.glob(f"{name}.*.bin"): old.unlink()
    (DST / f).write_bytes(z); print(f"{f}: {len(z) / 1e6:.2f} MB")
    return {"url": f"assets/{f}", "bytes": len(z), "sha256": h}

if len(sys.argv) != 5: sys.exit(__doc__)
A = {k: write(f"tinyasr-{k}", p) for k, p in zip(("model", "vad", "engine", "relaxed"), sys.argv[1:])}
(DST / "tinyasr.js").write_text("self.ASSETS = " + json.dumps(A, indent=1) + ";\n")
print("first visit download:", round(sum(A[k]["bytes"] for k in ("model", "vad", "engine")) / 1e6, 1), "MB")
