"""Preview web/ at http://127.0.0.1:8765 with the same headers Vercel will send:  python3 tools/serve_web.py"""
import json, re, sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
WEB = Path(__file__).resolve().parent.parent / "web"; RULES = json.loads((WEB / "vercel.json").read_text())["headers"]
class H(SimpleHTTPRequestHandler):
    def do_GET(self):
        if "/." in self.path or self.path.startswith("/model"): return self.send_error(404)      # not deployed either
        super().do_GET()
    def end_headers(self):
        for r in RULES:
            if re.fullmatch(r["source"], self.path.split("?")[0]):
                for h in r["headers"]: self.send_header(h["key"], h["value"])
        super().end_headers()
ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), partial(H, directory=str(WEB))).serve_forever()
