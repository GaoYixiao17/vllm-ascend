import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import regex as re

root = Path(sys.argv[1])
root.mkdir(exist_ok=True)
(root / "ready").mkdir(exist_ok=True)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            u = urlparse(self.path)
            if u.path == "/control":
                data = json.loads((root / "control.json").read_text())
            elif u.path == "/ready":
                q = parse_qs(u.query)
                label = q["label"][0]
                rank = int(q["rank"][0])
                assert re.fullmatch(r"[a-zA-Z0-9_-]+", label) and 0 <= rank < 16
                p = root / "ready" / label
                p.mkdir(exist_ok=True)
                marker = p / f"dp{rank}"
                if not marker.exists():
                    marker.write_text(str(time.time()))
                data = {
                    "ready": all((p / f"dp{i}").exists() for i in range(16)),
                    "ranks": sorted(int(x.name[2:]) for x in p.glob("dp*")),
                }
            else:
                raise ValueError(self.path)
            raw = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except Exception as e:
            self.send_error(500, repr(e))

    def log_message(self, *args):
        pass


ThreadingHTTPServer(("192.168.0.100", 28916), Handler).serve_forever()
