import http.server
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

active = {0: 0, 1: 0}
lock = threading.Lock()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        with lock:
            payload = "\n".join(f'vllm:num_requests_running{{engine="{r}"}} {n}' for r, n in active.items()).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        rank = int(self.headers["X-data-parallel-rank"])
        with lock:
            active[rank] += 1
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(c):
            s = json.dumps(c)
            s = s[:-1] + ',"benchmark_emit_ns":' + str(time.perf_counter_ns()) + "}"
            self.wfile.write(("data: " + s + "\n\n").encode())
            self.wfile.flush()

        for i in range(128):
            c = {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": "xxxx"},
                        "token_ids": [1] * 4,
                        "finish_reason": "length" if i == 127 else None,
                    }
                ]
            }
            if i == 0:
                c["prompt_token_ids"] = [0] * 65536
            send(c)
            time.sleep(0.025)
        send({"choices": [], "usage": {"prompt_tokens": 65536, "completion_tokens": 512}})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        with lock:
            active[rank] -= 1


server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
t = threading.Thread(target=server.serve_forever, daemon=True)
t.start()
with tempfile.TemporaryDirectory() as d:
    r = Path(d)
    (r / "request.json").write_text("{}")
    (r / "ref.json").write_text(json.dumps({"rank_token_ids": {"0": [1] * 512, "1": [1] * 512}}))
    p = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("client_timed_mp.py")),
            "--port",
            str(server.server_port),
            "--world-size",
            "2",
            "--local-bs",
            "2",
            "--input",
            d,
            "--output-root",
            d,
            "--run",
            "test",
            "--reference",
            str(r / "ref.json"),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    print(p.stdout)
    print(p.stderr)
    assert p.returncode == 0, p.stderr
    s = json.loads((r / "test/summary.json").read_text())
    assert s["formal_timing_passed"]
    assert 6 <= s["server"]["mean_tpot_ms"] <= 8, s
    print("HTTP_MULTIPROCESS_TIMESTAMP_INTEGRATION_PASS")
server.shutdown()
