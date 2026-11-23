import json
import time
import urllib.request
from pathlib import Path

p = Path("/tmp/kvio-tp16-20261118")
base = "http://127.0.0.1:29218"


def call(path, body=None, timeout=600):
    r = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return f.read()


for i in range(180):
    try:
        call("/health", timeout=3)
        break
    except Exception:
        time.sleep(10)
else:
    raise RuntimeError("HBM capture service did not become healthy")
tokens = json.loads(
    call(
        "/tokenize",
        {"model": "kvio-tp16-mtp3", "prompt": ("Explain distributed memory and reliable data transfer. " * 1500)},
    )
)["tokens"][:4096]
assert len(tokens) == 4096
(p / "capture-input.json").write_text(json.dumps(tokens))
body = {
    "model": "kvio-tp16-mtp3",
    "prompt": tokens,
    "temperature": 0,
    "max_tokens": 128,
    "ignore_eos": True,
    "seed": 1024,
    "return_token_ids": True,
}
(p / "capture-request.json").write_text(json.dumps(body))
(p / "capture-before.prom").write_bytes(call("/metrics"))
response = call("/v1/completions", body)
(p / "capture-response.json").write_bytes(response)
(p / "capture-after.prom").write_bytes(call("/metrics"))
d = json.loads(response)
assert d["usage"]["prompt_tokens"] == 4096 and d["usage"]["completion_tokens"] == 128, d
print("CAPTURE_REQUEST_PASS", flush=True)
