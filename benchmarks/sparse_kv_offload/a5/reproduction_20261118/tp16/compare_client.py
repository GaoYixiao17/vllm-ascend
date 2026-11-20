import json
import time
import urllib.request
from pathlib import Path

p = Path("/tmp/kvio-tp16-20261118")
out = p / "ubc"
base = "http://127.0.0.1:29218"


def call(path, body=None, timeout=600):
    r = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return f.read()


def counts(raw):
    names = ("num_drafts_total", "num_draft_tokens_total", "num_accepted_tokens_total")
    return {
        name: sum(
            float(line.rsplit(" ", 1)[1])
            for line in raw.decode().splitlines()
            if line.startswith("vllm:spec_decode_" + name + "{")
        )
        for name in names
    }


for i in range(180):
    try:
        registrations = list(out.glob("storage-rank*.jsonl"))
        assert len(registrations) == 8
        assert all(
            any(
                json.loads(line).get("event") == "registered" and json.loads(line).get("runtime") == "UbcRuntimeAdapter"
                for line in f.read_text().splitlines()
            )
            for f in registrations
        )
        call("/health", timeout=3)
        break
    except Exception:
        time.sleep(10)
else:
    raise RuntimeError("UBC service did not become healthy")
b = json.loads((p / "capture-request.json").read_text())
b["kv_transfer_params"] = {"do_remote_prefill": True, "do_remote_decode": False}
(out / "request.json").write_text(json.dumps(b))
before = call("/metrics")
(out / "before.prom").write_bytes(before)
r = call("/v1/completions", b)
(out / "response.json").write_bytes(r)
after = call("/metrics")
(out / "after.prom").write_bytes(after)
u = json.loads(r)
h = json.loads((p / "capture-response.json").read_text())
assert u["usage"]["completion_tokens"] == 128, u
ht = h["choices"][0].get("token_ids")
ut = u["choices"][0].get("token_ids")
assert ht is not None and ut is not None, "Token IDs missing: cannot claim token parity"
old, new = counts(before), counts(after)
delta = {k: new[k] - old[k] for k in old}
result = {
    "token_equal": ht == ut,
    "hbm_tokens": len(ht),
    "ubc_tokens": len(ut),
    "first_mismatch": next((i for i, (a, b) in enumerate(zip(ht, ut)) if a != b), None),
    "ubc_spec_delta": delta,
    "scope": "frozen same real Prefill, TP16 Graph MTP3; check storage-rank logs separately for GET/PUT completion",
}
(out / "comparison.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
