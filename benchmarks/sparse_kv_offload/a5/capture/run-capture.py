import hashlib
import json
import time
import urllib.request
from pathlib import Path

root = Path("/workspace/mxfp4-offload")
url = "http://127.0.0.1:8110"
deadline = time.monotonic() + 1800
while True:
    if (root / "capture-service.exit").exists():
        raise RuntimeError("Capture service exited; inspect capture-service.log")
    try:
        with urllib.request.urlopen(url + "/health", timeout=5) as response:
            assert response.status == 200
        break
    except OSError:
        if time.monotonic() > deadline:
            raise TimeoutError("Capture service startup")
        time.sleep(5)


def post(endpoint, body):
    request = urllib.request.Request(
        url + endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=2400) as response:
        return json.load(response)


body = json.loads((root / "input/request.json").read_text())
tokenized = post("/tokenize", dict(model=body["model"], messages=body["messages"], add_generation_prompt=True))
(root / "input/server-tokenize.json").write_text(json.dumps(tokenized))
tokens = json.loads((root / "input/tokenize.json").read_text())["tokens"]
assert tokenized["tokens"] == tokens and len(tokens) == 65536
print("Server tokenizer verified: 65536 exact tokens", flush=True)
body.update(max_tokens=8, ignore_eos=True, return_token_ids=True)
started = time.monotonic()
response = post("/v1/chat/completions", body)
(root / "capture-response.json").write_text(json.dumps(response, indent=2, ensure_ascii=False))
print("Prefill request finished", time.monotonic() - started, response.get("usage"), flush=True)
assert response["usage"]["prompt_tokens"] == 65536
manifests = [json.loads((root / f"capture/rank{rank}/manifest.json").read_text()) for rank in range(8)]
reference = manifests[0]
assert len(reference["layers"]) == 79
comparisons = []
for rank, manifest in enumerate(manifests):
    assert len(manifest["layers"]) == 79
    for left, right in zip(reference["layers"], manifest["layers"]):
        assert left["layer"] == right["layer"]
        assert left["components"] == right["components"], (rank, left["layer"])
    comparisons.append(dict(rank=rank, all_layers_byte_identical=True))
snapshot = root / "capture/rank0"
for layer in reference["layers"]:
    assert hashlib.sha256((snapshot / layer["file"]).read_bytes()).hexdigest() == layer["file_sha256"]
summary = dict(
    status="captured_rank_consistency_passed",
    snapshot=str(snapshot),
    request_sha256=hashlib.sha256((root / "input/request.json").read_bytes()).hexdigest(),
    prompt_tokens=65536,
    main_layers=78,
    layers_including_mtp=79,
    prefill_tp=8,
    comparisons=comparisons,
    source="fresh real Prefill computation from full checkpoint",
    seconds=time.monotonic() - started,
)
(root / "input/capture_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)
