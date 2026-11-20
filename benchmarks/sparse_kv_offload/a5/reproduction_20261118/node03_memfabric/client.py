"""TP8 Graph baseline client: actual Prefill snapshot, greedy tokens, MTP counters and SSE timings."""

import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

BASE_ROOT = Path(
    "/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node03-ubc-node05-mf-20261118-003138/node03-retry2"
)
BACKEND = sys.argv[1]
ROOT = BASE_ROOT / BACKEND
BASE = "http://127.0.0.1:19025"
MODEL = "glm52-10l-fuse"


def status(phase, **values):
    data = dict(phase=phase, time=time.time(), **values)
    (ROOT / "status.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    print(json.dumps(data, ensure_ascii=False), flush=True)


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=5) as r:
        return r.read().decode()


def post(path, body):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=2400) as r:
        return json.load(r)


def counters(text):
    result = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith("vllm:spec_decode_"):
            continue
        name = line.split("{", 1)[0].split()[0]
        if not name.endswith("_total"):
            continue
        result[name] = result.get(name, 0) + float(line.rsplit(" ", 1)[1])
    return result


def request(label, prompt, outputs=128):
    status("request", label=label, prompt_tokens=len(prompt), output_tokens=outputs)
    before = get("/metrics")
    (ROOT / f"{label}-before.prom").write_text(before)
    body = dict(
        model=MODEL,
        prompt=prompt,
        temperature=0,
        seed=1024,
        ignore_eos=True,
        max_tokens=outputs,
        return_token_ids=True,
        stream=True,
        stream_options={"include_usage": True},
    )

    (ROOT / f"{label}-request.json").write_text(json.dumps(body))
    req = urllib.request.Request(
        BASE + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    started = time.monotonic()
    events = []
    tokens = []
    text = ""
    usage = None
    with urllib.request.urlopen(req, timeout=2400) as response:
        for raw in response:
            if not raw.startswith(b"data: "):
                continue
            payload = raw[6:].strip()
            if payload == b"[DONE]":
                break
            item = json.loads(payload)
            elapsed = time.monotonic() - started
            events.append(dict(elapsed_s=elapsed, event=item))
            for choice in item.get("choices", []):
                tokens.extend(choice.get("token_ids") or [])
                text += choice.get("text") or ""
            if item.get("usage"):
                usage = item["usage"]
    elapsed = time.monotonic() - started
    after = get("/metrics")
    (ROOT / f"{label}-after.prom").write_text(after)
    arrivals = [
        e["elapsed_s"]
        for e in events
        if any(c.get("text") or c.get("token_ids") for c in e["event"].get("choices", []))
    ]
    first_tokens = next(
        (
            sum(len(c.get("token_ids") or []) for c in e["event"].get("choices", []))
            for e in events
            if any(c.get("text") or c.get("token_ids") for c in e["event"].get("choices", []))
        ),
        0,
    )
    b, a = counters(before), counters(after)
    delta = {k: a.get(k, 0) - b.get(k, 0) for k in a.keys() | b.keys()}
    n = usage["completion_tokens"] if usage else len(tokens)
    result = dict(
        label=label,
        prompt_tokens=len(prompt),
        output_token_ids=tokens,
        text=text,
        usage=usage,
        total_s=elapsed,
        ttft_s=arrivals[0] if arrivals else None,
        client_tpot_ms=(arrivals[-1] - arrivals[0]) * 1000 / (n - 1) if len(arrivals) > 1 and n > 1 else None,
        first_chunk_tokens=first_tokens,
        spec_decode_delta=delta,
        events=events,
    )
    (ROOT / f"{label}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    assert usage and usage["prompt_tokens"] == len(prompt) and n == outputs, result["usage"]
    assert len(tokens) == outputs, "Missing exact output token IDs; cannot certify token agreement"
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("events", "output_token_ids", "text")}, ensure_ascii=False
        ),
        flush=True,
    )
    return result


deadline = time.monotonic() + 1800
while True:
    try:
        get("/health")
        break
    except OSError:
        if time.monotonic() > deadline:
            raise TimeoutError("Startup timeout")
        time.sleep(5)
prompt = json.loads(
    (Path("/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/input/tokenize.json")).read_text()
)["tokens"]
assert len(prompt) == 65536
count = int(sys.argv[2]) if len(sys.argv) > 2 else 5
warm = [request("warmup-" + str(i), prompt) for i in range(2)]
runs = [request("round-" + str(i), prompt) for i in range(1, count + 1)]
reference = warm[0]["output_token_ids"]
refpath = BASE_ROOT / "hbm/round-1.json"
hbm = json.loads(refpath.read_text())["output_token_ids"] if refpath.exists() else None
values = [r["client_tpot_ms"] for r in runs]
summary = dict(
    case=BACKEND,
    rounds=count,
    prompt_tokens=len(prompt),
    output_tokens=128,
    tpot_median_ms=statistics.median(values),
    tpot_min_ms=min(values),
    tpot_max_ms=max(values),
    tpot_p95_ms=sorted(values)[min(len(values) - 1, int(0.95 * len(values)))],
    ttft_median_s=statistics.median(r["ttft_s"] for r in runs),
    repeatable=all(r["output_token_ids"] == reference for r in warm + runs),
    matches_hbm=all(r["output_token_ids"] == hbm for r in runs) if hbm else None,
    drafted=sum(r["spec_decode_delta"].get("vllm:spec_decode_num_draft_tokens_total", 0) for r in runs),
    accepted=sum(r["spec_decode_delta"].get("vllm:spec_decode_num_accepted_tokens_total", 0) for r in runs),
)
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2))
status("complete", **summary)
