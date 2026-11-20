# SPDX-License-Identifier: Apache-2.0
"""Replay the private suffixes and validate token IDs against the private-pool reference."""

import concurrent.futures
import hashlib
import json
import os
import re
import statistics
import threading
import time
import urllib.request
from pathlib import Path

pool_count = int(os.environ.get("KVIO_POOL_COUNT", "2"))
if pool_count not in (1, 2):
    raise ValueError("KVIO_POOL_COUNT supports one or two exporters")
bs, output_tokens = (16, 112) if pool_count == 2 else (8, 120)
output = Path(os.environ["OUTPUT"])
output.mkdir(parents=True, exist_ok=False)
url = "http://127.0.0.1:" + os.environ.get("API_PORT", "29765")
capture = Path(os.environ["SNAPSHOT_DIR"])
prefix_digest = os.environ["KVIO_SHARED_PREFIX_DIGEST"]
reference = json.loads(Path(__file__).with_name("reference.json").read_text())
if prefix_digest != reference["prefix_digest"]:
    raise ValueError("Reference requires the documented GLM C8 snapshot")
rows = json.loads((capture / "requests.json").read_text())
row = next(row for row in rows if row["digest"] == prefix_digest)
prefix = row["prompt"]
assert hashlib.sha256(json.dumps(prefix, separators=(",", ":")).encode()).hexdigest() == prefix_digest
snapshot_manifest = json.loads((capture / row["digest"] / "rank0/manifest.json").read_text())
assert prefix_digest == row["digest"] == snapshot_manifest["prompt_sha256"]
assert len(prefix) == snapshot_manifest["prompt_tokens"] == 65536
count = 8 * bs
suffixes = [1000 + i for i in range(count)]
payload = [
    json.dumps(
        dict(
            model="kvio-glm53-full",
            prompt=prefix + [suffix],
            max_tokens=output_tokens,
            temperature=0,
            ignore_eos=True,
            return_token_ids=True,
            stream=True,
            stream_options={"include_usage": True},
            kv_transfer_params={"do_remote_prefill": True, "snapshot_prefix_tokens": len(prefix)},
        )
    ).encode()
    for suffix in suffixes
]
for _ in range(600):
    try:
        urllib.request.urlopen(url + "/health", timeout=4).close()
        break
    except OSError:
        time.sleep(3)
else:
    raise TimeoutError("Decode API did not become ready")

(output / "workload.json").write_text(
    json.dumps(
        {
            "items": [{"index": i, "rank": i // bs, "suffix_token_id": suffix} for i, suffix in enumerate(suffixes)],
            "prefix_digest": prefix_digest,
            "prefix_tokens": len(prefix),
            "bs": bs,
            "output_tokens": output_tokens,
        },
        indent=2,
    )
)
barrier = threading.Barrier(count)
stop = threading.Event()
metrics = []
pattern = re.compile(r'^vllm:num_requests_running\{[^}]*engine="(\d+)"[^}]*\} ([^ ]+)')


def get_metrics():
    with urllib.request.urlopen(url + "/metrics", timeout=5) as response:
        return response.read().decode()


def external_hits(raw):
    records = [line for line in raw.splitlines() if line.startswith("vllm:external_prefix_cache_hits_total{")]
    return sum(float(line.rsplit(" ", 1)[1]) for line in records) if records else None


def monitor():
    with (output / "running.jsonl").open("w") as log:
        while not stop.is_set():
            try:
                current = get_metrics()
                ranks = {int(m[1]): float(m[2]) for line in current.splitlines() if (m := pattern.match(line))}
                keys = ("vllm:spec_decode_num_accepted_tokens_total{", "vllm:spec_decode_num_draft_tokens_total{")
                rec = dict(
                    time=time.perf_counter(),
                    ranks=ranks,
                    mtp_lines=[line for line in current.splitlines() if line.startswith(keys)],
                )
                metrics.append(rec)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            except OSError:
                pass
            stop.wait(0.25)


def request(i):
    rank = i // bs
    req = urllib.request.Request(
        url + "/v1/completions",
        data=payload[i],
        headers={"Content-Type": "application/json", "X-data-parallel-rank": str(rank)},
    )
    barrier.wait(timeout=60)
    begin = time.perf_counter()
    events = []
    tokens = []
    usage = {}
    with urllib.request.urlopen(req, timeout=2400) as response:
        for raw in response:
            if not raw.startswith(b"data: "):
                continue
            data = raw[6:].strip()
            if data == b"[DONE]":
                break
            received = time.perf_counter()
            message = json.loads(data)
            if message.get("usage"):
                usage = message["usage"]
            for choice in message.get("choices", []):
                new = choice.get("token_ids") or []
                if new:
                    tokens.extend(new)
                    events.append((received, len(tokens)))
    assert len(tokens) == output_tokens and usage["prompt_tokens"] == len(prefix) + 1, (rank, i, usage, len(tokens))
    record = dict(
        rank=rank,
        index=i,
        prefix_digest=prefix_digest,
        suffix_token_id=suffixes[i],
        usage=usage,
        begin=begin,
        tokens=tokens,
        events=events,
    )
    (output / f"item-{i:03d}.json").write_text(json.dumps(record))
    return record


before = get_metrics()
(output / "metrics-before.txt").write_text(before)
monitor_thread = threading.Thread(target=monitor)
monitor_thread.start()
try:
    with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
        results = list(pool.map(request, range(count)))
finally:
    stop.set()
    monitor_thread.join()
after = get_metrics()
(output / "metrics-after.txt").write_text(after)
peak = {rank: max((sample["ranks"].get(rank, 0) for sample in metrics), default=0) for rank in range(8)}
summary = dict(
    requests=count,
    output_tokens=output_tokens,
    peak=peak,
    prompt_tokens=len(prefix) + 1,
    unique_prompts=len(set(suffixes)),
    prefix_digest=prefix_digest,
    prefix_tokens=len(prefix),
)
hits_before, hits_after = external_hits(before), external_hits(after)
if hits_before is not None and hits_after is not None:
    summary.update(
        external_prefix_hit_tokens=int(hits_after - hits_before),
        expected_external_prefix_hit_tokens=len(prefix) * count,
    )
if results:
    intervals = [
        (
            next(t for t, n in item["events"] if n >= output_tokens // 8),
            next(t for t, n in item["events"] if n >= output_tokens * 15 // 16),
        )
        for item in results
    ]
    lower = max(start for start, _ in intervals)
    upper = min(end for _, end in intervals)
    full_samples = sum(lower <= m["time"] <= upper and all(m["ranks"].get(r) == bs for r in range(8)) for m in metrics)
    timed = [[(t, n) for t, n in item["events"] if lower <= t <= upper] for item in results]
    min_tokens = min(points[-1][1] - points[0][1] if len(points) >= 3 else 0 for points in timed)
    summary.update(window_s=upper - lower, full_rank_samples=full_samples, min_timed_tokens=min_tokens)
    if upper - lower >= 2 and full_samples >= 3 and min_tokens >= min(192, output_tokens // 4):
        tpot = [1e3 * (p[-1][0] - p[0][0]) / (p[-1][1] - p[0][1]) for p in timed]
        summary.update(
            tpot_ms=statistics.mean(tpot),
            tpot_p50_ms=statistics.median(tpot),
            tokens_per_second=sum(p[-1][1] - p[0][1] for p in timed) / (upper - lower),
        )
expected_hashes = reference["sha256"] if pool_count == 2 else reference["sha256_120"]
matched = sum(
    hashlib.sha256(json.dumps(item["tokens"], separators=(",", ":")).encode()).hexdigest()
    == expected_hashes[item["index"]]
    for item in results
)
summary["identical_requests"] = matched
(output / "summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2), flush=True)
if matched != count or summary.get("external_prefix_hit_tokens") != len(prefix) * count:
    raise SystemExit("Dual-pool replay failed token or external-hit validation")
