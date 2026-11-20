#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sequential streaming latency measurement against an existing model server."""

import argparse
import json
import statistics
import time
import urllib.request
from pathlib import Path


def measure(url, request):
    body = dict(request, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        url + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    begin = time.perf_counter()
    first = last = None
    usage, tokens, events = {}, [], []
    with urllib.request.urlopen(req, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                break
            value = json.loads(payload)
            if value.get("usage"):
                usage = value["usage"]
            for choice in value.get("choices", []):
                ids = choice.get("token_ids") or []
                if ids or choice.get("text"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
                    tokens.extend(ids)
                    events.append({"arrival_ms": (now - begin) * 1000, "token_count": len(ids)})
    end = time.perf_counter()
    count = usage.get("completion_tokens", len(tokens))
    if count != request["max_tokens"] or first is None or last is None:
        raise ValueError(f"Incomplete stream: tokens={count}, expected={request['max_tokens']}, usage={usage}")
    if tokens and len(tokens) != count:
        raise ValueError(f"Stream token IDs disagree with usage: {len(tokens)} != {count}")
    return {
        "input_tokens": usage.get("prompt_tokens", len(request["prompt"])),
        "output_tokens": count,
        "ttft_ms": (first - begin) * 1000,
        "tpot_ms": (last - first) * 1000 / (count - 1) if count > 1 else 0,
        "e2e_ms": (end - begin) * 1000,
        "decode_tokens_per_s": (count - 1) / (last - first) if count > 1 and last > first else None,
        "output_tokens_per_s": count / (end - begin),
        "token_ids": tokens,
        "events": events,
    }


def run(args):
    request = json.loads(Path(args.request).read_text())
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.warmup + args.rounds):
        row = measure(args.url.rstrip("/"), request)
        row.update(warmup=i < args.warmup, iteration=i)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("token_ids", "events")}), flush=True)
        output.with_suffix(".partial.json").write_text(json.dumps(rows, indent=2))
    measured = rows[args.warmup :]
    keys = ("ttft_ms", "tpot_ms", "e2e_ms", "decode_tokens_per_s", "output_tokens_per_s")
    summary = {
        key: {
            "median": statistics.median(r[key] for r in measured),
            "mean": statistics.mean(r[key] for r in measured),
            "min": min(r[key] for r in measured),
            "max": max(r[key] for r in measured),
        }
        for key in keys
    }
    ids = [r["token_ids"] for r in rows]
    result = {
        "url": args.url,
        "request_file": str(Path(args.request).resolve()),
        "concurrency": 1,
        "warmup": args.warmup,
        "rounds": args.rounds,
        "prompt_tokens": len(request["prompt"]),
        "output_tokens": request["max_tokens"],
        "repeatable_token_ids": all(v == ids[0] for v in ids) if all(ids) else None,
        "summary": summary,
        "samples": rows,
    }
    if result["repeatable_token_ids"] is False:
        raise ValueError("Token IDs differ between repeated requests")
    output.write_text(json.dumps(result, indent=2) + "\n")
    try:
        metrics = urllib.request.urlopen(args.url.rstrip("/") + "/metrics", timeout=10).read()
        output.with_suffix(".metrics.txt").write_bytes(metrics)
    except OSError as error:
        print(f"Metrics unavailable: {error}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=5)
    run(parser.parse_args())
