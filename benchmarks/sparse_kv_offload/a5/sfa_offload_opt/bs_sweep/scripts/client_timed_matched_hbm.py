"""Rank-local receive processes; no JSON parsing or disk writes while receiving."""

import argparse
import bisect
import concurrent.futures
import json
import multiprocessing as mp
import statistics
import threading
import time
import urllib.request
from pathlib import Path

import regex as re


def request(port, endpoint, body=None, rank=None, timeout=1800):
    headers = {"Content-Type": "application/json"}
    if rank is not None:
        headers["X-data-parallel-rank"] = str(rank)
    return urllib.request.urlopen(
        urllib.request.Request(f"http://127.0.0.1:{port}{endpoint}", data=body, headers=headers), timeout=timeout
    )


def receive(o, rank, local, body, local_start):
    local_start.wait()
    started = time.perf_counter_ns()
    frames = []
    raw = bytearray()
    lines = []
    done = False
    with request(o.port, "/v1/chat/completions", body, rank) as response:
        for line in response:
            received = time.perf_counter_ns()
            wall = time.time_ns()
            raw.extend(line)
            text = line.rstrip(b"\r\n")
            if text.startswith(b"data:"):
                lines.append(text[5:].lstrip())
                continue
            if text or not lines:
                continue
            event = b"\n".join(lines)
            lines.clear()
            if event == b"[DONE]":
                done = True
                break
            frames.append((received, wall, event))
    assert done, "SSE missing DONE"
    return local, started, time.perf_counter_ns(), frames, raw


def rank_process(o, rank, body, barrier):
    try:
        local_start = threading.Barrier(o.local_bs)
        barrier.wait(timeout=180)
        with concurrent.futures.ThreadPoolExecutor(max_workers=o.local_bs) as pool:
            fs = [pool.submit(receive, o, rank, local_id, body, local_start) for local_id in range(o.local_bs)]
            captured = [f.result() for f in fs]
        # No process parses or writes while another process still receives streams.
        barrier.wait(timeout=1800)
        for local, started, finished, frames, raw in captured:
            index = rank * o.local_bs + local
            folder = o.output / f"item{index:04d}"
            folder.mkdir()
            tokens = []
            prompt = None
            usage = None
            finish = None
            content = []
            events = []
            count = 0
            chunks = []
            for received, wall, data in frames:
                c = json.loads(data)
                assert "error" not in c, c
                if c.get("prompt_token_ids") is not None:
                    assert prompt is None or prompt == c["prompt_token_ids"]
                    prompt = c["prompt_token_ids"]
                if c.get("usage") is not None:
                    usage = c["usage"]
                ids = []
                for choice in c.get("choices", []):
                    assert choice.get("index", 0) == 0
                    ids.extend(choice.get("token_ids") or [])
                    content.append((choice.get("delta") or {}).get("content") or "")
                    if choice.get("finish_reason") is not None:
                        finish = choice["finish_reason"]
                if ids:
                    assert isinstance(c.get("benchmark_emit_ns"), int), "missing server send timestamp"
                    count += len(ids)
                    events.append([received, c["benchmark_emit_ns"], count])
                    tokens.extend(ids)
                chunks.append({"received": wall / 1e9, "received_monotonic_ns": received, "chunk": c})
            assert usage and usage["prompt_tokens"] == 65536 and usage["completion_tokens"] == o.output_tokens
            assert len(tokens) == o.output_tokens and len(prompt or []) == 65536 and finish is not None and any(tokens)
            result = {
                "usage": usage,
                "choices": [{"message": {"content": "".join(content)}, "token_ids": tokens, "finish_reason": finish}],
                "prompt_token_ids": prompt,
            }
            row = {
                "rank": rank,
                "local": local,
                "started_ns": started,
                "finished_ns": finished,
                "tokens": len(tokens),
                "response": result,
                "events": events,
            }
            (folder / "result.json").write_text(json.dumps(row))
            (folder / f"item_{index:03d}.chunks.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))
            (folder / f"item_{index:03d}.sse").write_bytes(raw)
    except BaseException as e:
        barrier.abort()
        (o.output / f"rank{rank}-error.json").write_text(json.dumps({"error": repr(e)}))
        raise


def percentile(values, p):
    a = sorted(values)
    return a[min(len(a) - 1, int((len(a) - 1) * p))]


def analyze(rows, samples, o):
    begin = o.stable_begin
    end = o.stable_end
    bounds = []
    for row in rows:
        stable = [e for e in row["events"] if begin <= e[2] <= end]
        assert len(stable) >= 3
        for clock in [0, 1]:
            bounds.append((stable[0][clock], stable[-1][clock]))
    lo = max(a for a, b in bounds)
    hi = min(b for a, b in bounds)
    duration = (hi - lo) / 1e9
    summary = {
        "completed": len(rows),
        "output_tokens": o.output_tokens,
        "stable_token_range": [begin, end],
        "common_window_ns": [lo, hi],
        "common_window_seconds": duration,
        "warmup_only": o.warmup,
        "formal_timing_passed": False,
    }
    delays = [(e[0] - e[1]) / 1e6 for r in rows for e in r["events"]]
    summary["receive_delay_ms"] = {
        "p50": percentile(delays, 0.5),
        "p95": percentile(delays, 0.95),
        "p99": percentile(delays, 0.99),
        "max": max(delays),
        "min": min(delays),
    }
    try:
        assert duration >= o.min_window_seconds, ("short common window", duration)
        for clock, name in [(0, "client"), (1, "server")]:
            tpots = []
            deltas = []
            total = 0
            for r in rows:
                points = r["events"]
                inside = [e for e in points if lo <= e[clock] <= hi]
                assert len(inside) >= 3, ("too few events", r["rank"], r["local"], name)
                delta = inside[-1][2] - inside[0][2]
                assert delta >= o.min_tokens, ("too few tokens", r["rank"], r["local"], name, delta)
                tpots.append((inside[-1][clock] - inside[0][clock]) / 1e6 / delta)
                deltas.append(delta)
                ts = [e[clock] for e in points]
                a = bisect.bisect_right(ts, lo) - 1
                b = bisect.bisect_right(ts, hi) - 1
                total += (points[b][2] if b >= 0 else 0) - (points[a][2] if a >= 0 else 0)
            summary[name] = {
                "mean_tpot_ms": statistics.mean(tpots),
                "global_tps": total / duration,
                "window_output_tokens": total,
                "minimum_timed_tokens": min(deltas),
            }
        selected = [s for s in samples if "begin_ns" in s and lo <= s["begin_ns"] <= s["end_ns"] <= hi]
        assert len(selected) >= 3, ("too few fullbatch samples", len(selected))
        minima = {str(r): min(s["running"].get(str(r), 0) for s in selected) for r in range(o.world_size)}
        summary["full_batch_samples"] = len(selected)
        summary["minimum_running_per_dp"] = minima
        assert all(v == o.local_bs for v in minima.values()), ("batch occupancy", minima)
        ratio = abs(summary["client"]["global_tps"] / summary["server"]["global_tps"] - 1)
        summary["client_server_rate_difference"] = ratio
        assert ratio <= 0.05, ("send/receive rate disagreement", ratio)
        assert summary["receive_delay_ms"]["min"] >= 0, "clock mismatch"
        assert summary["receive_delay_ms"]["p99"] <= o.max_receive_delay_ms, (
            "receiver backlog",
            summary["receive_delay_ms"],
        )
        summary["formal_timing_passed"] = not o.warmup
    except AssertionError as e:
        summary["timing_failure"] = str(e)
    return summary


def validate_outputs(rows, reference, output_tokens):
    signatures = {}
    for row in rows:
        tokens = row["response"]["choices"][0]["token_ids"]
        rank = str(row["rank"])
        expected = reference[rank]
        assert len(tokens) == output_tokens, ("incomplete output", rank)
        assert len(expected) >= output_tokens, ("short HBM reference", rank)
        assert tokens == expected[:output_tokens], ("Matched-BS HBM mismatch", rank)
        if rank in signatures:
            assert signatures[rank] == tokens, ("within rank mismatch", rank)
        else:
            signatures[rank] = tokens
    assert len({tuple(tokens) for tokens in signatures.values()}) == 1, "cross-rank mismatch"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8916)
    p.add_argument("--world-size", type=int, default=16)
    p.add_argument("--local-bs", type=int, default=12)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output-tokens", type=int, default=512)
    p.add_argument("--stable-begin", type=int, default=80)
    p.add_argument("--stable-end", type=int, default=464)
    p.add_argument("--min-tokens", type=int, default=192)
    p.add_argument("--min-window-seconds", type=float, default=2)
    p.add_argument("--max-receive-delay-ms", type=float, default=100)
    p.add_argument("--warmup", action="store_true")
    o = p.parse_args()
    assert 0 < o.stable_begin < o.stable_end < o.output_tokens
    o.output = o.output_root / o.run
    o.output.mkdir(exist_ok=False)
    body = json.loads((o.input / "request.json").read_text())
    body.update(
        model="glm-full-li-c8",
        max_tokens=o.output_tokens,
        ignore_eos=True,
        stream=True,
        stream_options={"include_usage": True},
        return_token_ids=True,
        kv_transfer_params={"do_remote_prefill": True, "do_remote_decode": False},
    )
    body = json.dumps(body).encode()
    samples = []
    stop = threading.Event()

    def monitor():
        while not stop.is_set():
            try:
                a = time.perf_counter_ns()
                with request(o.port, "/metrics", timeout=10) as response:
                    raw = response.read().decode()
                b = time.perf_counter_ns()
                running = {}
                for line in raw.splitlines():
                    if line.startswith("vllm:num_requests_running{"):
                        m = re.search(r'engine="(\d+)"', line)
                        if m:
                            running[m.group(1)] = float(line.rsplit(" ", 1)[1])
                samples.append({"begin_ns": a, "end_ns": b, "running": running})
            except Exception as e:
                samples.append({"error": repr(e)})
            stop.wait(0.5)

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(o.world_size)
    children = [ctx.Process(target=rank_process, args=(o, r, body, barrier)) for r in range(o.world_size)]
    thread = threading.Thread(target=monitor)
    thread.start()
    try:
        for c in children:
            c.start()
        deadline = time.monotonic() + 1800
        while any(c.is_alive() for c in children):
            assert time.monotonic() < deadline, "client timeout"
            assert all(c.exitcode in (None, 0) for c in children), "receive process failed"
            time.sleep(0.1)
        assert all(c.exitcode == 0 for c in children)
    finally:
        for c in children:
            if c.is_alive():
                c.terminate()
            c.join()
        stop.set()
        thread.join()
        (o.output / "metrics.json").write_text(json.dumps(samples))
    rows = [json.loads(f.read_text()) for f in sorted(o.output.glob("item*/result.json"))]
    assert len(rows) == o.world_size * o.local_bs
    reference = json.loads(o.reference.read_text())["rank_token_ids"]
    validate_outputs(rows, reference, o.output_tokens)
    summary = analyze(rows, samples, o)
    summary.update(
        correctness_passed=True,
        hbm_reference_prefix_tokens=min(o.output_tokens, len(reference["0"])),
        all_rank_full_output_identical=True,
    )
    (o.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if not o.warmup:
        assert summary["formal_timing_passed"], summary.get("timing_failure")


if __name__ == "__main__":
    main()
