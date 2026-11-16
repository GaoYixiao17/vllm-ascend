# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Send independent real-KV requests to all DP ranks and measure streamed TPOT."""

import argparse
import concurrent.futures
import json
import threading
import time
import urllib.request
from pathlib import Path

from stream_response import read_stream

PROMPT_TOKENS = 65536
STABLE_WINDOW = (80, 464)
MIN_STABLE_TOKENS = (STABLE_WINDOW[1] - STABLE_WINDOW[0]) // 2


def stable_events(events, time_window=None):
    cumulative = 0
    stable = []
    for timestamp, count in events:
        cumulative += count
        if STABLE_WINDOW[0] <= cumulative <= STABLE_WINDOW[1] and (
            time_window is None or time_window[0] <= timestamp <= time_window[1]
        ):
            stable.append((timestamp, cumulative))
    if len(stable) < 3:
        raise ValueError("Not enough streamed token events in the stable window")
    if time_window is not None and stable[-1][1] - stable[0][1] < MIN_STABLE_TOKENS:
        raise ValueError("Full-batch interval retains less than half of the stable token window")
    return stable


def stable_tpot(events, time_window=None):
    stable = stable_events(events, time_window)
    return 1000 * (stable[-1][0] - stable[0][0]) / (stable[-1][1] - stable[0][1])


def measure_full_batch(completed):
    """Keep timing samples inside every request's conservative SSE lifetime."""
    time_window = (
        max(row["first_token_time"] for row, _ in completed),
        min(row["last_token_time"] for row, _ in completed),
    )
    for row, events in completed:
        stable = stable_events(events, time_window)
        row["stable_tpot_ms"] = stable_tpot(events, time_window)
        row["stable_window"] = {"begin": stable[0][0], "end": stable[-1][0], "tokens": stable[-1][1] - stable[0][1]}
    return time_window


def main():
    # Keep restoration/queueing outside the stable streamed-token interval.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--local-bs", type=int, required=True)
    parser.add_argument("--dp-size", type=int, default=8)
    parser.add_argument("--run", required=True)
    options = parser.parse_args()
    if options.dp_size <= 0 or options.local_bs <= 0:
        parser.error("dp-size and local-bs must be positive")
    output = options.output_root / options.run
    output.mkdir(exist_ok=False)

    def get(endpoint, body=None, rank=None, timeout=10):
        headers = {"Content-Type": "application/json"}
        if rank is not None:
            headers["X-data-parallel-rank"] = str(rank)
        request = urllib.request.Request(
            f"http://127.0.0.1:{options.port}{endpoint}",
            data=None if body is None else json.dumps(body).encode(),
            headers=headers,
        )
        return urllib.request.urlopen(request, timeout=timeout)

    with get("/health") as response:
        assert response.status == 200
    body = json.loads((options.input / "request.json").read_text())
    body.update(
        model="glm-full-li-c8",
        max_tokens=512,
        ignore_eos=True,
        stream=True,
        stream_options={"include_usage": True},
        return_token_ids=True,
        kv_transfer_params={"do_remote_prefill": True, "do_remote_decode": False},
    )
    stop = threading.Event()
    samples = []

    def monitor():
        with (output / "metrics.jsonl").open("w") as stream:
            while not stop.is_set():
                try:
                    with get("/metrics") as response:
                        raw = response.read().decode()
                    sample = {
                        "time": time.time(),
                        "rows": [
                            line
                            for line in raw.splitlines()
                            if line.startswith(
                                (
                                    "vllm:num_requests_running{",
                                    "vllm:num_requests_waiting{",
                                    "vllm:kv_cache_usage_perc{",
                                )
                            )
                        ],
                    }
                    samples.append(sample)
                    stream.write(json.dumps(sample) + "\n")
                    stream.flush()
                except OSError as error:
                    stream.write(json.dumps({"error": repr(error)}) + "\n")
                stop.wait(0.5)

    thread = threading.Thread(target=monitor)
    thread.start()
    barrier = threading.Barrier(options.dp_size * options.local_bs)

    def call(rank, local):
        index = rank * options.local_bs + local
        folder = output / f"item{index:04d}"
        folder.mkdir()
        barrier.wait(timeout=60)
        started = time.time()
        try:
            with get("/v1/chat/completions", body, rank, timeout=1800) as response:
                result = read_stream(response, folder, index)
            finished = time.time()
            assert result["usage"]["prompt_tokens"] == PROMPT_TOKENS
            assert result["usage"]["completion_tokens"] == 512
            chunks = [json.loads(line) for line in (folder / f"item_{index:03d}.chunks.jsonl").read_text().splitlines()]
            events = [
                (
                    chunk["received"],
                    sum(len(choice.get("token_ids") or []) for choice in chunk["chunk"].get("choices", [])),
                )
                for chunk in chunks
            ]
            events = [(timestamp, count) for timestamp, count in events if count]
            assert sum(count for _, count in events) == 512
            token_ids = [
                token
                for chunk in chunks
                for choice in chunk["chunk"].get("choices", [])
                for token in (choice.get("token_ids") or [])
            ]
            assert any(token != 0 for token in token_ids), "Invalid decode: every output token is zero"
            row = {
                "rank": rank,
                "local": local,
                "started": started,
                "finished": finished,
                "tokens": 512,
                "stable_tpot_ms": stable_tpot(events),
                "first_token_time": events[0][0],
                "last_token_time": events[-1][0],
                "response": result,
            }
            (folder / "result.json").write_text(json.dumps(row, ensure_ascii=False, indent=2))
            return row, events
        except BaseException as error:
            (folder / "error.json").write_text(json.dumps({"error": repr(error)}))
            raise

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=options.dp_size * options.local_bs) as pool:
            futures = [
                pool.submit(call, rank, local) for rank in range(options.dp_size) for local in range(options.local_bs)
            ]
            completed = [future.result() for future in futures]
    finally:
        stop.set()
        thread.join()
    # First graph execution and compilation can stagger DP streams. Warmup
    # validates outputs only; retain strict full-batch timing for measured rounds.
    warmup = options.run.endswith("-r0")
    time_window = None if warmup else measure_full_batch(completed)
    results = []
    for row, _ in completed:
        index = row["rank"] * options.local_bs + row["local"]
        (output / f"item{index:04d}" / "result.json").write_text(json.dumps(row, ensure_ascii=False, indent=2))
        results.append(row)
    maximum = {str(rank): 0 for rank in range(options.dp_size)}
    for sample in samples:
        for row in sample["rows"]:
            if row.startswith("vllm:num_requests_running{") and 'engine="' in row:
                rank = str(int(row.split('engine="', 1)[1].split('"', 1)[0]))
                maximum[rank] = max(maximum[rank], float(row.rsplit(" ", 1)[1]))
    summary = {
        "completed": len(results),
        "local_bs": options.local_bs,
        "dp_size": options.dp_size,
        "global_bs": options.dp_size * options.local_bs,
        "observed_max_running_per_dp": maximum,
        "every_dp_reached_local_bs": all(maximum[str(rank)] >= options.local_bs for rank in range(options.dp_size)),
        "mean_stable_tpot_ms": sum(row["stable_tpot_ms"] for row in results) / len(results),
        "steady_global_tps": sum(1000 / row["stable_tpot_ms"] for row in results),
        "full_batch_window": time_window,
        "minimum_timed_tokens": None if warmup else min(row["stable_window"]["tokens"] for row in results),
        "warmup_only": warmup,
        "note": "Token80–464 intersected with all requests' SSE lifetimes; independent KV blocks.",
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    assert summary["every_dp_reached_local_bs"], "Per-DP running count not verified"


if __name__ == "__main__":
    main()
