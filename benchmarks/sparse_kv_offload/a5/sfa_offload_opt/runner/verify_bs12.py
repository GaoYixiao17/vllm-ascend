"""Validate every BS12 output against the same deterministic BS3 HBM reference."""

import argparse
import collections
import hashlib
import json
from pathlib import Path


def signatures(folder, bs):
    files = list(folder.glob("item*/result.json"))
    assert len(files) == 8 * bs, (str(folder), len(files), bs)
    result = {str(rank): collections.Counter() for rank in range(8)}
    for path in files:
        row = json.loads(path.read_text())
        response = row["response"]
        ids = response["choices"][0]["token_ids"]
        assert len(ids) == 512 and any(ids)
        assert response["usage"]["prompt_tokens"] == 65536 and response["usage"]["completion_tokens"] == 512
        result[str(row["rank"])][hashlib.sha256(json.dumps(ids).encode()).hexdigest()] += 1
    assert all(sum(c.values()) == bs for c in result.values())
    return result


def expected(reference):
    ref = signatures(reference, 3)
    # The snapshot prompt is copied identically, temperature=0: require one full sequence per rank.
    assert all(len(c) == 1 for c in ref.values()), "Reference must be deterministic for this replicated workload"
    return {
        rank: collections.Counter({key: count * 4 for key, count in counter.items()}) for rank, counter in ref.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    reference = expected(options.reference)
    reports = []
    for run in options.runs:
        if options.warmup:
            assert signatures(run, 12) == reference, f"Warmup differs from HBM: {run}"
            reports.append({"folder": str(run), "validated_requests": 96})
            continue
        summary = json.loads((run / "summary.json").read_text())
        assert summary["status"] == "passed"
        assert (summary["local_bs"], summary["global_bs"], summary["prompt_tokens"], summary["output_tokens"]) == (
            12,
            96,
            65536,
            512,
        )
        assert json.loads((run / "repeatability.json").read_text())["all_rounds_match"]
        for rnd in (1, 2, 3):
            folder = run / f"bs12-r{rnd}"
            metric = json.loads((folder / "summary.json").read_text())
            assert metric["completed"] == 96 and metric["every_dp_reached_local_bs"]
            assert metric["minimum_timed_tokens"] >= 192
            assert signatures(folder, 12) == reference, f"Formal round differs from HBM: {folder}"
        profile = json.loads((run / "profile-analysis.json").read_text())
        assert profile["complete_steps"] >= 10 and all(x["attention_count"] == 81 for x in profile["steps"])
        assert json.loads((run / "profile-validation.json").read_text())["static_graph_kernels"] > 0
        reports.append(
            {
                "run": str(run),
                "validated_formal_requests": 288,
                "profile_complete_steps": profile["complete_steps"],
                "tpot_ms": summary["tpot_ms"],
                "aggregate_tps": summary["aggregate_tps"],
            }
        )
    result = {
        "status": "passed",
        "reference_bs": 3,
        "tested_bs": 12,
        "comparison": (
            "Per-rank full 512-token sequence multisets; HBM reference counts scaled 4x for identical replicated input."
        ),
        "runs": reports,
    }
    if options.output:
        options.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
