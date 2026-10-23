"""Validate full 512-token outputs, repeated rounds and whole-model profiles."""

import argparse
import collections
import hashlib
import json
from pathlib import Path


def verify_run(path):
    summary = json.loads((path / "summary.json").read_text())
    assert summary["status"] == "passed"
    assert (summary["local_bs"], summary["global_bs"], summary["prompt_tokens"], summary["output_tokens"]) == (
        3,
        24,
        65536,
        512,
    )
    assert json.loads((path / "repeatability.json").read_text())["all_rounds_match"]
    profile = json.loads((path / "profile-analysis.json").read_text())
    assert profile["complete_steps"] >= 10
    assert all(step["attention_count"] == 81 for step in profile["steps"])
    coverage = json.loads((path / "profile-validation.json").read_text())
    assert coverage["static_graph_kernels"] > 0
    assert coverage["sfa_offload_calls"] >= 780
    rounds = {}
    for label in ("bs3-r1", "bs3-r2", "bs3-r3"):
        metric = json.loads((path / label / "summary.json").read_text())
        assert metric["completed"] == 24 and metric["every_dp_reached_local_bs"]
        assert metric["minimum_timed_tokens"] >= 192
        signatures = {str(rank): collections.Counter() for rank in range(8)}
        files = list((path / label).glob("item*/result.json"))
        assert len(files) == 24
        for item in files:
            result = json.loads(item.read_text())
            response = result["response"]
            ids = response["choices"][0]["token_ids"]
            assert len(ids) == 512 and any(ids)
            assert response["usage"]["prompt_tokens"] == 65536
            assert response["usage"]["completion_tokens"] == 512
            signature = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            signatures[str(result["rank"])][signature] += 1
        assert all(sum(count.values()) == 3 for count in signatures.values())
        rounds[label] = {rank: dict(count) for rank, count in signatures.items()}
    assert len({json.dumps(row, sort_keys=True) for row in rounds.values()}) == 1
    return rounds, {
        "path": str(path),
        "validated_timing_requests": 72,
        "profile_complete_steps": profile["complete_steps"],
        "tpot_ms": summary["tpot_ms"],
        "aggregate_tps": summary["aggregate_tps"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert len(args.runs) >= 2, "Supply HBM first, followed by offload runs"
    reference = None
    report = []
    for path in args.runs:
        outputs, result = verify_run(path)
        if reference is None:
            reference = outputs
        assert outputs == reference, f"Output mismatch against first run: {path}"
        report.append(result)
    output = {
        "status": "passed",
        "all_timing_outputs_match": True,
        "runs": report,
        "comparison": "512-token sequence multisets per DP rank and round",
    }
    args.output.write_text(json.dumps(output, indent=2))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
