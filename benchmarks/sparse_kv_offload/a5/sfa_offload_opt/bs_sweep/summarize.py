"""Summarize a completed staged sweep, retaining throughput spread."""

import argparse
import json
import statistics
from pathlib import Path


def summarize(status):
    assert status["phase"] in ["passed", "completed_with_variability"], status["phase"]
    rows = []
    for stage in status["stages"]:
        selected = [x for x in status["results"] if x["label"] in stage["selected_rounds"]]
        if not selected:
            rows.append({"bs": stage["bs"], "stable_tpot_and_acceptance": False})
            continue
        assert len(selected) == 3
        for item in selected:
            q = item["summary"]
            assert q["correctness_passed"] and q["formal_timing_passed"] and q["hbm_reference_prefix_tokens"] == 2048
        tpots = [x["summary"]["client"]["mean_tpot_ms"] for x in selected]
        rates = [x["summary"]["client"]["global_tps"] for x in selected]
        tpot, rate = statistics.median(tpots), statistics.median(rates)
        previous = rows[-1] if rows and rows[-1].get("stable_tpot_and_acceptance") else None
        rows.append(
            {
                "bs": stage["bs"],
                "stable_tpot_and_acceptance": True,
                "selected": stage["selected_rounds"],
                "tpot_ms": tpot,
                "global_tps": rate,
                "average_per_card_tps": rate / 16,
                "tpot_range_ms": [min(tpots), max(tpots)],
                "tps_range": [min(rates), max(rates)],
                "throughput_max_min_ratio": max(rates) / min(rates),
                "tpot_delta_vs_previous_ms": tpot - previous["tpot_ms"] if previous else 0,
                "throughput_delta_vs_previous_pct": 100 * (rate / previous["global_tps"] - 1) if previous else 0,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("status", type=Path)
    options = parser.parse_args()
    print(json.dumps(summarize(json.loads(options.status.read_text())), indent=2))


if __name__ == "__main__":
    main()
