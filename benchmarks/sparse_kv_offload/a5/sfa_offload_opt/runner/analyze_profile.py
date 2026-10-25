# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Device interval analysis for complete MTP decode iterations across all streams."""

import argparse
import collections
import csv
import json
import statistics
from pathlib import Path


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def length(intervals):
    return sum(b - a for a, b in merge(intervals))


def intersection(left, right):
    left, right = merge(left), merge(right)
    i = j = 0
    total = 0
    while i < len(left) and j < len(right):
        total += max(0, min(left[i][1], right[j][1]) - max(left[i][0], right[j][0]))
        if left[i][1] < right[j][1]:
            i += 1
        else:
            j += 1
    return total


def read(path):
    with path.open() as stream:
        raw = list(csv.DictReader(stream))
    result = []
    for row in raw:
        op = row.get("Type", "")
        if op in ("", "N/A"):
            op = row["Name"]
        result.append(
            {
                "name": row["Name"],
                "op": op,
                "start": float(row["Start Time(us)"]),
                "duration": float(row["Duration(us)"]),
                "wait": float(row.get("Wait Time(us)", "0") or 0),
                "stream": row["Stream ID"],
                "core": row.get("Accelerator Core", ""),
            }
        )
    return sorted(result, key=lambda row: row["start"])


def role(op):
    key = op.lower()
    if "maintain" in key:
        return "Maintain"
    if "lookup" in key:
        return "Lookup / plan"
    if "gather" in key and "kv" in key:
        return "KV Gather"
    if any(name in key for name in ("sfaoffload", "sparseflashattention", "sparseattentionoverlap")):
        return "SFA / fused Host load"
    if "indexer" in key:
        return "Indexer"
    if "moedistributedispatch" in key or "moedistributecombine" in key or "hcom" in key:
        return "EP dispatch / combine / HCCL"
    if "groupedmatmul" in key or "dequantswiglu" in key:
        return "Expert / shared FFN"
    if any(name in key for name in ("mlaprolog", "rope", "reshapeandcache")):
        return "Prolog / KV production"
    if "matmul" in key:
        return "Projection / BMM"
    return "Other / small kernels"


def analyze(path):
    # Merge all streams within complete MTP steps; do not sum them as serial latency.
    rows = read(path)
    boundaries = [row["start"] for row in rows if "rejection_greedy_sample_triton" in row["name"]]
    if len(boundaries) < 3:
        raise ValueError("Not enough rejection boundaries for complete iterations")
    steps = []
    op_duration = collections.Counter()
    op_wait = collections.Counter()
    op_count = collections.Counter()
    op_samples = collections.defaultdict(list)
    categories = collections.defaultdict(list)
    bubbles = []
    first_layer_sequences = {}
    layers = []
    for step, (a, b) in enumerate(zip(boundaries, boundaries[1:])):
        # Include tails of async tasks that began before this interval.
        active = [row for row in rows if row["start"] < b and row["start"] + row["duration"] > a]
        started = [row for row in active if a <= row["start"] < b]
        iv = lambda subset, a=a, b=b: [(max(a, row["start"]), min(b, row["start"] + row["duration"])) for row in subset]
        intervals = merge(iv(active))
        core_rows = [row for row in active if row["core"] != "AI_CPU" and "maintain" not in row["op"].lower()]
        maintain = [row for row in active if "maintain" in row["op"].lower()]
        maintain_union = length(iv(maintain))
        maintain_covered = intersection(iv(maintain), iv(core_rows))
        busy = length(intervals)
        main_stream = collections.Counter(
            row["stream"] for row in started if "QuantBatchMatmul" in row["op"]
        ).most_common(1)[0][0]
        main = [row for row in active if row["stream"] == main_stream]
        internal = sum(intervals[i + 1][0] - intervals[i][1] for i in range(len(intervals) - 1))
        steps.append(
            {
                "step": step,
                "start_us": a,
                "end_us": b,
                "service_ms": (b - a) / 1000,
                "busy_union_ms": busy / 1000,
                "idle_ms": (b - a - busy) / 1000,
                "idle_ratio": (b - a - busy) / (b - a),
                "main_busy_union_ms": length(iv(main)) / 1000,
                "internal_gap_ms": internal / 1000,
                "prelaunch_gap_ms": (intervals[0][0] - a) / 1000,
                "tail_gap_ms": (b - intervals[-1][1]) / 1000,
                "kernel_sum_ms": sum(row["duration"] for row in started) / 1000,
                "total_cost_ms": sum(row["duration"] + row["wait"] for row in started) / 1000,
                "maintain_union_ms": maintain_union / 1000,
                "maintain_overlap_ms": maintain_covered / 1000,
                "maintain_uncovered_ms": (maintain_union - maintain_covered) / 1000,
                "main_stream": main_stream,
                "attention_count": sum(role(row["op"]) == "SFA / fused Host load" for row in started),
                "op_counts": dict(collections.Counter(row["op"] for row in started)),
            }
        )
        for row in started:
            op_duration[row["op"]] += row["duration"]
            op_wait[row["op"]] += row["wait"]
            op_count[row["op"]] += 1
            op_samples[row["op"]].append(row["duration"])
        for label in sorted(set(role(row["op"]) for row in started)):
            group = [row for row in started if role(row["op"]) == label]
            group_active = [row for row in active if role(row["op"]) == label]
            categories[label].append(
                {
                    "kernel_sum_ms": sum(row["duration"] for row in group) / 1000,
                    "busy_union_ms": length(iv(group_active)) / 1000,
                    "wall_span_ms": (
                        max(row["start"] + row["duration"] for row in group) - min(row["start"] for row in group)
                    )
                    / 1000,
                    "total_cost_ms": sum(row["duration"] + row["wait"] for row in group) / 1000,
                    "calls": len(group),
                }
            )
        for left, right in zip(intervals, intervals[1:]):
            gap = right[0] - left[1]
            if gap < 20:
                continue
            before = max(
                (row for row in active if row["start"] + row["duration"] <= left[1] + 1),
                key=lambda row: row["start"] + row["duration"],
            )
            after = min((row for row in active if row["start"] >= right[0] - 1), key=lambda row: row["start"])
            bubbles.append(
                {"step": step, "start_us": left[1], "end_us": right[0], "gap_us": gap, "before": before, "after": after}
            )
        attention = [
            row for row in started if role(row["op"]) == "SFA / fused Host load" and row["stream"] == main_stream
        ]
        for layer, (left, right) in enumerate(zip(attention, attention[1:])):
            group = [
                row
                for row in started
                if row["stream"] == main_stream and left["start"] <= row["start"] < right["start"]
            ]
            typ = "MoE" if any("MoeGatingTopK" in row["op"] for row in group) else "Dense"
            label = typ
            if label not in first_layer_sequences:
                first_layer_sequences[label] = group
            layer_roles = collections.Counter()
            for row in group:
                layer_roles[role(row["op"])] += row["duration"] / 1000
            layers.append(
                {
                    "step": step,
                    "layer_after_attention": layer,
                    "type": label,
                    "wall_ms": (right["start"] - left["start"]) / 1000,
                    "kernel_sum_ms": sum(row["duration"] for row in group) / 1000,
                    "roles_ms": dict(layer_roles),
                }
            )
    n = len(steps)
    ops = [
        {
            "op": op,
            "calls_per_step": op_count[op] / n,
            "sum_ms_per_step": op_duration[op] / n / 1000,
            "mean_us": op_duration[op] / op_count[op],
            "median_us": statistics.median(op_samples[op]),
            "p90_us": sorted(op_samples[op])[int(0.9 * (len(op_samples[op]) - 1))],
            "max_us": max(op_samples[op]),
            "wait_ms_per_step": op_wait[op] / n / 1000,
            "total_cost_ms_per_step": (op_duration[op] + op_wait[op]) / n / 1000,
            "wait_ratio": op_wait[op] / (op_wait[op] + op_duration[op]) if op_wait[op] + op_duration[op] else 0,
        }
        for op in op_count
    ]
    wait_rank = sorted(ops, key=lambda row: row["total_cost_ms_per_step"], reverse=True)
    result = {
        "csv": str(path),
        "complete_steps": n,
        "steps": steps,
        "mean": {
            key: statistics.mean(step[key] for step in steps)
            for key in steps[0]
            if key.endswith("_ms") or key == "idle_ratio"
        },
        "top_ops": sorted(ops, key=lambda row: row["sum_ms_per_step"], reverse=True),
        "top_ops_with_wait": wait_rank,
        "wait_anchor_ops": [row for row in wait_rank[:10] if row["mean_us"] < 10 and row["wait_ratio"] > 0.95],
        "categories": {
            label: {key: statistics.mean(row[key] for row in group) for key in group[0]}
            for label, group in categories.items()
        },
        "bubbles": sorted(bubbles, key=lambda row: row["gap_us"], reverse=True)[:30],
        "layer_windows": layers,
        "layer_sequences": first_layer_sequences,
        "limitations": [
            "Rejection-to-rejection windows are one main-plus-draft MTP iteration; edge windows excluded.",
            "Kernel sums overlap across streams and are not additive TPOT.",
            "Maintain uncovered duration is not proof of a dependency stall.",
            "SFA-to-SFA windows are attention-aligned layer proxies, not exact Python layer boundaries.",
            "Trace does not expose internal Host transfer duration inside fused SFA separately.",
        ],
    }
    traces = list(path.parent.glob("trace_view.json"))
    if traces:
        data = json.loads(traces[0].read_text())
        events = data.get("traceEvents", data) if isinstance(data, dict) else data
        host = [
            event
            for event in events
            if event.get("ph") == "X"
            and event.get("cat") != "kernel"
            and event.get("cat") not in ("communication", "user_annotation")
            and event.get("name") != "MODEL_EXECUTE"
            and "ts" in event
            and "dur" in event
        ]
        for event in host:
            event["ts"] = float(event["ts"])
            event["dur"] = float(event["dur"])
        for bubble in result["bubbles"]:
            a, b = bubble["start_us"], bubble["end_us"]
            overlapping = [event for event in host if event["ts"] < b and event["ts"] + event["dur"] > a]
            bubble["host_events"] = [event["name"] for event in overlapping][:20]
            bubble["host_coverage_ratio"] = length(
                [(max(a, event["ts"]), min(b, event["ts"] + event["dur"])) for event in overlapping]
            ) / (b - a)
            sync = [
                event
                for event in overlapping
                if any(key in event["name"].lower() for key in ("synchronize", "memcpy", "waitevent", "notify_wait"))
            ]
            bubble["sync_coverage_ratio"] = length(
                [(max(a, event["ts"]), min(b, event["ts"] + event["dur"])) for event in sync]
            ) / (b - a)
            bubble["attribution"] = (
                "possible_sync_or_h2d"
                if bubble["sync_coverage_ratio"] >= 0.2
                else "possible_untraced_host_blocking"
                if bubble["host_coverage_ratio"] < 0.05
                else "possible_host_launch_lag"
            )
    metrics = result["mean"]
    gap = result["bubbles"][0]["gap_us"] / 1000 if result["bubbles"] else 0
    tags = []
    if metrics["idle_ratio"] >= 0.30 or gap >= max(1.0, 0.10 * metrics["service_ms"]):
        tags.append("DEVICE_IDLE_GAP_HEAVY")
    recurrence = len({row["step"] for row in bubbles}) / n >= 0.60
    if recurrence:
        tags.append("RECURRING_BUBBLE_PATTERN")
    if result["wait_anchor_ops"]:
        tags.append("WAIT_ANCHOR_FALSE_HOTSPOT")
    if metrics["maintain_union_ms"]:
        hidden = metrics["maintain_overlap_ms"] / metrics["maintain_union_ms"]
        tags.append("AICPU_MASKED_BUT_UNDESIRABLE" if hidden >= 0.9 else "AICPU_PARTIALLY_EXPOSED")
    for step in steps:
        step["anomaly_tags"] = []
        if step["idle_ratio"] >= 0.30:
            step["anomaly_tags"].append("DEVICE_IDLE_GAP_HEAVY")
        step["soft_root_cause_labels"] = sorted(
            {
                row.get("attribution", "insufficient_evidence")
                for row in result["bubbles"]
                if row["step"] == step["step"]
            }
        )
    result["anomaly_discovery"] = {
        "enabled": True,
        "dominant_group_id": "steady_decode_mtp3",
        "global_device_gap_analysis": {
            "capture_span_ms": sum(row["service_ms"] for row in steps),
            "device_busy_union_ms": sum(row["busy_union_ms"] for row in steps),
            "device_gap_ms": sum(row["idle_ms"] for row in steps),
            "device_gap_ratio": metrics["idle_ratio"],
            "largest_gap_ms": gap,
            "top_gap_windows": [
                {"start_us": row["start_us"], "end_us": row["end_us"], "duration_ms": row["gap_us"] / 1000}
                for row in result["bubbles"][:5]
            ],
        },
        "step_group_anomalies": [
            {
                "group_id": "steady_decode_mtp3",
                "group_size": n,
                "service_ms_avg": metrics["service_ms"],
                "device_busy_union_ms_avg": metrics["busy_union_ms"],
                "underfeed_ratio_avg": metrics["idle_ratio"],
                "prelaunch_gap_ms_avg": metrics["prelaunch_gap_ms"],
                "tail_gap_ms_avg": metrics["tail_gap_ms"],
                "internal_bubble_total_ms_avg": metrics["internal_gap_ms"],
                "recurring_bubble_pattern": recurrence,
                "dominant_idle_pattern": "internal_bubble",
                "dominant_anomaly_tags": tags,
                "requires_followup": bool(result["bubbles"]),
            }
        ],
        "bubble_windows": [
            {
                "bubble_id": str(i),
                "scope": "step_internal",
                "step_id": str(row["step"]),
                "group_id": "steady_decode_mtp3",
                "start_us": row["start_us"],
                "end_us": row["end_us"],
                "duration_ms": row["gap_us"] / 1000,
                "host_visible_coverage_ratio": row.get("host_coverage_ratio"),
                "sync_marker_overlap_ratio": row.get("sync_coverage_ratio"),
                "candidate_labels": [row.get("attribution", "insufficient_evidence")],
                "evidence_ops": [row["before"]["name"], row["after"]["name"]],
            }
            for i, row in enumerate(result["bubbles"])
        ],
        "wait_anchor_ops": [
            {
                "op_name": row["op"],
                "duration_us_avg": row["mean_us"],
                "wait_us_avg": row["wait_ms_per_step"] * 1000 / row["calls_per_step"],
                "total_cost_us_avg": row["total_cost_ms_per_step"] * 1000 / row["calls_per_step"],
                "wait_ratio": row["wait_ratio"],
                "is_false_hotspot_risk": True,
            }
            for row in result["wait_anchor_ops"]
        ],
        "soft_root_cause_summary": [
            {"label": label, "confidence": "low", "scope": "group"}
            for label in sorted({row.get("attribution", "insufficient_evidence") for row in result["bubbles"]})
        ],
        "requires_host_followup": bool(result["bubbles"]),
        "confidence": "medium",
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    current = analyze(options.profile)
    options.output.write_text(json.dumps(current, indent=2))
    print(json.dumps({"mean": current["mean"], "top_ops": current["top_ops"][:15]}, indent=2))


if __name__ == "__main__":
    main()
