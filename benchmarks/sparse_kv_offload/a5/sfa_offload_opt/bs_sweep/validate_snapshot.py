"""Validate real input/snapshot pairing and calculate unshared KV payload capacity."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def validate(input_dir, snapshot, kv_budget_gib=38.19):
    request = input_dir / "request.json"
    tokens = json.loads((input_dir / "tokenize.json").read_text())["tokens"]
    summary = json.loads((input_dir / "capture_summary.json").read_text())
    assert len(tokens) == 65536
    assert summary["status"] == "captured_rank_consistency_passed"
    assert hashlib.sha256(request.read_bytes()).hexdigest() == summary["request_sha256"]
    manifest = json.loads((snapshot / "manifest.json").read_text())
    assert manifest["prompt_tokens"] == len(tokens) and len(manifest["layers"]) == 79
    byte_sizes = {"torch.float8_e4m3fn": 1, "torch.int8": 1, "torch.float32": 4, "torch.bfloat16": 2}
    components = {}
    for layer in manifest["layers"]:
        file = snapshot / layer["file"]
        assert file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == layer["file_sha256"]
        for name, info in layer["components"].items():
            components[name] = components.get(name, 0) + math.prod(info["shape"]) * byte_sizes[info["dtype"]]
    total = sum(components.values())
    capacities = []
    for output_tokens in [0, 2048, 4096]:
        length = len(tokens) + output_tokens
        gib = total * length / len(tokens) / 2**30
        capacities.append(
            {
                "input_tokens": len(tokens),
                "output_tokens": output_tokens,
                "kv_payload_gib": gib,
                "payload_only_upper_bound_per_rank": math.floor(kv_budget_gib / gib),
            }
        )
    return {
        "validated": True,
        "layers": 79,
        "components_bytes": components,
        "kv_payload_bytes": total,
        "bytes_per_token": total / len(tokens),
        "kv_budget_gib": kv_budget_gib,
        "capacity_estimates": capacities,
        "limit": (
            "Payload-only estimates; exclude allocator padding, null/lookahead blocks "
            "and extra runtime memory. Not a no-prefix concurrency test."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--kv-budget-gib", type=float, default=38.19)
    options = parser.parse_args()
    print(json.dumps(validate(options.input, options.snapshot, options.kv_budget_gib), indent=2))


if __name__ == "__main__":
    main()
