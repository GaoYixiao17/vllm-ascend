# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Compare decode outputs as multisets within each DP rank and round."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--dp-size", type=int, default=8)
    options = parser.parse_args()
    if options.dp_size <= 0:
        parser.error("dp-size must be positive")
    expected_ranks = {str(rank) for rank in range(options.dp_size)}
    rounds = sorted(options.run.glob("bs*-r[123]"))
    assert len(rounds) == 3
    outputs = {}
    for folder in rounds:
        ranks = {}
        for item in sorted(folder.glob("item*/result.json")):
            row = json.loads(item.read_text())
            ids = row["response"]["choices"][0]["token_ids"]
            signature = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            rank = str(row["rank"])
            ranks.setdefault(rank, Counter())[signature] += 1
        assert set(ranks) == expected_ranks, f"Unexpected DP ranks in {folder}: {sorted(ranks)}"
        outputs[folder.name] = {rank: dict(counter) for rank, counter in ranks.items()}
    reference = outputs[rounds[0].name]
    result = {
        "dp_size": options.dp_size,
        "comparison": "Token ID sequence multisets per DP rank; client ordinal is not scheduler row identity.",
        "rounds": outputs,
        "matching_ranks": {
            label: [rank for rank in reference if ranks[rank] == reference[rank]] for label, ranks in outputs.items()
        },
    }
    result["all_rounds_match"] = all(set(ranks) == expected_ranks for ranks in result["matching_ranks"].values())
    (options.run / "repeatability.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "rounds"}, indent=2))
    if not result["all_rounds_match"]:
        raise SystemExit("Decode outputs differ between timing rounds; see repeatability.json")


if __name__ == "__main__":
    main()
