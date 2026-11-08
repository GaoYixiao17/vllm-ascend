# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Compare complete decode token sequences across backends, independently of timing."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

DP_SIZE = 16
OUTPUT_TOKENS = 512
ROUNDS = (1, 2, 3)


def load_outputs(run, local_bs):
    summary = json.loads((run / "summary.json").read_text())
    if summary.get("status") != "passed":
        raise ValueError(f"Incomplete benchmark: {run}")
    rounds = {}
    for number in ROUNDS:
        folder = run / f"bs{local_bs}-r{number}"
        ranks = {str(rank): Counter() for rank in range(DP_SIZE)}
        files = sorted(folder.glob("item*/result.json"))
        for path in files:
            record = json.loads(path.read_text())
            rank = str(record.get("rank"))
            if rank not in ranks:
                raise ValueError(f"Invalid DP rank {rank}: {path}")
            try:
                tokens = record["response"]["choices"][0]["token_ids"]
            except (KeyError, IndexError, TypeError) as error:
                raise ValueError(f"Missing token IDs: {path}") from error
            if (
                not isinstance(tokens, list)
                or len(tokens) != OUTPUT_TOKENS
                or any(type(token) is not int or token < 0 for token in tokens)
            ):
                raise ValueError(f"Require {OUTPUT_TOKENS} integer token IDs: {path}")
            ranks[rank][tuple(tokens)] += 1
        for rank, sequences in ranks.items():
            count = sum(sequences.values())
            if count != local_bs:
                raise ValueError(f"{folder}: DP rank {rank} has {count} sequences; require {local_bs}")
        rounds[str(number)] = ranks
    return rounds


def signatures(rounds):
    return {
        number: {
            rank: {
                hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(): count
                for tokens, count in sorted(sequences.items())
            }
            for rank, sequences in ranks.items()
        }
        for number, ranks in rounds.items()
    }


def compare(baseline, candidate, local_bs=1):
    if local_bs <= 0:
        raise ValueError("local_bs must be positive")
    expected, actual = load_outputs(baseline, local_bs), load_outputs(candidate, local_bs)
    differences = {}
    for number in expected:
        for rank in expected[number]:
            old, new = expected[number][rank], actual[number][rank]
            if old == new:
                continue
            # Cancel equal sequences before pairing unmatched ones. For BS1
            # this is the unique pair; larger batches have no client ordering.
            unmatched_old = sorted((old - new).elements())
            unmatched_new = sorted((new - old).elements())
            pairs = []
            for left, right in zip(unmatched_old, unmatched_new):
                index = next(index for index, (a, b) in enumerate(zip(left, right)) if a != b)
                pairs.append({"token_index": index, "baseline_token": left[index], "candidate_token": right[index]})
            differences.setdefault(number, {})[rank] = pairs
    repeatable_old = all(expected[str(number)] == expected["1"] for number in ROUNDS)
    repeatable_new = all(actual[str(number)] == actual["1"] for number in ROUNDS)
    return {
        "status": "passed" if not differences and repeatable_old and repeatable_new else "different",
        "baseline": str(baseline.resolve()),
        "candidate": str(candidate.resolve()),
        "comparison": "Token sequence multisets per round and DP rank; no comparison of client item ordinals",
        "token_index_base": 0,
        "unmatched_pairing": "unique for BS1; lexicographic pairing of unmatched sequences for larger batches",
        "local_bs": local_bs,
        "dp_size": DP_SIZE,
        "output_tokens": OUTPUT_TOKENS,
        "formal_rounds": list(ROUNDS),
        "complete_sequences_per_backend": len(ROUNDS) * DP_SIZE * local_bs,
        "all_outputs_match": not differences,
        "baseline_rounds_repeatable": repeatable_old,
        "candidate_rounds_repeatable": repeatable_new,
        "first_differences_per_round_per_rank": differences,
        "baseline_signatures": signatures(expected),
        "candidate_signatures": signatures(actual),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Primary golden: MemFabric Gather/resident-SFA run")
    parser.add_argument("candidate", type=Path, help="Candidate KVIO mock run")
    parser.add_argument("--local-bs", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(args.baseline, args.candidate, args.local_bs)
    except (OSError, ValueError) as error:
        result = {"status": "invalid", "error": str(error)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if not key.endswith("_signatures")}, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
