import json
import sys
from pathlib import Path


def main():
    case = Path(sys.argv[1])
    label = sys.argv[2]
    bs = int(sys.argv[3])
    proof = []
    for file in sorted(case.glob("prefix-layout-dp*.jsonl")):
        rows = [json.loads(line) for line in file.read_text().splitlines() if json.loads(line)["label"] == label]
        assert len(rows) == bs, (file.name, label, len(rows), bs)
        if bs == 1:
            assert all(x["cached_prefix_tokens"] == 0 for x in rows)
            continue
        cached = rows[0]["cached_prefix_tokens"]
        assert cached >= 65024 and cached % 128 == 0
        assert all(x["cached_prefix_tokens"] == cached for x in rows), (
            file.name,
            [x["cached_prefix_tokens"] for x in rows],
        )
        blocks = cached // 128
        for component in ["main_ids", "indexer_ids"]:
            prefix = rows[0][component][:blocks]
            assert len(prefix) == blocks and len(set(prefix)) == blocks
            tailsets = []
            for row in rows:
                assert row[component][:blocks] == prefix, (file.name, component, "prefix is not shared")
                tail = set(row[component][blocks:])
                assert tail and (not tail.intersection(prefix))
                tailsets.append(tail)
            assert sum(map(len, tailsets)) == len(set().union(*tailsets)), (file.name, component, "tails alias")
        proof.append(
            {
                "rank": file.stem,
                "requests": len(rows),
                "shared_full_blocks_per_group": blocks,
                "shared_tokens": cached,
                "private_tail_disjoint": True,
            }
        )
    assert len(proof) in ([0] if bs == 1 else [8]), len(proof)
    (case / f"{label}-prefix-proof.json").write_text(json.dumps({"passed": True, "ranks": proof}, indent=2) + "\n")
    print("PREFIX_LAYOUT_AUDIT_PASS", case, label, len(proof))


if __name__ == "__main__":
    main()
