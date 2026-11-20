import json
from pathlib import Path

p = Path("/tmp/kvio-tp16-20261118/ubc")
rows = []
for f in sorted(p.glob("storage-rank*.jsonl")):
    events = [json.loads(line) for line in f.read_text().splitlines()]
    reg = [e for e in events if e["event"] == "registered"][-1]
    done = [e for e in events if e["event"] == "boundary" and e.get("finished")][-1]
    t = done["transport"]
    s = done["stats"]
    assert reg["runtime"] == "UbcRuntimeAdapter" and t["failed"] == 0 and t["complete"] >= 1
    assert len(t["component_keys"]) == (21 if t["tp_rank"] == 0 else 10)
    assert done["time"] >= reg["time"]
    assert not [e for e in events if e["event"] == "snapshot_failed"]
    rows.append(
        {
            "rank": t["tp_rank"],
            "components": len(t["component_keys"]),
            "received_bytes": t["bytes"],
            "complete": t["complete"],
            "failed": t["failed"],
            "get_descriptors": s["get_descriptors"],
            "put_descriptors": s["put_descriptors"],
            "put_bytes": s["put_bytes"],
            "runtime": reg["runtime"],
        }
    )
assert len(rows) == 8
(p / "rank-audit.json").write_text(json.dumps(rows, indent=2) + "\n")
print(json.dumps(rows))
