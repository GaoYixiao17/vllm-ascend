import collections
import hashlib
import json
import sys
from pathlib import Path


def signatures(folder):
    rows = list(folder.glob("item*/result.json"))
    assert len(rows) == 24, (folder, len(rows))
    result = {str(rank): collections.Counter() for rank in range(8)}
    for p in rows:
        d = json.loads(p.read_text())
        response = d["response"]
        ids = response["choices"][0]["token_ids"]
        assert len(ids) == 512 and any(ids)
        assert response["usage"]["prompt_tokens"] == 65536 and response["usage"]["completion_tokens"] == 512
        result[str(d["rank"])][hashlib.sha256(json.dumps(ids).encode()).hexdigest()] += 1
    assert all(sum(x.values()) == 3 for x in result.values())
    return result


actual, reference = map(Path, sys.argv[1:])
assert signatures(actual) == signatures(reference), "Warmup output differs from verified HBM reference"
print("Warmup full 512-token outputs match HBM before timing.", flush=True)
