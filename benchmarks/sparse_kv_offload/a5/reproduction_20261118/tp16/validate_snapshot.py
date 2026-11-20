import hashlib
import json
from pathlib import Path

import torch

root = Path("/tmp/kvio-tp16-20261118/capture")
records = []
for folder in sorted(root.glob("rank*")):
    m = json.loads((folder / "manifest.json").read_text())
    assert m["prompt_tokens"] == 4096 and len(m["layers"]) == 11
    seen = set()
    for layer in m["layers"]:
        ref = json.loads((root / "rank0/manifest.json").read_text())
        reference = next(x for x in ref["layers"] if x["layer"] == layer["layer"])
        assert layer["components"] == reference["components"]
        f = root / "rank0" / layer["file"]
        assert hashlib.sha256(f.read_bytes()).hexdigest() == reference["file_sha256"]
        d = torch.load(f, map_location="cpu", weights_only=True)
        assert set(d) == set(layer["components"])
        for name, t in d.items():
            info = layer["components"][name]
            assert list(t.shape) == info["shape"] and str(t.dtype) == info["dtype"]
            assert info["external_block_size"] == 128 and info["scale"] == 1 and t.shape[0] == 32
            assert hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() == info["sha256"]
            seen.add((layer["layer"], name))
    records.append({"rank": m["tp_rank"], "components": len(seen), "status": "PASS"})
assert len(records) in (8, 9)
(root.parent / "snapshot-validation.json").write_text(json.dumps(records, indent=2))
print(json.dumps(records))
