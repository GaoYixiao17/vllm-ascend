import hashlib
import json
import shutil
import sys
from pathlib import Path

node, world = sys.argv[1:]
root = Path("/experiment" if node == "112" else "/tmp/dp16-validation-20261025")
name = "replay-sfa-opt-nosplit-dp" + world + "-20261025"
old = root / ("replay-sfa-opt-dp8-full-v4-20261025" if world == "8" else "replay-sfa-opt-v2-20261025")
new = root / name
new.mkdir()
shutil.copytree(old / "bootstrap", new / "bootstrap", ignore=shutil.ignore_patterns("__pycache__"))
for p in list((new / "bootstrap").rglob("*.py")):
    p.write_text(p.read_text().replace(str(old), str(new)).replace("sfa-opt-opp-topkfix", "sfa-opt-opp-nosplit-v2"))
for f in ["launch.sh", "command.json", "experiment.json"]:
    (new / f).write_text(
        (old / f).read_text().replace(str(old), str(new)).replace("sfa-opt-opp-topkfix", "sfa-opt-opp-nosplit-v2")
    )
m = json.loads((new / "experiment.json").read_text())
m.update(
    case=name,
    sfa_mode="all shapes sfa_offload_opt; host-selected unsplit TND; no oldSFA fallback",
    binding_sha256=hashlib.sha256((root / "sfa_opt_binding.so").read_bytes()).hexdigest(),
    kernel_hashes={
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "sfa-opt-opp-nosplit-v2").rglob("*.o")
    },
)
(new / "experiment.json").write_text(json.dumps(m, indent=2) + "\n")
print(new)
