import json
import shlex
import shutil
import sys
from pathlib import Path

node = sys.argv[1]
root = Path("/experiment" if node == "112" else "/tmp/dp16-validation-20261025")
old = root / "replay-sfa-opt-timed-dp16-20261026"
new = root / "replay-sfa-opt-timed-dp16-v2-20261026"
new.mkdir()
shutil.copytree(old / "bootstrap", new / "bootstrap", ignore=shutil.ignore_patterns("__pycache__"))
for p in (new / "bootstrap").rglob("*.py"):
    p.write_text(p.read_text().replace(str(old), str(new)))
a = json.loads((old / "command.json").read_text())
a[a.index("--port") + 1] = "8926"
a[a.index("--data-parallel-rpc-port") + 1] = "29926"
k = json.loads(a[a.index("--kv-transfer-config") + 1])
k["kv_port"] = 44180
a[a.index("--kv-transfer-config") + 1] = json.dumps(k)
(new / "command.json").write_text(json.dumps(a, indent=2) + "\n")
s = (old / "launch.sh").read_text().replace(str(old), str(new))
s = "\n".join(x for x in s.splitlines() if not x.startswith("exec "))
(new / "launch.sh").write_text(s + "\nexport VLLM_PORT=56910 VLLM_DP_MASTER_PORT=57010\nexec " + shlex.join(a) + "\n")
shutil.copy2(old / "experiment.json", new / "experiment.json")
print(new)
