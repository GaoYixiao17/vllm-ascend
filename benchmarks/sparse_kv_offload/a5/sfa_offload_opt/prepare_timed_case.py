import json
import shlex
import shutil
import sys
from pathlib import Path

node = sys.argv[1]
root = Path("/experiment" if node == "112" else "/tmp/dp16-validation-20261025")
old = root / "replay-sfa-opt-nosplit-dp16-20261025"
new = root / "replay-sfa-opt-timed-dp16-20261026"
new.mkdir()
shutil.copytree(old / "bootstrap", new / "bootstrap", ignore=shutil.ignore_patterns("__pycache__"))
for p in (new / "bootstrap").rglob("*.py"):
    p.write_text(p.read_text().replace(str(old), str(new)))
shutil.copy2(root / "benchmark_emit_stamp.py", new / "bootstrap/benchmark_emit_stamp.py")
p = new / "bootstrap/sitecustomize.py"
p.write_text("import benchmark_emit_stamp\n" + p.read_text())
a = json.loads((old / "command.json").read_text())
a[a.index("--max-model-len") + 1] = "69632"
a[a.index("--num-gpu-blocks-override") + 1] = "6656"
(new / "command.json").write_text(json.dumps(a, indent=2) + "\n")
s = (old / "launch.sh").read_text().replace(str(old), str(new))
s = "\n".join(x for x in s.splitlines() if not x.startswith("exec "))
(new / "launch.sh").write_text(s + "\nexec " + shlex.join(a) + "\n")
m = json.loads((old / "experiment.json").read_text())
m.update(
    case=new.name,
    measurement="16 receive processes; stamp before SSE send; parse/write only after all streams received",
    max_model_len=69632,
    num_blocks=6656,
    cpu_pool_gib=48,
)
(new / "experiment.json").write_text(json.dumps(m, indent=2) + "\n")
print(new)
