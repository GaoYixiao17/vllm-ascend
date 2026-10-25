import json
import shlex
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

root = Path("/home/bob/dp16-validation-20261025")
remote = "/tmp/dp16-validation-20261025"
case = sys.argv[1]
stage = remote + "/" + case
status = root / ("driver-status-" + case + ".json")


def record(phase, **kw):
    status.write_text(json.dumps({"phase": phase, "time": time.time(), **kw}, indent=2) + "\n")


def execute(args, **kw):
    return subprocess.run(["ssh", "bob@192.168.0.100", "docker", "exec", "va-pr24-validation-20261024"] + args, **kw)


def control(label):
    code = (
        "from pathlib import Path; import json,time; r=Path('/tmp/dp16-validation-20261025/coord'); p=r/'ready'/"
        + repr(label)
        + (
            "; a=r/'ready-archive'; a.mkdir(exist_ok=True); p.rename(a/(p.name+'-'+str(t"
            "ime.time_ns()))) if p.exists() else None; t=r/'control.tmp'; t.write_text("
        )
        + repr(json.dumps({"label": label, "bs": 12, "profile": False}))
        + "); t.replace(r/'control.json')"
    )
    execute(["python", "-c", shlex.quote(code)], check=True, stdout=subprocess.DEVNULL)


try:
    record("waiting_for_health")
    deadline = time.monotonic() + 1800
    while True:
        for node in ["112", "100"]:
            if node == "112":
                p = root / case / "supervisor-state.json"
                s = json.loads(p.read_text()) if p.exists() else {}
            else:
                p = execute(["cat", stage + "/supervisor-state.json"], capture_output=True, text=True)
                s = json.loads(p.stdout) if p.returncode == 0 else {}
            assert s.get("phase") != "exited", (node, s)
        try:
            with urllib.request.urlopen("http://192.168.0.100:8916/health", timeout=3) as r:
                assert r.status == 200
            break
        except OSError:
            if time.monotonic() > deadline:
                raise TimeoutError("model startup")
            time.sleep(5)
    results = []
    for i in [0, 1]:
        label = f"bs12-sfa-opt-r{i}"
        control(label)
        record("running", label=label, rounds=results)
        with (root / f"{case}-client-r{i}.log").open("w") as log:
            p = execute(
                [
                    "python",
                    remote + "/runner16-opt/client.py",
                    "--port",
                    "8916",
                    "--input",
                    "/previous/mxfp4-offload/input",
                    "--output-root",
                    stage,
                    "--local-bs",
                    "12",
                    "--run",
                    label,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=3600,
            )
        with (root / f"{case}-validation-r{i}.log").open("w") as log:
            execute(
                [
                    "python",
                    remote + "/replay_check.py",
                    stage + "/" + label,
                    "12",
                    stage + f"/validation-r{i}.json",
                    remote + "/replay-hbm/validation-r0.json",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=240,
                check=True,
            )
        results.append(
            {
                "label": label,
                "correctness_passed": True,
                "client_returncode": p.returncode,
                "formal_timing_passed": p.returncode == 0,
            }
        )
        record("round_passed", rounds=results)
    record(
        "passed",
        rounds=results,
        correctness_passed=True,
        formal_performance_passed=all(r["formal_timing_passed"] for r in results),
    )
except Exception:
    record("failed", error=traceback.format_exc())
    raise
