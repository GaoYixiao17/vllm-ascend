import json
import shlex
import subprocess
import time
import traceback
import urllib.request
from pathlib import Path

root = Path("/home/bob/dp16-validation-20261025")
remote = "/tmp/dp16-validation-20261025"
case = "replay-sfa-opt-timed-dp16-v2-20261026"
stage = remote + "/" + case
status = root / "timed-stage-status-v2.json"
prefix = ["ssh", "bob@192.168.0.100", "docker", "exec", "va-pr24-validation-20261024"]


def execute(args, **kw):
    return subprocess.run(prefix + args, **kw)


def record(phase, **kw):
    status.write_text(json.dumps({"phase": phase, "time": time.time(), **kw}, indent=2) + "\n")


try:
    record("waiting_for_health")
    deadline = time.monotonic() + 1800
    while True:
        a = json.loads((root / case / "supervisor-state.json").read_text())
        p = execute(["cat", stage + "/supervisor-state.json"], capture_output=True, text=True)
        b = json.loads(p.stdout)
        assert a["phase"] != "exited" and b["phase"] != "exited", (a, b)
        try:
            with urllib.request.urlopen("http://192.168.0.100:8926/health", timeout=2) as response:
                assert response.status == 200
            break
        except OSError:
            assert time.monotonic() < deadline, "startup timeout"
            time.sleep(5)
    results = []
    plan = [(512, True, 0), (512, False, 1), (2048, True, 0), (2048, False, 1), (2048, False, 2), (2048, False, 3)]
    for tokens, warm, i in plan:
        label = f"bs12-timed-{tokens}-r{i}"
        control = {"label": label, "bs": 12, "profile": False}
        code = (
            "from pathlib import Path;import json,time;r=Path('/tmp/dp16-validation-20261025/coord');p=r/'ready'/"
            + repr(label)
            + (
                ";a=r/'ready-archive';a.mkdir(exist_ok=True);p.rename(a/(p.name+'-'+str(time"
                ".time_ns()))) if p.exists() else None;t=r/'control.tmp';t.write_text("
            )
            + repr(json.dumps(control))
            + ");t.replace(r/'control.json')"
        )
        execute(["python", "-c", shlex.quote(code)], check=True)
        record("running", label=label, results=results)
        end = 464 if tokens == 512 else 1920
        begin = 80 if tokens == 512 else 256
        args = [
            "python",
            remote + "/client_timed_mp.py",
            "--port",
            "8926",
            "--input",
            "/previous/mxfp4-offload/input",
            "--output-root",
            stage,
            "--run",
            label,
            "--reference",
            remote + "/replay-hbm/validation-r0.json",
            "--output-tokens",
            str(tokens),
            "--stable-begin",
            str(begin),
            "--stable-end",
            str(end),
            "--min-tokens",
            "192",
            "--min-window-seconds",
            "2",
        ]
        if warm:
            args += ["--warmup"]
        with (root / f"{label}-client.log").open("w") as f:
            p = execute(args, stdout=f, stderr=subprocess.STDOUT, timeout=2400)
        q = execute(["cat", stage + "/" + label + "/summary.json"], capture_output=True, text=True)
        assert q.returncode == 0, (label, p.returncode)
        s = json.loads(q.stdout)
        assert s["correctness_passed"]
        results.append({"label": label, "returncode": p.returncode, "summary": s})
        record("round_finished", label=label, results=results)
        if tokens == 2048 and not warm:
            assert s["formal_timing_passed"], s.get("timing_failure")
    record("passed", results=results)
except BaseException:
    record("failed", error=traceback.format_exc(), results=locals().get("results", []))
    raise
