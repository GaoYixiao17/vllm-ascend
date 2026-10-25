import json
import shlex
import subprocess
import time
import traceback
import urllib.request
from pathlib import Path

root = Path("/home/bob/dp16-validation-20261025")
report = Path("/home/bob/sfa-offload-opt-bs-sweep-20261026")
remote = "/tmp/dp16-validation-20261025"
status = report / "status.json"
results = []
children = []
case = None


def run(node, args, **kw):
    c = (
        ["docker", "exec", "va-dp16-validation-20261025"] + args
        if node == "112"
        else ["ssh", "bob@192.168.0.100", shlex.join(["docker", "exec", "va-pr24-validation-20261024"] + args)]
    )
    return subprocess.run(c, **kw)


def record(phase, **kw):
    status.write_text(json.dumps({"phase": phase, "time": time.time(), "results": results, **kw}, indent=2) + "\n")


def control(label, bs):
    code = (
        (
            "from pathlib import Path;import json;r=Path('/tmp/dp16-validation-20261025/"
            "coord');t=r/'control.tmp';t.write_text("
        )
        + repr(json.dumps({"label": label, "bs": bs, "profile": False}))
        + ");t.replace(r/'control.json')"
    )
    run("100", ["python", "-c", code], check=True)


def stop():
    global children
    if case:
        for node, r in [("100", remote), ("112", "/experiment")]:
            run(node, ["python", r + "/stop_server.py", r + "/" + case], stdout=subprocess.DEVNULL, check=False)
    for p, f in children:
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.terminate()
        f.close()
    children = []


try:
    record("starting")
    coordlog = (report / "coord.log").open("w")
    coord = subprocess.Popen(
        [
            "ssh",
            "bob@192.168.0.100",
            shlex.join(["docker", "exec", "va-pr24-validation-20261024", "python", remote + "/start_opt_coord.py"]),
        ],
        stdout=coordlog,
        stderr=subprocess.STDOUT,
    )
    time.sleep(2)
    assert coord.poll() is None, "coordinator failed"
    for bs in [16, 24, 32]:
        case = f"replay-sfa-opt-bs{bs}-dp16-v2-20261026"
        control(f"sweep-bs{bs}-startup", bs)
        record("preparing", bs=bs, case=case)
        for node, r in [("100", remote), ("112", "/experiment")]:
            run(node, ["python", r + "/prepare_bs_sweep.py", node, str(bs)], check=True)
        for node, r in [("100", remote), ("112", "/experiment")]:
            f = (report / f"bs{bs}-supervisor-{node}.log").open("w")
            cmd = (
                ["docker", "exec", "va-dp16-validation-20261025", "python", r + "/supervise.py", r + "/" + case]
                if node == "112"
                else [
                    "ssh",
                    "bob@192.168.0.100",
                    shlex.join(
                        ["docker", "exec", "va-pr24-validation-20261024", "python", r + "/supervise.py", r + "/" + case]
                    ),
                ]
            )
            p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
            children.append((p, f))
        record("loading", bs=bs, case=case)
        deadline = time.monotonic() + 2400
        while True:
            assert all(p.poll() is None for p, f in children), "model supervisor exited"
            try:
                with urllib.request.urlopen("http://192.168.0.100:8936/health", timeout=2) as response:
                    assert response.status == 200
                break
            except OSError:
                assert time.monotonic() < deadline, "health timeout"
                time.sleep(5)
        for i in range(4):
            label = f"bs{bs}-sweep-2048-r{i}"
            control(label, bs)
            record("running", bs=bs, case=case, label=label)
            args = [
                "python",
                remote + "/client_timed_mp.py",
                "--port",
                "8936",
                "--local-bs",
                str(bs),
                "--input",
                "/previous/mxfp4-offload/input",
                "--output-root",
                remote + "/" + case,
                "--run",
                label,
                "--reference",
                remote + "/replay-hbm/validation-r0.json",
                "--output-tokens",
                "2048",
                "--stable-begin",
                "256",
                "--stable-end",
                "1920",
                "--min-tokens",
                "192",
                "--min-window-seconds",
                "2",
            ]
            if i == 0:
                args += ["--warmup"]
            with (report / f"{label}-client.log").open("w") as f:
                p = run("100", args, stdout=f, stderr=subprocess.STDOUT, timeout=3000)
            q = run("100", ["cat", remote + "/" + case + "/" + label + "/summary.json"], capture_output=True, text=True)
            assert q.returncode == 0, (label, p.returncode, "missing summary")
            s = json.loads(q.stdout)
            results.append({"bs": bs, "label": label, "returncode": p.returncode, "summary": s})
            record("round_finished", bs=bs, case=case, label=label)
            assert s["correctness_passed"]
            assert i == 0 or s["formal_timing_passed"], s.get("timing_failure")
        record("stopping_case", bs=bs, case=case)
        stop()
        case = None
        time.sleep(10)
    record("passed")
except BaseException:
    record("failed", case=case, error=traceback.format_exc())
    raise
finally:
    stop()
    code = (
        "from pathlib import Path;import os,signal;r=Path('/tmp/dp16-validation-2026"
        "1025');p=int((r/'coord-opt.pid').read_text());assert b'start_opt_coord.py' "
        "in Path(f'/proc/{p}/cmdline').read_bytes();os.kill(p,signal.SIGTERM)"
    )
    run("100", ["python", "-c", code], check=False)
