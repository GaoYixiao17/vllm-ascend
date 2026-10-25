import json
import shlex
import subprocess
import time
import traceback
import urllib.request
from pathlib import Path


def main():
    # Preserve the complete capture sequence and its failure cleanup together.
    report = Path("/home/bob/sfa-offload-opt-bs-sweep-20261026")
    remote = "/tmp/dp16-validation-20261025"
    status = report / "hbm-reference-status.json"
    results = []
    children = []
    case = "replay-prefix-hbm-reference-dp16-v2-20261026"

    def run(node, args, **kw):
        cmd = (
            ["docker", "exec", "va-dp16-validation-20261025"] + args
            if node == "112"
            else ["ssh", "bob@192.168.0.100", shlex.join(["docker", "exec", "va-pr24-validation-20261024"] + args)]
        )
        return subprocess.run(cmd, **kw)

    def record(phase, **kw):
        status.write_text(
            json.dumps({"phase": phase, "time": time.time(), "case": case, "results": results, **kw}, indent=2) + "\n"
        )

    def control(label, bs):
        code = (
            "from pathlib import Path;r=Path('/tmp/dp16-validation-20261025/coord');t=r/'control.tmp';t.write_text("
            + repr(json.dumps({"label": label, "bs": bs, "profile": False}))
            + ");t.replace(r/'control.json')"
        )
        run("100", ["python", "-c", code], check=True)

    try:
        record("starting")
        f = (report / "hbm-reference-coord.log").open("w")
        coord = subprocess.Popen(
            [
                "ssh",
                "bob@192.168.0.100",
                shlex.join(["docker", "exec", "va-pr24-validation-20261024", "python", remote + "/start_opt_coord.py"]),
            ],
            stdout=f,
            stderr=subprocess.STDOUT,
        )
        time.sleep(2)
        assert coord.poll() is None
        control("prefix-startup", 1)
        for node, r in [("100", remote), ("112", "/experiment")]:
            run(node, ["python", r + "/prepare_prefix_hbm_reference.py", node], check=True)
        for node, r in [("100", remote), ("112", "/experiment")]:
            f = (report / f"hbm-reference-supervisor-{node}.log").open("w")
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
        record("loading")
        deadline = time.monotonic() + 1200
        while True:
            assert all((p.poll() is None for p, f in children)), "supervisor exited"
            for node, r in [("112", "/experiment"), ("100", remote)]:
                q = run(
                    node,
                    [
                        "python",
                        "-c",
                        "from pathlib import Path;p=Path("
                        + repr(r + "/" + case + "/service.log")
                        + (
                            ");s=p.read_text() if p.exists() else '';"
                            "assert 'EngineCore failed to start' not in s and 'WorkerProc hit an exception' "
                            "not in s"
                        ),
                    ],
                    capture_output=True,
                    text=True,
                )
                assert q.returncode == 0, (node, "startup worker failed; see service.log")
            try:
                with urllib.request.urlopen("http://192.168.0.100:8956/health", timeout=2) as response:
                    assert response.status == 200
                break
            except OSError:
                assert time.monotonic() < deadline, "health timeout"
                time.sleep(5)
        plan = [(1, 512, 0, True)] + [(bs, 2048, 0, True) for bs in [12, 16, 24, 32]]
        for bs, tokens, i, warmup in plan:
            label = f"bs{bs}-hbm-reference-{tokens}-r{i}"
            control(label, bs)
            record("running", bs=bs, label=label)
            args = [
                "python",
                remote + "/client_capture_hbm_reference.py",
                "--port",
                "8956",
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
                str(tokens),
                "--stable-begin",
                str(80 if tokens == 512 else 256),
                "--stable-end",
                str(464 if tokens == 512 else 1920),
                "--min-tokens",
                "192",
                "--min-window-seconds",
                "2",
            ]
            if warmup:
                args += ["--warmup"]
            with (report / f"{label}-client.log").open("w") as f:
                p = run("100", args, stdout=f, stderr=subprocess.STDOUT, timeout=2400)
            q = run("100", ["cat", remote + "/" + case + "/" + label + "/summary.json"], capture_output=True, text=True)
            assert q.returncode == 0, (label, "missing summary", p.returncode)
            s = json.loads(q.stdout)
            results.append({"bs": bs, "label": label, "returncode": p.returncode, "summary": s})
            record("round_finished", bs=bs, label=label)
            assert s["correctness_passed"]
            assert warmup or s["formal_timing_passed"], s.get("timing_failure")
        record("passed")
    except BaseException:
        record("failed", error=traceback.format_exc())
        raise
    finally:
        for node, r in [("100", remote), ("112", "/experiment")]:
            run(node, ["python", r + "/stop_server.py", r + "/" + case], stdout=subprocess.DEVNULL, check=False)
        for p, f in children:
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.terminate()
            f.close()
        code = (
            "from pathlib import Path;import os,signal;"
            "p=int(Path('/tmp/dp16-validation-20261025/coord-opt.pid').read_text());"
            "assert b'start_opt_coord.py' in Path(f'/proc/{p}/cmdline').read_bytes();"
            "os.kill(p,signal.SIGTERM)"
        )
        run("100", ["python", "-c", code], check=False)


if __name__ == "__main__":
    main()
