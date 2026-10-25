import json
import shlex
import statistics
import subprocess
import time
import traceback
import urllib.request
from pathlib import Path


def main():
    # Keep the tested startup/measurement/cleanup sequence in one orchestrator.
    report = Path("/home/bob/sfa-offload-opt-bs-sweep-20261026")
    remote = "/tmp/dp16-validation-20261025"
    case = "replay-sfa-opt-matched-hot-dp16-20261026"
    reference = "replay-prefix-hbm-reference-dp16-v2-20261026"
    status = report / "matched-hot-status.json"
    results = []
    stages = []
    children = []

    def run(node, args, **kw):
        c = (
            ["docker", "exec", "va-dp16-validation-20261025"] + args
            if node == "112"
            else ["ssh", "bob@192.168.0.100", shlex.join(["docker", "exec", "va-pr24-validation-20261024"] + args)]
        )
        return subprocess.run(c, **kw)

    def record(phase, **kw):
        status.write_text(
            json.dumps(
                {"phase": phase, "time": time.time(), "case": case, "results": results, "stages": stages, **kw},
                indent=2,
            )
            + "\n"
        )

    def control(label, bs):
        code = (
            "from pathlib import Path;r=Path('/tmp/dp16-validation-20261025/coord');t=r/'control.tmp';t.write_text("
            + repr(json.dumps({"label": label, "bs": bs, "profile": False}))
            + ");t.replace(r/'control.json')"
        )
        run("100", ["python", "-c", code], check=True)

    def counters():
        with urllib.request.urlopen("http://192.168.0.100:8966/metrics", timeout=10) as response:
            s = response.read().decode()
        return {
            line.rsplit(" ", 1)[0]: float(line.rsplit(" ", 1)[1])
            for line in s.splitlines()
            if line.startswith("vllm:spec_decode_") and "_total{" in line
        }

    def total(counts, name):
        return sum((v for k, v in counts.items() if k.split("{")[0] == "vllm:" + name))

    def measure(bs, i, warm, tokens=2048):
        label = f"bs{bs}-matched-" + ("warm" if warm else "formal") + f"-r{i}"
        control(label, bs)
        record("running", bs=bs, label=label)
        ref = remote + "/" + reference + f"/bs{bs}-hbm-reference-{(512 if bs == 1 else 2048)}-r0/reference.json"
        before = counters()
        args = [
            "python",
            remote + "/client_timed_matched_hbm.py",
            "--port",
            "8966",
            "--local-bs",
            str(bs),
            "--input",
            "/previous/mxfp4-offload/input",
            "--output-root",
            remote + "/" + case,
            "--run",
            label,
            "--reference",
            ref,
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
        if warm:
            args += ["--warmup"]
        with (report / f"{label}-client.log").open("w") as f:
            p = run("100", args, stdout=f, stderr=subprocess.STDOUT, timeout=2400)
        after = counters()
        q = run("100", ["cat", remote + "/" + case + "/" + label + "/summary.json"], capture_output=True, text=True)
        assert q.returncode == 0, (label, p.returncode, "missing summary")
        s = json.loads(q.stdout)
        assert s["correctness_passed"] and s["hbm_reference_prefix_tokens"] == tokens, (label, s)
        assert warm or s["formal_timing_passed"], s.get("timing_failure")
        if bs > 1:
            for node, r in [("100", remote), ("112", "/experiment")]:
                run(node, ["python", r + "/audit_prefix_layout.py", r + "/" + case, label, str(bs)], check=True)
        drafted = total(after, "spec_decode_num_draft_tokens_total") - total(
            before, "spec_decode_num_draft_tokens_total"
        )
        accepted = total(after, "spec_decode_num_accepted_tokens_total") - total(
            before, "spec_decode_num_accepted_tokens_total"
        )
        drafts = total(after, "spec_decode_num_drafts_total") - total(before, "spec_decode_num_drafts_total")
        item = {
            "bs": bs,
            "label": label,
            "warmup": warm,
            "summary": s,
            "global_mtp_acceptance": accepted / drafted if drafted else 0,
            "mean_acceptance_length": 1 + accepted / drafts if drafts else 1,
            "spec_counters_before": before,
            "spec_counters_after": after,
        }
        results.append(item)
        record("round_finished", bs=bs, label=label)
        return item

    try:
        record("starting")
        f = (report / "matched-hot-coord.log").open("w")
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
        control("matched-hot-startup", 1)
        for node, r in [("100", remote), ("112", "/experiment")]:
            run(node, ["python", r + "/prepare_matched_hot_sweep.py", node], check=True)
        for node, r in [("100", remote), ("112", "/experiment")]:
            f = (report / f"matched-hot-supervisor-{node}.log").open("w")
            args = (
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
            p = subprocess.Popen(args, stdout=f, stderr=subprocess.STDOUT)
            children.append((p, f))
        record("loading")
        deadline = time.monotonic() + 1800
        while True:
            assert all((p.poll() is None for p, f in children)), "supervisor exited"
            for node, r in [("100", remote), ("112", "/experiment")]:
                code = (
                    "from pathlib import Path;p=Path("
                    + repr(r + "/" + case + "/service.log")
                    + (
                        ");s=p.read_text() if p.exists() else '';"
                        "assert 'EngineCore failed to start' not in s and 'WorkerProc hit an exception' "
                        "not in s"
                    )
                )
                q = run(node, ["python", "-c", code], capture_output=True, text=True)
                assert q.returncode == 0, (node, "worker startup failure")
            try:
                with urllib.request.urlopen("http://192.168.0.100:8966/health", timeout=2) as response:
                    assert response.status == 200
                break
            except OSError:
                assert time.monotonic() < deadline, "startup timeout"
                time.sleep(5)
        measure(1, 0, True, 512)
        for bs in [16, 24, 32]:
            for i in range(5):
                measure(bs, i, True)
            measured = []
            stable = False
            for i in range(1, 7):
                measured.append(measure(bs, i, False))
                if len(measured) >= 3:
                    recent = measured[-3:]
                    tpots = [x["summary"]["client"]["mean_tpot_ms"] for x in recent]
                    acceptance = [x["global_mtp_acceptance"] for x in recent]
                    stable = max(tpots) / min(tpots) <= 1.05 and max(acceptance) - min(acceptance) <= 0.02
                    if stable:
                        break
            stages.append(
                {
                    "bs": bs,
                    "stable": stable,
                    "formal_attempts": len(measured),
                    "selected_rounds": [x["label"] for x in measured[-3:]] if stable else [],
                    "median_tpot_ms": statistics.median(x["summary"]["client"]["mean_tpot_ms"] for x in measured[-3:])
                    if stable
                    else None,
                    "median_global_tps": statistics.median(x["summary"]["client"]["global_tps"] for x in measured[-3:])
                    if stable
                    else None,
                }
            )
            record("stage_finished", bs=bs)
        record("passed" if all(x["stable"] for x in stages) else "completed_with_variability")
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
