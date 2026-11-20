import glob
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

r = Path(sys.argv[1])
case = sys.argv[2] if len(sys.argv) > 2 else "urma"
h = Path("/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117")
raw = subprocess.check_output(["npu-smi", "info"], text=True)
u = re.findall(r"\|\s*NA\s*\|\s*(\d+)\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", raw)
assert len(u) == 8 and all(int(x[0]) == 0 and int(x[2]) - int(x[1]) >= 16384 for x in u), (
    "NPU not idle or HBM insufficient"
)
(r / "prelaunch-npu.txt").write_text(raw)

paths = glob.glob("/dev/davinci[0-7]")
assert len(paths) == 8, paths


def owners():
    p = subprocess.run(["fuser", *paths], capture_output=True, text=True, timeout=5)
    if p.returncode not in (0, 1):
        raise RuntimeError("fuser failed")
    return {int(x) for x in p.stdout.split() if x.isdigit()}


baseline = owners()
stop = threading.Event()
ready = threading.Event()


def monitor():
    while not stop.is_set():
        try:
            pids = owners()
            own = {
                int(x)
                for x in subprocess.check_output(
                    ["docker", "top", "kvio-test", "-eo", "pid"], text=True, timeout=5
                ).split()
                if x.isdigit()
            }
            other = sorted(pids - own - baseline)
            row = {"time": time.time(), "busy": bool(other), "external_device_owner_pids": other, "method": "device-fd"}
        except Exception as e:
            row = {"time": time.time(), "busy": False, "monitor_error": type(e).__name__, "method": "device-fd"}
        p = r / "resident-activity.tmp"
        p.write_text(json.dumps(row))
        p.replace(r / "resident-activity.json")
        with (r / "resident-samples.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        ready.set()
        stop.wait(1)


thread = threading.Thread(target=monitor, daemon=True)
thread.start()
exporter = None
job = None
try:
    assert ready.wait(5) and not json.loads((r / "resident-activity.json").read_text())["busy"], (
        "foreign NPU process active"
    )
    if case == "urma":
        exporter = subprocess.Popen(
            [str(h / "host_server"), "udmac0d1e2", "192.168.0.214", "29992", str(r / "endpoint.yaml"), str(8 << 30)],
            stdout=(r / "exporter.log").open("w"),
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        (r / "exporter.pid").write_text(str(exporter.pid))
        for _ in range(100):
            if exporter.poll() is not None:
                raise RuntimeError((r / "exporter.log").read_text())
            if "READY " in (r / "exporter.log").read_text():
                break
            time.sleep(0.2)
        else:
            raise TimeoutError("exporter not ready")
        print("node03 exporter ready", exporter.pid, flush=True)
    job = subprocess.Popen(["docker", "exec", "kvio-test", "python", str(r / "supervise.py"), case])
    print(case + " exec exit", job.wait(), flush=True)
finally:
    stop.set()
    thread.join(timeout=10)
    if exporter is not None and exporter.poll() is None:
        p = r / case / "guard-result.json"
        success = p.exists() and json.loads(p.read_text()).get("reason") == "client exited 0"
        if job is None or success:
            exporter.terminate()
            exporter.wait(timeout=5)
