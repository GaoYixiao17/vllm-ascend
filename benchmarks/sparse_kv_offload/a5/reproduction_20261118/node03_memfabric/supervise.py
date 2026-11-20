import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

R = Path(
    "/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node03-ubc-node05-mf-20261118-003138/node03-retry2"
)
case = sys.argv[1]
out = R / case
assert case in ("hbm", "memfabric", "urma")


def resident_connection():
    p = R / "resident-activity.json"
    if not p.exists():
        return True
    try:
        row = json.loads(p.read_text())
        return row["busy"] or time.time() - row["time"] > 6
    except (OSError, ValueError):
        return True


assert not resident_connection(), "Resident service has an active connection"
service = subprocess.Popen(
    ["bash", str(out / "launch.sh")],
    stdout=(out / "service.log").open("w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
(out / "service.pid").write_text(str(service.pid))
client = subprocess.Popen(
    ["python", str(R / "client.py"), case, "1"],
    stdout=(out / "client.log").open("w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
(out / "client.pid").write_text(str(client.pid))
reason = ""
started = time.time()
try:
    while True:
        if resident_connection():
            reason = "resident service connection detected"
            break
        if service.poll() is not None:
            reason = "service exited " + str(service.returncode)
            break
        if client.poll() is not None:
            reason = "client exited " + str(client.returncode)
            break
        if time.time() - started > 2400:
            reason = "test timeout"
            break
        (out / "guard.json").write_text(
            json.dumps(
                {
                    "time": time.time(),
                    "service_pid": service.pid,
                    "client_pid": client.pid,
                    "resident_connection": False,
                }
            )
        )
        time.sleep(0.25)
finally:
    for p in (client, service):
        if p.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGTERM)
    for p in (client, service):
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            p.wait(timeout=10)
    (out / "guard-result.json").write_text(
        json.dumps(
            {"time": time.time(), "reason": reason, "service_exit": service.poll(), "client_exit": client.poll()},
            indent=2,
        )
    )
    print(reason, flush=True)
