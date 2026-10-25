import json
import subprocess
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
assert not (out / "server.pid").exists()
script = out / "launch.sh"
s = script.read_text()
s = s.replace(
    "export HCCL_IF_IP=",
    "export HCCL_NPU_SOCKET_PORT_RANGE=auto\nexport VLLM_PORT=56710 VLLM_DP_MASTER_PORT=56810\nexport HCCL_IF_IP=",
)
script.write_text(s)
with (out / "service.log").open("w") as log:
    p = subprocess.Popen(["bash", str(script)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (out / "server.pid").write_text(str(p.pid))
    (out / "supervisor-state.json").write_text(
        json.dumps({"phase": "running", "pid": p.pid, "started": time.time()}) + "\n"
    )
    code = p.wait()
    (out / "supervisor-state.json").write_text(
        json.dumps({"phase": "exited", "pid": p.pid, "returncode": code, "finished": time.time()}) + "\n"
    )
