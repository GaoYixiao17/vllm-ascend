import json
import shlex
import subprocess
from pathlib import Path

root = Path("/home/bob/dp16-validation-20261025")
remote = "/tmp/dp16-validation-20261025"
case = "replay-sfa-opt-nosplit-dp16-20261025"
label = "bs12-sfa-opt-full-profile-r0"
stage = remote + "/" + case
prefix = ["ssh", "bob@192.168.0.100", "docker", "exec", "va-pr24-validation-20261024"]
control = {"label": label, "bs": 12, "profile": True, "profile_ranks": [0, 8]}
code = (
    "from pathlib import Path; p=Path('/tmp/dp16-validation-20261025/coord/control.json');p.write_text("
    + repr(json.dumps(control))
    + ")"
)
subprocess.run(prefix + ["python", "-c", shlex.quote(code)], check=True)
with (root / (case + "-profile-client.log")).open("w") as f:
    p = subprocess.run(
        prefix
        + [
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
        stdout=f,
        stderr=subprocess.STDOUT,
        timeout=1200,
    )
with (root / (case + "-profile-validation.log")).open("w") as f:
    subprocess.run(
        prefix
        + [
            "python",
            remote + "/replay_check.py",
            stage + "/" + label,
            "12",
            stage + "/validation-profile.json",
            remote + "/replay-hbm/validation-r0.json",
        ],
        stdout=f,
        stderr=subprocess.STDOUT,
        check=True,
    )
print("PROFILE_REQUESTS_PASS client_rc", p.returncode)
