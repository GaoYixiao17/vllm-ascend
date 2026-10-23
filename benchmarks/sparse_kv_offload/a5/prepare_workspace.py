# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Install the experiment sources at the paths used by reproduction.md."""

import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("/workspace"))
    parser.add_argument("--host-ip", default="192.168.0.112")
    parser.add_argument("--overwrite", action="store_true")
    options = parser.parse_args()
    source = Path(__file__).resolve().parent
    workspace = options.workspace.resolve()
    runner_target = workspace / "lookup-maintain-a5/runner"
    if runner_target.exists() and not options.overwrite:
        parser.error(f"{runner_target} exists; use --overwrite only after preserving local edits")
    shutil.copytree(
        source / "runner", runner_target, dirs_exist_ok=options.overwrite, ignore=shutil.ignore_patterns("__pycache__")
    )
    offload = workspace / "mxfp4-offload"
    offload.mkdir(parents=True, exist_ok=True)
    for path in (source / "build").glob("*"):
        if path.is_file() and path.name != "build-memfabric-extensions.sh":
            shutil.copy2(path, offload / path.name)
    for path in (source / "capture").glob("*"):
        target = offload / path.name
        if path.is_dir():
            shutil.copytree(path, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(path, target)
    validation = workspace / "pd-validation"
    validation.mkdir(exist_ok=True)
    shutil.copy2(source / "build/build-memfabric-extensions.sh", validation / "build-extensions.sh")
    env_dir = workspace / "pd-inference"
    env_dir.mkdir(exist_ok=True)
    env = (source / "runtime-env.sh").read_text().replace("192.168.0.112", options.host_ip)
    (env_dir / "runtime-env.sh").write_text(env)
    capture = offload / "launch-capture.sh"
    capture.write_text(capture.read_text().replace("192.168.0.112", options.host_ip))
    tools = workspace / "reproduction-tools"
    tools.mkdir(exist_ok=True)
    shutil.copy2(source / "verify_runs.py", tools / "verify_runs.py")
    print(f"Sources prepared at {workspace}; model, KV, binding, OPP and MemFabric still required")


if __name__ == "__main__":
    main()
