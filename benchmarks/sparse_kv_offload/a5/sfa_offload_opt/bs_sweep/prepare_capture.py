"""Prepare a fresh TP8 capture from the existing, validated capture scripts."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--host-ip", default="192.168.0.112")
    options = parser.parse_args()
    source = Path(__file__).resolve().parents[2] / "capture"
    options.root.mkdir(parents=True, exist_ok=False)
    for file in source.rglob("*"):
        if not file.is_file() or "__pycache__" in file.parts:
            continue
        text = file.read_text().replace("/workspace/mxfp4-offload", str(options.root))
        text = text.replace("/workspace/baseline-mxfp4/model", options.model)
        text = text.replace("192.168.0.112", options.host_ip)
        relative = file.relative_to(source)
        if relative.name == "launch-capture.sh":
            relative = Path("launch.sh")
            text = text.replace(
                "set -euo pipefail",
                "set -eo pipefail\nsource /usr/local/Ascend/ascend-toolkit/set_env.sh\nsource /previous/runtime-env.sh",
            )
        dest = options.root / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
    print(options.root)


if __name__ == "__main__":
    main()
