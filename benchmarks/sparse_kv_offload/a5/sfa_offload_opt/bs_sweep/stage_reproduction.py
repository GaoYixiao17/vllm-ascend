"""Stage fresh cases from frozen templates; never start a service or replace old runs."""

import argparse
import json
from pathlib import Path

import regex as re


def stage(bundle, node, root, run_id, report, input_dir=None, snapshot_dir=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("run-id must contain only letters, numbers, underscores or hyphens")
    prefix = f"bs_sweep_{run_id}_"
    cases = {"hbm": f"replay-hbm-{run_id}", "offload": f"replay-offload-{run_id}"}
    old_cases = {
        "replay-prefix-hbm-reference-dp16-v2-20261026": cases["hbm"],
        "replay-sfa-opt-matched-hot-dp16-20261026": cases["offload"],
    }
    parent = bundle.parent
    scripts = {p.name: p for p in (bundle / "scripts").glob("*.py")}
    for name in ["supervise.py", "stop_server.py", "start_opt_coord.py", "coord_server.py"]:
        scripts[name] = parent / name
    output = {}
    for mode, case in cases.items():
        template = bundle / "cases" / f"node{node}" / mode
        for source in sorted(template.rglob("*")):
            if source.is_file() and "__pycache__" not in source.parts:
                output[root / case / source.relative_to(template)] = source.read_text()
    for name, source in scripts.items():
        output[root / (prefix + name)] = source.read_text()
    # The tested drivers call these two preparation scripts. Cases are now
    # staged directly from frozen templates, rather than cloned from old runs.
    for mode, name in [("hbm", "prepare_prefix_hbm_reference.py"), ("offload", "prepare_matched_hot_sweep.py")]:
        output[root / (prefix + name)] = (
            "from pathlib import Path\nimport sys\n"
            "root = Path('/experiment' if sys.argv[1] == '112' else '/tmp/dp16-validation-20261025')\n"
            f"case = root / {cases[mode]!r}\n"
            "assert case.is_dir() and not (case / 'server.pid').exists()\n"
            "print(case)\n"
        )
    renames = {name: prefix + name for name in scripts}
    renames.update(
        {name: prefix + name for name in ["prepare_prefix_hbm_reference.py", "prepare_matched_hot_sweep.py"]}
    )
    staged = {}
    for dest, text in output.items():
        for old, new in old_cases.items():
            text = text.replace(old, new)
        # Unique labels also isolate coordinator ready markers between runs.
        text = text.replace("-hbm-reference-{", f"-{run_id}-hbm-reference-{{")
        text = text.replace("-matched-", f"-{run_id}-matched-")
        text = text.replace("/home/bob/sfa-offload-opt-bs-sweep-20261026", str(report))
        if dest.parent == root and dest.name.startswith(prefix):
            for old, new in renames.items():
                text = text.replace(old, new)
        if input_dir is not None:
            text = text.replace("/previous/mxfp4-offload/input", str(input_dir))
        if snapshot_dir is not None:
            for old in ["/previous/mxfp4-offload/capture/rank0", "/previous/mxfp4-offload/snapshot"]:
                text = text.replace(old, str(snapshot_dir))
        if dest.exists():
            raise FileExistsError(f"Refusing to replace {dest}; use a new run-id")
        staged[dest] = text
    for dest, text in staged.items():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text)
    result = {
        "node": node,
        "root": str(root),
        "run_id": run_id,
        "report": str(report),
        "cases": cases,
        "scripts": {name: str(root / (prefix + name)) for name in scripts},
    }
    (root / (prefix + "manifest.json")).write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node", choices=["100", "112"])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--report", type=Path, required=True, help="112 host output directory")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--snapshot-dir", type=Path)
    options = parser.parse_args()
    root = options.root or Path("/experiment" if options.node == "112" else "/tmp/dp16-validation-20261025")
    print(
        json.dumps(
            stage(
                Path(__file__).resolve().parent,
                options.node,
                root,
                options.run_id,
                options.report,
                options.input_dir,
                options.snapshot_dir,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
