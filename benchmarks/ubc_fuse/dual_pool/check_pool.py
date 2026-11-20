# SPDX-License-Identifier: Apache-2.0
"""On each GLM C8 exporter, hash the immutable packed K pages after Decode."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--pid", type=int, required=True)
parser.add_argument("--endpoint", type=Path, required=True)
parser.add_argument("--ready", type=Path, required=True)
parser.add_argument("--manifest", type=Path, required=True)
args = parser.parse_args()
proc = Path("/proc") / str(args.pid)
if str(args.endpoint.resolve()).encode() not in (proc / "cmdline").read_bytes().split(b"\0"):
    parser.error("Endpoint path must belong to this exporter process")
endpoint = args.endpoint.read_bytes()
if not args.ready.name.endswith("-" + hashlib.sha256(endpoint).hexdigest()[:16] + ".ready"):
    parser.error("Ready record belongs to a different exporter")
(seg,) = yaml.safe_load(endpoint)["peers"][0]["jetties"][0]["segs"]
record = json.loads(args.ready.read_text())
layout = record["layout"]
manifest = json.loads(args.manifest.read_text())
if (
    seg["remote_size"] != 4000000000
    or layout["arena_bytes"] != 3827513344
    or layout["pages"] != 577
    or layout["digest"] != manifest["prompt_sha256"]
    or layout["tokens"] != manifest["prompt_tokens"]
    or layout["model"] != manifest["model"]
):
    parser.error("Unexpected exporter, arena or snapshot geometry")
layers = {entry["layer"]: entry for entry in manifest["layers"]}
if len(layers) != 79 or set(layers) != set(layout["layers"]) or len(layout["planes"]) != 2 * len(layers):
    parser.error("Expected 79 packed C8 KV layers")
with (proc / "mem").open("rb", buffering=0) as stream:
    for layer, (offset, width) in zip(layout["layers"], layout["planes"][:79], strict=True):
        size = layout["tokens"] * width
        start = offset + 128 * width
        if width != 656 or start < 0 or start + size > seg["remote_size"]:
            raise ValueError(f"Invalid packed KV plane for {layer}")
        stream.seek(int(seg["remote_addr"]) + start)
        digest = hashlib.sha256()
        while size:
            data = stream.read(min(size, 1 << 20))
            if not data:
                raise EOFError(layer)
            size -= len(data)
            digest.update(data)
        if digest.hexdigest() != layers[layer]["components"]["k"]["sha256"]:
            raise ValueError(f"Prefix mismatch in {layer}")
print(json.dumps(dict(owner_rank=record["owner_rank"], layers_verified=len(layers), arena_bytes=layout["arena_bytes"])))
