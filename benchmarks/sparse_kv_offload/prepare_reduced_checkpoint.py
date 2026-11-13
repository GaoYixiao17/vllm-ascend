#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Extract original leading layers into a separate ModelSlim checkpoint.

The original checkpoint is never changed. Tensor contents are copied without
conversion; draft layers are excluded and MTP is disabled in the derived config.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import save_file


def selected(name, layers):
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return match is None or int(match.group(1)) < layers


def header(path):
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        if length > 64 << 20:
            raise ValueError(f"Unexpected safetensors header size: {path}")
        return json.loads(stream.read(length))


def prepare(source, output, layers):
    source = source.resolve()
    config_path = source / "config.json"
    config = json.loads(config_path.read_text())
    original_layers = config["num_hidden_layers"]
    if not 0 < layers < original_layers:
        raise ValueError("Choose fewer layers than the original checkpoint")
    shards = sorted(source.glob("*.safetensors"))
    if not shards:
        raise ValueError("Source contains no safetensors shards")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "source": str(source),
        "source_config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "source_layers": original_layers,
        "layers": layers,
        "selected_layers": list(range(layers)),
        "draft_layers": 0,
        "tensor_conversion": False,
        "shards": [],
    }
    for key, value in list(config.items()):
        if isinstance(value, list) and len(value) == original_layers:
            config[key] = value[:layers]
    config["num_hidden_layers"] = layers
    config["num_nextn_predict_layers"] = 0
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    quant = json.loads((source / "quant_model_description.json").read_text())
    quant = {name: value for name, value in quant.items() if selected(name, layers)}
    (output / "quant_model_description.json").write_text(json.dumps(quant, indent=2) + "\n")
    # Copy only tokenizer/generation assets, never source notes or credentials.
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "chat_template.jinja",
        "tokenizer.model",
        "merges.txt",
        "vocab.json",
    ):
        if (source / name).is_file():
            shutil.copy2(source / name, output / name)
    index = {}
    total_tensor_bytes = 0
    for shard in shards:
        description = header(shard)
        names = [name for name in description if name != "__metadata__" and selected(name, layers)]
        if not names:
            continue
        temporary = output / f"part-{len(manifest['shards']) + 1:05d}.safetensors"
        with safe_open(shard, framework="pt", device="cpu") as reader:
            tensors = {name: reader.get_tensor(name) for name in names}
            save_file(tensors, str(temporary))
            del tensors
        actual = header(temporary)
        assert set(actual) - {"__metadata__"} == set(names)
        for name in names:
            assert actual[name]["dtype"] == description[name]["dtype"]
            assert actual[name]["shape"] == description[name]["shape"]
            a, b = description[name]["data_offsets"]
            total_tensor_bytes += b - a
        row = dict(source=shard.name, output=temporary.name, tensor_count=len(names), bytes=temporary.stat().st_size)
        manifest["shards"].append(row)
        print(json.dumps(row), flush=True)
        for name in names:
            if name in index:
                raise ValueError(f"Duplicate tensor: {name}")
            index[name] = temporary.name
    renames = {}
    count = len(manifest["shards"])
    for number, row in enumerate(manifest["shards"], 1):
        final = f"quant_model_weights-{number:05d}-of-{count:05d}.safetensors"
        renames[row["output"]] = final
        (output / row["output"]).rename(output / final)
        row["output"] = final
    (output / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": total_tensor_bytes},
                "weight_map": {name: renames[part] for name, part in index.items()},
            },
            indent=2,
        )
        + "\n"
    )
    present = sorted({int(m.group(1)) for name in index if (m := re.search(r"model\.layers\.(\d+)\.", name))})
    if present != list(range(layers)):
        raise ValueError(f"Incomplete layer coverage: {present}")
    manifest.update(
        status="complete",
        tensor_count=len(index),
        tensor_bytes=total_tensor_bytes,
        file_bytes=sum(row["bytes"] for row in manifest["shards"]),
    )
    (output / "derivation.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "shards"}), flush=True)


def add_draft(source, base, output):
    """Reuse an extracted base and copy the actual source MTP layer, without conversion."""
    source, base = source.resolve(), base.resolve()
    provenance = json.loads((base / "derivation.json").read_text())
    source_config = json.loads((source / "config.json").read_text())
    if provenance["source_config_sha256"] != hashlib.sha256((source / "config.json").read_bytes()).hexdigest():
        raise ValueError("Base and draft must come from the same source checkpoint")
    if provenance["status"] != "complete" or provenance["draft_layers"]:
        raise ValueError("A complete extracted base without draft layers is required")
    if source_config.get("num_nextn_predict_layers") != 1:
        raise ValueError("This extraction supports exactly one real MTP layer")
    original, target = source_config["num_hidden_layers"], provenance["layers"]
    prefix = f"model.layers.{original}."
    target_prefix = f"model.layers.{target}."
    output.mkdir(parents=True, exist_ok=False)
    for path in base.iterdir():
        if path.suffix == ".safetensors":
            os.link(path, output / path.name)
        elif path.name in (
            "config.json",
            "quant_model_description.json",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "chat_template.jinja",
            "special_tokens_map.json",
            "tokenizer.model",
            "vocab.json",
            "merges.txt",
        ):
            shutil.copy2(path, output / path.name)
    tensors = {}
    for shard in sorted(source.glob("*.safetensors")):
        names = [name for name in header(shard) if name.startswith(prefix)]
        if not names:
            continue
        with safe_open(shard, framework="pt", device="cpu") as reader:
            for name in names:
                mapped = target_prefix + name[len(prefix) :]
                if mapped in tensors:
                    raise ValueError(f"Duplicate draft tensor: {mapped}")
                tensors[mapped] = reader.get_tensor(name)
        print(json.dumps(dict(event="draft_source", shard=shard.name, tensors=len(names))), flush=True)
    if not tensors:
        raise ValueError("Source contains no actual draft weights")
    name = "quant_model_weights-mtp.safetensors"
    save_file(tensors, str(output / name))
    config = json.loads((output / "config.json").read_text())
    config["num_nextn_predict_layers"] = 1
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    description = json.loads((output / "quant_model_description.json").read_text())
    original_description = json.loads((source / "quant_model_description.json").read_text())
    description.update(
        {
            target_prefix + key[len(prefix) :]: value
            for key, value in original_description.items()
            if key.startswith(prefix)
        }
    )
    (output / "quant_model_description.json").write_text(json.dumps(description, indent=2) + "\n")
    index = json.loads((output / "model.safetensors.index.json").read_text())
    index["weight_map"].update({key: name for key in tensors})
    index["metadata"]["total_size"] += sum(value.numel() * value.element_size() for value in tensors.values())
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    provenance.update(
        base=str(base),
        draft_layers=1,
        draft_source_layer=original,
        draft_target_layer=target,
        draft_tensors=len(tensors),
        draft_file_bytes=(output / name).stat().st_size,
        status="complete_mtp",
        tensor_conversion=False,
    )
    (output / "derivation.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                status="complete_mtp",
                source_layer=original,
                target_layer=target,
                draft_tensors=len(tensors),
                draft_bytes=(output / name).stat().st_size,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layers", type=int, default=10)
    parser.add_argument("--base", type=Path, help="Add the real draft layer to this previously extracted base")
    args = parser.parse_args()
    if args.base:
        add_draft(args.source, args.base, args.output)
    else:
        prepare(args.source, args.output, args.layers)
