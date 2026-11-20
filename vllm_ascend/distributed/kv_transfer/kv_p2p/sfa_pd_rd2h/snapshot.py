# SPDX-License-Identifier: Apache-2.0
"""Restore trusted, local Prefill snapshots into scheduler-owned KV blocks."""

import hashlib
import json
import os
from contextlib import nullcontext
from pathlib import Path

import torch

from .protocol import SfaPDConsumerReqMeta, infer_sfa_component_group_ids


class SfaSnapshotRestore:
    def __init__(self, root, model, manager, kv_config, caches, indexer_by_layer):
        self.root = Path(root)
        self.model = model
        self.manager = manager
        self.num_blocks = kv_config.num_blocks
        self.main_group, self.indexer_group = infer_sfa_component_group_ids(kv_config)
        self.block_sizes = [group.kv_cache_spec.block_size for group in kv_config.kv_cache_groups]
        self._verified_files = {}
        self.targets = {}
        for layer_id, name in enumerate(manager.offload_layer_names):
            components = {"k": manager.k_caches_cpu[layer_id]}
            value = manager.v_caches_cpu[layer_id]
            if value.numel():
                components["v"] = value
            indexer_name = indexer_by_layer.get(name)
            if indexer_name is not None:
                indexer = caches[indexer_name]
                indexer = indexer if isinstance(indexer, (tuple, list)) else (indexer,)
                components.update(zip(("indexer", "scale"), indexer, strict=False))
            self.targets[name] = components

    def restore(self, request: SfaPDConsumerReqMeta):
        digest = request.snapshot_digest
        if digest is None or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("SFA snapshot restore requires a prompt SHA256")
        directory = self.root / digest
        if not (directory / "complete").is_file():
            raise ValueError(f"No validated SFA snapshot for prompt {digest}")

        snapshot = directory / "rank0"
        manifest = json.loads((snapshot / "manifest.json").read_text())
        if (
            manifest["prompt_sha256"] != digest
            or manifest["prompt_tokens"] != request.prompt_tokens
            or manifest["model"] != self.model
        ):
            raise ValueError("SFA snapshot does not match the prompt or model")

        entries = {entry["layer"]: entry for entry in manifest["layers"]}
        if entries.keys() != self.targets.keys() or len(entries) != len(manifest["layers"]):
            raise ValueError("SFA snapshot layers do not match the Decode cache layout")

        blocks = {}
        for group, ids in (
            (self.main_group, request.main_block_ids),
            (self.indexer_group, request.indexer_block_ids),
        ):
            count, remainder = divmod(request.prompt_tokens, self.block_sizes[group])
            selected = ids[:count]
            if (
                remainder
                or count <= 0
                or len(selected) != count
                or len(set(selected)) != count
                or min(selected) <= 0
                or max(selected) >= self.num_blocks
                or (group in blocks and selected != blocks[group])
            ):
                raise ValueError("Invalid SFA snapshot destination block IDs")
            blocks[group] = selected

        storage = getattr(self.manager, "urma_storage", None)
        shared = storage is not None and getattr(storage, "shared_layout", None) is not None
        if shared and not request.snapshot_share_main:
            raise ValueError("The shared UBC layout requires a verified common-prefix snapshot")
        context = storage.shared_snapshot(digest, request.prompt_tokens) if shared else nullcontext(True)
        with context as write_main:
            for layer_id, (name, targets) in enumerate(self.targets.items()):
                entry = entries[name]
                filename = entry["file"]
                if Path(filename).name != filename:
                    raise ValueError("Invalid SFA snapshot layer filename")
                path = snapshot / filename
                with path.open("rb") as stream:
                    stat = os.fstat(stream.fileno())
                    identity = (stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_size, entry["file_sha256"])
                    if self._verified_files.get(path) != identity:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["file_sha256"]:
                            raise ValueError(f"SFA snapshot file checksum does not match: {name}")
                        self._verified_files[path] = identity
                source = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
                if source.keys() != targets.keys() or entry["components"].keys() != targets.keys():
                    raise ValueError(f"SFA snapshot components do not match: {name}")
                for key, target in targets.items():
                    main = key in ("k", "v")
                    if main and target.device.type == "meta" and not write_main:
                        continue
                    group = self.main_group if main else self.indexer_group
                    self._restore_component(
                        layer_id, key, target, source[key], entry["components"][key], group, blocks[group]
                    )
            torch.npu.current_stream().synchronize()

    def _restore_component(self, layer_id, key, target, source, info, group, block_ids):
        scale, extra = divmod(target.shape[0], self.num_blocks)
        if (
            extra
            or scale <= 0
            or info["scale"] != scale
            or info["external_block_size"] != self.block_sizes[group]
            or target.dtype != source.dtype
            or source.shape != (len(block_ids) * scale, *target.shape[1:])
            or not source.is_contiguous()
        ):
            raise ValueError(f"Invalid SFA snapshot component layout: layer {layer_id}, component {key}")
        if target.device.type == "meta":
            self.manager.urma_storage.put_snapshot_blocks(layer_id, int(key == "v"), block_ids, source)
        else:
            rows = torch.tensor(block_ids, dtype=torch.int64).unsqueeze(1) * scale + torch.arange(scale)
            target.view(torch.uint8).index_copy_(
                0,
                rows.flatten().to(device=target.device),
                source.view(torch.uint8).to(device=target.device),
            )
