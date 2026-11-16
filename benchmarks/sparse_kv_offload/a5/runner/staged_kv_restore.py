# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""External acceptance only: restore real KV into newly allocated request blocks."""

import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
import time

from benchmark_paths import INPUT as ROOT
from benchmark_paths import RUN as LOG_ROOT
from benchmark_paths import SNAPSHOT

TARGETS = {
    "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector",
    "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager",
    "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker",
    "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler",
    "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_worker",
}


def patch(module):
    if module.__name__.endswith(".sparse_kv_offload_manager"):
        cls = module.SparseKVOffloadManager
        original = cls.__init__

        def initialize(self, *args, **kwargs):
            import torch
            from vllm.distributed import get_dp_group

            group = get_dp_group()
            # Align model loading without discarding its reusable file pages.
            torch.distributed.barrier(group=group.cpu_group)
            import fcntl

            # TP1: no cross-DP collective occurs inside the original constructor.
            with (LOG_ROOT / "host_pool_init.lock").open("a") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                started = time.monotonic()
                result = original(self, *args, **kwargs)
                print(
                    f"DSA_HOST_POOL_SERIAL_INIT dp={group.rank_in_group} seconds={time.monotonic() - started:.3f}",
                    flush=True,
                )
                return result

        cls.__init__ = initialize
        return
    if module.__name__.endswith(".scheduler"):
        cls = module.SFAPDRD2HScheduler
        original = cls.get_num_new_matched_tokens
        tokens = json.loads((ROOT / "tokenize.json").read_text())["tokens"]

        def match(self, request, num_computed_tokens):
            params = request.kv_transfer_params or {}
            if params.get("do_remote_prefill"):
                assert request.prompt_token_ids == tokens, "Snapshot prompt token mismatch"
                assert params.get("metaserver") is None, "Staged decode must not contact Prefill"
                assert num_computed_tokens == 0, "Only cold restore is supported"
            return original(self, request, num_computed_tokens)

        cls.get_num_new_matched_tokens = match
        return
    if module.__name__.endswith(".kvio_pd_worker"):
        # kvio backend: snapshot bytes go through native URMA PUT into the remote
        # Host DRAM pool; local CPU pools are metadata-only and must not be written.
        import torch

        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_worker import (
            get_external_request_id,
        )

        cls = module.KVIOPDConsumerWorker
        register = cls.register_kv_caches
        start = cls.start_load_kv

        def record_kvio(self, event, **fields):
            fields.update(
                event=event,
                time=time.time(),
                pid=os.getpid(),
                dp=self.vllm_config.parallel_config.data_parallel_rank,
            )
            with (LOG_ROOT / f"restore.pid{os.getpid()}.jsonl").open("a") as stream:
                stream.write(json.dumps(fields) + "\n")

        def wrapped_register_kvio(self, kv_caches):
            register(self, kv_caches)
            summary = json.loads((ROOT / "capture_summary.json").read_text())
            assert summary["status"] == "captured_rank_consistency_passed"
            manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
            assert manifest["tp_rank"] == 0
            by_name = {layer["layer"]: layer for layer in manifest["layers"]}
            names = list(self.offload_manager.offload_layer_names)
            assert all(name in by_name for name in names), [n for n in names if n not in by_name]
            ordered = dict(manifest, layers=[by_name[name] for name in names])
            (
                LOG_ROOT / f"snapshot-layers-kvio-dp{self.vllm_config.parallel_config.data_parallel_rank}.json"
            ).write_text(
                json.dumps(
                    {"model": self.vllm_config.model_config.model, "layers": names, "source_snapshot": str(SNAPSHOT)},
                    indent=2,
                )
            )
            self._kvio_staged_payload = []
            self._kvio_staged_manifest = ordered
            for layer in ordered["layers"]:
                p = SNAPSHOT / layer["file"]
                assert hashlib.sha256(p.read_bytes()).hexdigest() == layer["file_sha256"]
                payload = torch.load(p, map_location="cpu", weights_only=True, mmap=True)
                assert set(payload) == set(layer["components"])
                self._kvio_staged_payload.append(payload)
            components = {
                (module._layer_number(layer["layer"]), key)
                for layer, payload in zip(ordered["layers"], self._kvio_staged_payload)
                for key, source in payload.items()
                if source.numel()
            }
            assert components == self._components.keys(), "Snapshot components differ from registered caches"
            self._kvio_ready = set()
            self._kvio_restored = set()
            record_kvio(self, "kvio_snapshot_loaded", layers=len(ordered["layers"]))

        def wrapped_start_kvio(self, metadata):
            start(self, metadata)
            storage = getattr(self.offload_manager, "native_storage", None)
            if storage is None:
                raise RuntimeError("kvio snapshot restore requires native_storage (transfer_backend=kvio)")
            for req in metadata.requests:
                if req.req_id in self._kvio_restored:
                    continue
                began = time.monotonic()
                assert req.num_tokens == self._kvio_staged_manifest["prompt_tokens"]
                main_ids = torch.tensor(req.main_block_ids, dtype=torch.int64)
                external = get_external_request_id(req.req_id)
                # Keep allocation ownership until both remote KV and device caches
                # are complete; cancellation must not recycle a destination block.
                with self._lock:
                    state = self._requests[external]
                    restored = set()
                    for layer, payload in zip(self._kvio_staged_manifest["layers"], self._kvio_staged_payload):
                        layer_id = module._layer_number(layer["layer"])
                        storage.upload_snapshot(
                            layer["layer"], payload["k"], payload.get("v"), block_ids=main_ids[: payload["k"].shape[0]]
                        )
                        restored.update(
                            (layer_id, key) for key in ("k", "v") if key in payload and payload[key].numel()
                        )
                        for key in ("indexer", "scale"):
                            source = payload.get(key)
                            if source is None or not source.numel():
                                continue
                            component = self._components[layer_id, key]
                            target = component.tensor
                            info = layer["components"][key]
                            assert target.dtype == source.dtype and target.shape[1:] == source.shape[1:]
                            assert component.block_size == info["external_block_size"]
                            assert target.shape[0] // self.kv_cache_config.num_blocks == info["scale"]
                            # byte_blocks already folds kernel rows into scheduler
                            # blocks, including packed indexer and scale layouts.
                            blocks = source.view(torch.uint8).reshape(-1, component.byte_blocks.shape[1])
                            count = (req.num_tokens + component.block_size - 1) // component.block_size
                            assert blocks.shape[0] == count
                            indices = torch.tensor(
                                req.indexer_block_ids[:count], dtype=torch.int64, device=target.device
                            )
                            component.byte_blocks.index_copy_(0, indices, blocks.to(target.device))
                            restored.add((layer_id, key))
                    torch.npu.synchronize()
                    state.complete.update(restored)
                    self._kvio_ready.add(req.req_id)
                    self._kvio_restored.add(req.req_id)
                record_kvio(self, "kvio_request_restored", request_id=req.req_id, seconds=time.monotonic() - began)

        def finished_kvio(self, finished_req_ids=None):
            # Keep the restore-ready batch barrier: mirror memfabric semantics so the
            # downstream runner control flow (bs barrier, DP sync) stays unchanged.
            ready = self._kvio_ready
            if ready:
                control = json.loads((LOG_ROOT / "control.json").read_text())
                batch = LOG_ROOT / "restore-ready" / str((LOG_ROOT / "control.json").stat().st_mtime_ns)
                batch.mkdir(parents=True, exist_ok=True)
                if len(ready) >= control["bs"]:
                    (batch / f"dp{self.vllm_config.parallel_config.data_parallel_rank}.ready").touch()
                if all(
                    (batch / f"dp{rank}.ready").is_file()
                    for rank in range(self.vllm_config.parallel_config.data_parallel_size)
                ):
                    self._kvio_ready = set()
                else:
                    ready = set()
            if finished_req_ids:
                self._kvio_restored.difference_update(finished_req_ids)
            return set(), ready if not finished_req_ids else (ready - set(finished_req_ids))

        cls.register_kv_caches = wrapped_register_kvio
        cls.start_load_kv = wrapped_start_kvio
        cls.get_finished = finished_kvio
        return

    import torch
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import infer_sfa_component_group_ids

    cls = module.SFAPDRD2HConsumerWorker
    register = cls.register_kv_caches
    start = cls.start_load_kv

    def record(self, event, **fields):
        fields.update(
            event=event,
            time=time.time(),
            pid=os.getpid(),
            dp=self.vllm_config.parallel_config.data_parallel_rank,
            allocated_bytes=torch.npu.memory_allocated(),
            reserved_bytes=torch.npu.memory_reserved(),
        )
        with (LOG_ROOT / f"restore.pid{os.getpid()}.jsonl").open("a") as stream:
            stream.write(json.dumps(fields) + "\n")

    def wrapped_register(self, kv_caches):
        register(self, kv_caches)
        assert self.tp_size == 1
        from vllm.distributed import get_dp_group

        if self.vllm_config.parallel_config.data_parallel_size > 1:
            torch.distributed.barrier(group=get_dp_group().cpu_group)
        summary = json.loads((ROOT / "capture_summary.json").read_text())
        assert summary["status"] == "captured_rank_consistency_passed"
        folder = SNAPSHOT
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["tp_rank"] == 0
        by_name = {layer["layer"]: layer for layer in manifest["layers"]}
        assert all(name in by_name for name in self._main_names), self._main_names
        manifest = dict(manifest, layers=[by_name[name] for name in self._main_names])
        (LOG_ROOT / f"snapshot-layers-dp{self.vllm_config.parallel_config.data_parallel_rank}.json").write_text(
            json.dumps(
                {
                    "model": self.vllm_config.model_config.model,
                    "layers": self._main_names,
                    "source_snapshot": str(folder),
                },
                indent=2,
            )
        )
        self._staged_payload = []
        self._staged_manifest = manifest
        for layer in manifest["layers"]:
            path = folder / layer["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == layer["file_sha256"]
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            assert set(payload) == set(layer["components"])
            if self._cpu_pools[len(self._staged_payload)][0].dtype == torch.int8 and payload["k"].dtype != torch.int8:
                nope = payload["k"]
                rope = payload["v"]
                quant, scales = __import__("torch_npu").npu_dynamic_block_quant(
                    nope.npu().reshape(-1, 1, 512), dst_type=torch.int8, row_block_size=1, col_block_size=128
                )
                packed = torch.cat(
                    (
                        quant.cpu().reshape(*nope.shape),
                        rope.contiguous().view(torch.int8),
                        scales.float().cpu().reshape(*nope.shape[:-1], 4).contiguous().view(torch.int8),
                    ),
                    dim=-1,
                )
                payload["k"] = packed
                del payload["v"]
                del layer["components"]["v"]
                layer["components"]["k"]["shape"] = list(packed.shape)
                layer["components"]["k"]["dtype"] = "torch.int8"
            self._staged_payload.append(payload)
        self._staged_ready = set()
        self._staged_restored = set()
        record(self, "snapshot_loaded", layers=len(manifest["layers"]))

    def wrapped_start(self, metadata):
        start(self, metadata)
        groups = infer_sfa_component_group_ids(self.kv_cache_config)
        nblocks = self.kv_cache_config.num_blocks
        for req in metadata.requests:
            if req.req_id in self._staged_restored:
                continue
            started = time.monotonic()
            for i, layer in enumerate(self._staged_manifest["layers"]):
                targets = {
                    "k": self._cpu_pools[i][0],
                    "v": self._cpu_pools[i][1],
                    "indexer": self._indexer_tensors[i],
                    "scale": self._indexer_scale_tensors[i],
                }
                for key, source in self._staged_payload[i].items():
                    target = targets[key]
                    assert target is not None and target.dtype == source.dtype
                    group = groups[0 if key in ("k", "v") else 1]
                    ids = req.main_block_ids if key in ("k", "v") else req.indexer_block_ids
                    info = layer["components"][key]
                    assert (
                        self.kv_cache_config.kv_cache_groups[group].kv_cache_spec.block_size
                        == info["external_block_size"]
                    )
                    assert target.shape[0] % nblocks == 0
                    scale = target.shape[0] // nblocks
                    assert scale == info["scale"] and tuple(target.shape[1:]) == tuple(source.shape[1:])
                    count = self._staged_manifest["prompt_tokens"] // info["external_block_size"]
                    assert len(ids) >= count
                    rows = [b * scale + offset for b in ids[:count] for offset in range(scale)]
                    index = torch.tensor(rows, dtype=torch.int64, device=target.device)
                    target.view(torch.uint8).index_copy_(0, index, source.view(torch.uint8).to(target.device))
                    if not self._staged_restored:
                        actual = target.view(torch.uint8).index_select(0, index).cpu()
                        assert torch.equal(actual, source.view(torch.uint8)), (
                            layer["layer"],
                            key,
                            "restore readback mismatch",
                        )
            torch.npu.synchronize()
            self._staged_ready.add(req.req_id)
            self._staged_restored.add(req.req_id)
            record(
                self,
                "request_restored",
                request_id=req.req_id,
                seconds=time.monotonic() - started,
                readback_checked=len(self._staged_restored) == 1,
            )

    def finished(self, finished_req_ids=None):
        ready = self._staged_ready
        if ready:
            control_path = LOG_ROOT / "control.json"
            control = json.loads(control_path.read_text())
            batch = LOG_ROOT / "restore-ready" / str(control_path.stat().st_mtime_ns)
            batch.mkdir(parents=True, exist_ok=True)
            if len(ready) >= control["bs"]:
                (batch / f"dp{self.vllm_config.parallel_config.data_parallel_rank}.ready").touch()
            # Poll rather than block: workers must still accept remaining
            # restore requests before the complete global batch is released.
            if all(
                (batch / f"dp{rank}.ready").is_file()
                for rank in range(self.vllm_config.parallel_config.data_parallel_size)
            ):
                self._staged_ready = set()
            else:
                ready = set()
        if finished_req_ids:
            self._cleanup_request_state(finished_req_ids)
            self._staged_restored.difference_update(finished_req_ids)
        return set(), ready

    cls.register_kv_caches = wrapped_register
    cls.start_load_kv = wrapped_start
    cls.get_finished = finished


class Loader(importlib.abc.Loader):
    def __init__(self, base):
        self.base = base

    def create_module(self, spec):
        return self.base.create_module(spec)

    def exec_module(self, module):
        self.base.exec_module(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = Loader(spec.loader)
        return spec


def install():
    sys.meta_path.insert(0, Finder())
    for target in TARGETS:
        if target in sys.modules:
            patch(sys.modules[target])
