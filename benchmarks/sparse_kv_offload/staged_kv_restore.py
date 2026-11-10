# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""External acceptance only: restore real KV into newly allocated request blocks."""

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
    "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager",
    "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker",
    "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler",
}


def runner_device(_self=None):
    """Return the NPU device for this consumer worker."""
    import torch

    return torch.device(f"npu:{torch.npu.current_device()}")


_DTYPE_MAP = {
    "torch.float32": "float32",
    "torch.float16": "float16",
    "torch.bfloat16": "bfloat16",
    "torch.int8": "int8",
    "torch.uint8": "uint8",
    "torch.float8_e4m3fn": "float8_e4m3fn",
    "torch.float8_e5m2": "float8_e5m2",
}


def _parse_dtype(name: str):
    """Safely resolve a dtype string from manifest without eval()."""
    import torch

    short = _DTYPE_MAP.get(name, name.replace("torch.", ""))
    return getattr(torch, short)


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
    import torch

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
        assert manifest.get("storage_backend") == "kvio_ub", "manifest must use kvio_ub storage_backend"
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

        from vllm_ascend.distributed.kv_transfer.utils.kvio_transfer_engine import (
            KVIO_INDEXER_LAYER_OFFSET,
            KVIOTransferEngine,
        )

        # aiv_init is a process-wide singleton: a second engine would skip
        # registration and its MRs would never reach the runtime. One engine
        # covers main K/V and the indexer; the runtime's single remote stride is
        # the largest layer block.
        self._staged_indexer_layer_offset = manifest.get("indexer_layer_offset", KVIO_INDEXER_LAYER_OFFSET)
        self._staged_manifest = manifest
        self._staged_engine = KVIOTransferEngine(
            kvio_model_id=self.vllm_config.parallel_config.data_parallel_rank
        )
        self._staged_engine.import_block_slots(manifest["slot_map"])
        self._staged_main_buffers = []      # per-layer (k_buf, v_buf) on NPU
        self._staged_indexer_layers = {}    # layer_idx -> (indexer_tensor, scale_tensor)
        for i, layer in enumerate(manifest["layers"]):
            layer_idx = int(layer["layer"].split(".layers.")[1].split(".")[0])
            comp = layer["components"]
            # Allocate NPU receive buffers matching the source block count.
            k_info = comp["k"]
            k_count = len(layer["block_ids"])
            k_scale = k_info["scale"]
            # Shape: (count * scale, *per_block_shape) — same layout as index_select produced
            k_shape = list(k_info["shape"])
            k_shape[0] = k_count * k_scale
            k_buf = torch.empty(k_shape, dtype=_parse_dtype(k_info["dtype"]), device=runner_device(self))
            v_buf = None
            planes = (k_buf,)
            if "v" in comp:
                v_info = comp["v"]
                v_shape = list(v_info["shape"])
                v_shape[0] = k_count * v_info["scale"]
                v_buf = torch.empty(v_shape, dtype=_parse_dtype(v_info["dtype"]), device=runner_device(self))
                planes = (k_buf, v_buf)
            block_size = k_info["external_block_size"]
            self._staged_engine.register_get_cache(
                layer_id=layer_idx, block_size=block_size, cache_planes=planes
            )
            self._staged_main_buffers.append((k_buf, v_buf))

            if "indexer" in comp and "indexer_block_ids" in layer:
                idx_tensor = self._indexer_tensors[i]
                scale_tensor = self._indexer_scale_tensors[i]
                idx_planes = (idx_tensor, scale_tensor) if scale_tensor is not None else (idx_tensor,)
                idx_block_size = comp["indexer"]["external_block_size"]
                self._staged_engine.register_get_cache(
                    layer_id=layer_idx + self._staged_indexer_layer_offset,
                    block_size=idx_block_size,
                    cache_planes=idx_planes,
                )
                self._staged_indexer_layers[layer_idx] = (idx_tensor, scale_tensor, len(layer["indexer_block_ids"]))

        self._staged_engine.finalize_registration()

        self._staged_ready = set()
        self._staged_restored = set()
        record(self, "snapshot_loaded", layers=len(manifest["layers"]))

    def wrapped_start(self, metadata):
        start(self, metadata)
        for req in metadata.requests:
            if req.req_id in self._staged_restored:
                continue
            started = time.monotonic()
            for i, layer in enumerate(self._staged_manifest["layers"]):
                layer_idx = int(layer["layer"].split(".layers.")[1].split(".")[0])
                main_ids = layer["block_ids"]
                count = len(main_ids)

                # GET main K/V blocks from remote into NPU buffers, then copy to CPU pool.
                storage_ids = torch.tensor(main_ids, dtype=torch.int64, device=runner_device(self))
                dest_ids = torch.arange(count, dtype=torch.int64, device=runner_device(self))
                self._staged_engine.get_blocks(
                    layer_id=layer_idx, storage_ids=storage_ids, destination_block_ids=dest_ids
                )
                torch.npu.synchronize()

                k_buf, v_buf = self._staged_main_buffers[i]
                k_cpu = self._cpu_pools[i][0]
                v_cpu = self._cpu_pools[i][1]
                k_info = layer["components"]["k"]
                k_scale = k_info["scale"]
                rows = [b * k_scale + off for b in req.main_block_ids[:count] for off in range(k_scale)]
                index = torch.tensor(rows, dtype=torch.int64, device=k_cpu.device)
                k_cpu.index_copy_(0, index, k_buf[: len(rows)].cpu())
                if v_buf is not None and v_cpu is not None:
                    v_info = layer["components"]["v"]
                    v_scale = v_info["scale"]
                    v_rows = [b * v_scale + off for b in req.main_block_ids[:count] for off in range(v_scale)]
                    v_index = torch.tensor(v_rows, dtype=torch.int64, device=v_cpu.device)
                    v_cpu.index_copy_(0, v_index, v_buf[: len(v_rows)].cpu())

                # GET indexer blocks directly into HBM indexer tensor.
                if layer_idx in self._staged_indexer_layers:
                    idx_tensor, scale_tensor, idx_count = self._staged_indexer_layers[layer_idx]
                    idx_ids = layer.get("indexer_block_ids", [])
                    if idx_ids:
                        idx_storage = torch.tensor(idx_ids, dtype=torch.int64, device=idx_tensor.device)
                        idx_dest = torch.arange(len(idx_ids), dtype=torch.int64, device=idx_tensor.device)
                        self._staged_engine.get_blocks(
                            layer_id=layer_idx + self._staged_indexer_layer_offset,
                            storage_ids=idx_storage,
                            destination_block_ids=idx_dest,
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
