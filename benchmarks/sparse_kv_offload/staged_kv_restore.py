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

TARGETS = frozenset(
    {
        "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler",
    }
)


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
    patch_worker(module.SFAPDRD2HConsumerWorker)


def patch_worker(cls):
    """Share snapshot validation with the benchmark-only KVIO connector."""
    import torch

    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import infer_sfa_component_group_ids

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
                    # FP8 has no CPU index_copy kernel; copy the raw bytes via int8 views.
                    if target.dtype == torch.float8_e4m3fn:
                        target.view(torch.int8).index_copy_(
                            0, index, source.to(target.device).view(torch.int8)
                        )
                    else:
                        target.index_copy_(0, index, source.to(target.device))
                    if not self._staged_restored:
                        if target.dtype == torch.float8_e4m3fn:
                            # NPU index_select has no fp8 kernel; read back raw bytes.
                            actual = target.view(torch.int8).index_select(0, index).cpu()
                            expected = source.view(torch.int8)
                        else:
                            actual = target.index_select(0, index).cpu()
                            expected = source
                        assert torch.equal(actual, expected), (layer["layer"], key, "restore readback mismatch")
            restore_remote = getattr(self, "restore_remote_snapshot", None)
            if restore_remote is not None:
                restore_remote(req)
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
    def __init__(self, base, patch_module):
        self.base = base
        self.patch_module = patch_module

    def create_module(self, spec):
        return self.base.create_module(spec)

    def exec_module(self, module):
        self.base.exec_module(module)
        self.patch_module(module)


class Finder(importlib.abc.MetaPathFinder):
    def __init__(self, targets, patch_module):
        self.targets = frozenset(targets)
        self.patch_module = patch_module

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in self.targets:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = Loader(spec.loader, self.patch_module)
        return spec


def install(*, targets=TARGETS, patch_module=None):
    """Install an isolated benchmark hook without changing module globals."""
    patch_module = patch if patch_module is None else patch_module
    finder = Finder(targets, patch_module)
    sys.meta_path.insert(0, finder)
    for target in finder.targets:
        if target in sys.modules:
            patch_module(sys.modules[target])
