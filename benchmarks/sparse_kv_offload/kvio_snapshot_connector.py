# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Offline snapshot fixture for KVIO mock acceptance; no online P/D transport."""

import json
import sys

import regex as re
import staged_kv_restore
import torch
from benchmark_paths import RUN
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole, SupportsHMA

from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler import SFAPDRD2HScheduler
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    get_sparse_kv_offload_manager,
)


def layer_index(name: str) -> int:
    match = re.search(r"layers\.(\d+)", name)
    if match is None:
        raise ValueError(f"Snapshot cache has no transformer layer index: {name}")
    return int(match.group(1))


class KVIOMockSnapshotWorker:
    """Restore existing snapshot blocks without importing a MemFabric worker."""

    def __init__(self, vllm_config, kv_cache_config):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.tp_size = vllm_config.parallel_config.tensor_parallel_size
        if self.tp_size != 1:
            raise ValueError("The KVIO mock snapshot fixture requires TP1")
        self._cpu_blocks_by_req = {}

    def register_kv_caches(self, kv_caches):
        self.offload_manager = get_sparse_kv_offload_manager()
        if self.offload_manager.kvio_backend is None:
            raise RuntimeError("KVIO mock caches must be registered before the snapshot connector")
        self._main_names = list(self.offload_manager.offload_layer_names)
        self._cpu_pools = list(zip(self.offload_manager.k_caches_cpu, self.offload_manager.v_caches_cpu))
        indexers = {layer_index(name): caches for name, caches in kv_caches.items() if "indexer" in name.lower()}
        self._indexer_tensors = []
        self._indexer_scale_tensors = []
        rows = []
        config = get_ascend_config()
        assert config.enable_sparse_li_c8 and config.enable_sparse_sfa_c8
        for name in self._main_names:
            caches = indexers.get(layer_index(name))
            if caches is None:
                self._indexer_tensors.append(None)
                self._indexer_scale_tensors.append(None)
                continue
            caches = caches if isinstance(caches, (tuple, list)) else (caches,)
            indexer = caches[0]
            scale = caches[1] if len(caches) > 1 else None
            self._indexer_tensors.append(indexer)
            self._indexer_scale_tensors.append(scale)
            enabled = config.is_sparse_li_c8_layer(name)
            expected = (
                ("torch.int8", "torch.float8_e4m3fn") if enabled else ("torch.bfloat16",)
            )
            assert str(indexer.dtype) in expected, (str(indexer.dtype), expected)
            assert not enabled or scale is not None
            rows.append({"layer": name, "c8": enabled, "dtype": str(indexer.dtype), "shape": list(indexer.shape)})
        rank = self.vllm_config.parallel_config.data_parallel_rank
        (RUN / f"runtime-c8-dp{rank}.json").write_text(
            json.dumps(
                {"enable_sparse_li_c8": True, "enable_sparse_sfa_c8": True, "dp_rank": rank, "indexer_layers": rows},
                indent=2,
            )
        )

    def start_load_kv(self, metadata):
        for request in metadata.requests:
            self._cpu_blocks_by_req[request.req_id] = len(request.main_block_ids)

    def restore_remote_snapshot(self, request):
        backend = self.offload_manager.kvio_backend
        for layer, payload in zip(self._staged_manifest["layers"], self._staged_payload):
            info = layer["components"]["k"]
            count = self._staged_manifest["prompt_tokens"] // info["external_block_size"]
            scale = info["scale"]
            rows = torch.tensor(
                [block * scale + offset for block in request.main_block_ids[:count] for offset in range(scale)],
                dtype=torch.int64,
            )
            backend.upload_snapshot(layer["layer"], payload["k"], payload.get("v"), block_ids=rows)
            if not self._staged_restored:
                for source, destination in zip((payload["k"], payload.get("v")), backend.remote_caches(layer["layer"])):
                    if source is not None:
                        if destination.dtype == torch.float8_e4m3fn:
                            # NPU index_select has no fp8 kernel; compare raw bytes.
                            restored = destination.view(torch.int8).index_select(0, rows.to(destination.device)).cpu()
                            source = source.view(torch.int8)
                        else:
                            restored = destination.index_select(0, rows.to(destination.device)).cpu()
                        assert torch.equal(restored, source), (layer["layer"], "KVIO remote readback mismatch")
        self.write_audit()

    def _cleanup_request_state(self, request_ids: set[str]) -> None:
        for request_id in request_ids:
            self._cpu_blocks_by_req.pop(request_id, None)

    def write_audit(self) -> None:
        backend = self.offload_manager.kvio_backend
        backend.check_step()
        rank = self.vllm_config.parallel_config.data_parallel_rank
        (RUN / f"kvio-mock-dp{rank}.json").write_text(
            json.dumps(
                {
                    "mock": True,
                    "online_pd": False,
                    "memfabric_modules": sorted(
                        name
                        for name in sys.modules
                        if name == "memfabric_hybrid" or name.startswith("memfabric_hybrid.")
                    ),
                    "remote_pool_bytes": backend.remote_pool_bytes,
                    "stats": dict(backend.stats),
                    "counter_sources": {
                        "gather_calls": "device",
                        "get_descriptors": "device",
                        "mock_writeback_planes": "host_tail_commit_audit",
                        "mock_writeback_bytes": "host_tail_commit_audit",
                    },
                },
                indent=2,
            )
        )


staged_kv_restore.patch_worker(KVIOMockSnapshotWorker)


class KVIOMockSnapshotConnector(KVConnectorBase_V1, SupportsHMA):
    """Use normal SFA allocation metadata with a local snapshot data source."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        init_ascend_config(vllm_config)
        config = get_ascend_config().sparse_kv_offload_config
        if (
            not vllm_config.kv_transfer_config.is_kv_consumer
            or config.transfer_backend != "kvio"
            or not config.kvio_mock
        ):
            raise ValueError("This offline fixture requires a KVIO mock consumer")
        self.worker = None
        self.scheduler = None
        if role == KVConnectorRole.SCHEDULER:
            self.scheduler = SFAPDRD2HScheduler(vllm_config, True, kv_cache_config)
        else:
            self.worker = KVIOMockSnapshotWorker(vllm_config, kv_cache_config)

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        return self.scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        return self.scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output):
        return self.scheduler.build_connector_meta(scheduler_output)

    def request_finished(self, request, block_ids):
        return self.scheduler.request_finished(request, block_ids)

    def request_finished_all_groups(self, request, block_ids):
        return self.scheduler.request_finished_all_groups(request, block_ids)

    def register_kv_caches(self, kv_caches):
        self.worker.register_kv_caches(kv_caches)

    def start_load_kv(self, forward_context, **kwargs):
        self.worker.start_load_kv(self._get_connector_metadata())

    def get_finished(self, finished_req_ids):
        result = self.worker.get_finished(finished_req_ids)
        if finished_req_ids:
            self.worker.write_audit()
        return result

    def get_block_ids_with_load_errors(self):
        return set()

    def get_num_cpu_blocks(self, req_ids):
        return {request_id: self.worker._cpu_blocks_by_req.get(request_id, 0) for request_id in req_ids}

    def wait_for_layer_load(self, layer_name):
        return

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        return

    def wait_for_save(self):
        return

    def shutdown(self):
        if self.scheduler is not None:
            self.scheduler.shutdown()
        if self.worker is not None:
            self.worker.write_audit()

    def close(self):
        self.shutdown()
