# mypy: ignore-errors
# SPDX-License-Identifier: Apache-2.0
"""PD-disaggregated SFA Remote D2H KV-transfer connector.

This connector is dedicated to decode offload. MemFabric pulls Prefill KV into
Decode's CPU pinned offload pool. KVIO mock sends live Prefill bytes into
Decode's remote mock segment. Both paths place indexer KV in HBM and use
:class:`SparseKVOffloadManager` for sparse resident-cache loads.
"""

from typing import TYPE_CHECKING, Any

import regex as re
import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler import (
    SFAPDRD2HProducerScheduler,
    SFAPDRD2HScheduler,
)

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.request import Request

_LAYER_IDX_RE = re.compile(r"layers\.(\d+)")


class SfaRemoteD2HConnector(KVConnectorBase_V1, SupportsHMA):
    """Decode-offload Remote D2H connector branching on role and KV role.

    * SCHEDULER + producer : P-side layerwise transfer metadata.
    * SCHEDULER + consumer : D-side vLLM block-id / advertisement tracking.
    * WORKER + producer    : MemFabric READ_READY or synchronous KVIO sends.
    * WORKER + consumer    : Selected backend's main/indexer registration and
      completion handling.
    """

    supports_layerwise_buffer_reuse = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig | None = None,
    ):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        assert vllm_config.kv_transfer_config is not None
        self.kv_role = vllm_config.kv_transfer_config.kv_role
        self.is_producer = vllm_config.kv_transfer_config.is_kv_producer
        self.is_consumer = vllm_config.kv_transfer_config.is_kv_consumer
        self.requires_full_blocks_on_update_after_alloc = role == KVConnectorRole.SCHEDULER and self.is_producer
        # SFA path is layer-wise on both sides.
        self.use_layerwise = vllm_config.kv_transfer_config.kv_connector_extra_config.get("use_layerwise", True)
        self.engine_id = vllm_config.kv_transfer_config.engine_id
        # Decode offload is asymmetric: P exposes regular paged KV while D owns
        # the SparseKVOffloadManager CPU pool.
        from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config

        # AscendConfig may not be initialized yet at connector construction
        # time; init_ascend_config is idempotent (no-op if already done).
        init_ascend_config(vllm_config)
        offload_config = get_ascend_config().sparse_kv_offload_config
        decode_offload_enabled = offload_config.enabled
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        backend = extra.get("transfer_backend", "memfabric")
        self.transfer_backend = backend
        if backend not in ("memfabric", "kvio"):
            raise ValueError(f"Unsupported SFA P/D transfer backend: {backend!r}")
        if self.is_consumer and getattr(offload_config, "transfer_backend", "memfabric") != backend:
            raise ValueError("SFA consumer connector and sparse KV transfer backends must match")
        if backend == "kvio":
            self._validate_kvio_config(vllm_config, offload_config)
        if self.is_producer:
            assert not decode_offload_enabled, (
                "SfaRemoteD2HConnector producer (P) must run with sparse_kv_offload_config.enabled=false."
            )
        if self.is_consumer:
            assert decode_offload_enabled, (
                "SfaRemoteD2HConnector consumer (D) must run with sparse_kv_offload_config.enabled=true."
            )

        if role == KVConnectorRole.SCHEDULER:
            # Producer scheduler prepares P-side metadata; consumer scheduler
            # allocates and advertises D-side CPU blocks.
            if self.is_producer:
                self.connector_scheduler = SFAPDRD2HProducerScheduler(
                    vllm_config,
                    kv_cache_config,
                    str(self.engine_id),
                )
            else:
                self.connector_scheduler = SFAPDRD2HScheduler(
                    vllm_config,
                    self.use_layerwise,
                    kv_cache_config,
                )
            self.connector_worker = None
        else:
            self.connector_scheduler = None
            # Load only the selected worker: KVIO must not initialize or import
            # the MemFabric data plane, including in scheduler processes.
            if backend == "kvio":
                from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_worker import (
                    KVIOPDConsumerWorker,
                    KVIOPDProducerWorker,
                )

                producer_class = KVIOPDProducerWorker
                consumer_class = KVIOPDConsumerWorker
            else:
                from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker import (
                    SFAPDRD2HConsumerWorker,
                    SFAPDRD2HProducerWorker,
                )

                producer_class = SFAPDRD2HProducerWorker
                consumer_class = SFAPDRD2HConsumerWorker
            if self.is_producer:
                self.connector_worker = producer_class(vllm_config, kv_cache_config, str(self.engine_id))
            else:
                self.connector_worker = consumer_class(
                    vllm_config,
                    self.use_layerwise,
                    kv_cache_config,
                )

    def _validate_kvio_config(self, vllm_config: VllmConfig, offload_config: Any) -> None:
        if self.is_producer == self.is_consumer:
            raise ValueError("KVIO online P/D requires a dedicated producer or consumer role")
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        if extra.get("kvio_mock") is not True:
            raise ValueError("KVIO online P/D currently requires kvio_mock=true in connector extra config")
        parallel = vllm_config.parallel_config
        dimensions = (
            "pipeline_parallel_size",
            "prefill_context_parallel_size",
            "decode_context_parallel_size",
        )
        if any(getattr(parallel, dimension, 1) != 1 for dimension in dimensions):
            raise ValueError("KVIO online P/D requires PP=PCP=DCP=1")
        tp_size = getattr(parallel, "tensor_parallel_size", 1)
        if tp_size not in (1, 2):
            raise ValueError("KVIO online P/D supports only symmetric TP1 or TP2")
        if tp_size == 2:
            if not vllm_config.model_config.enforce_eager:
                raise ValueError("KVIO online P/D TP2 currently requires enforce_eager=true")
            if getattr(vllm_config, "speculative_config", None) is not None:
                raise ValueError("KVIO online P/D TP2 currently requires MTP disabled")
            if any(
                getattr(offload_config, name, False)
                for name in ("prefetch_indexshare_kv", "enable_prefetch_with_hidden_states")
            ):
                raise ValueError("KVIO online P/D TP2 currently requires prefetch disabled")
        if not self.use_layerwise:
            raise ValueError("KVIO online P/D requires use_layerwise=true")
        if self.is_producer and not vllm_config.model_config.enforce_eager:
            raise ValueError("KVIO online P/D producer currently requires enforce_eager=true")
        scheduler = getattr(vllm_config, "scheduler_config", None)
        if getattr(scheduler, "async_scheduling", False):
            raise ValueError("KVIO online P/D currently requires async_scheduling=false")
        if self.is_consumer and (offload_config.transfer_backend != "kvio" or not offload_config.kvio_mock):
            raise ValueError("KVIO consumer connector and sparse KV backend must both select KVIO mock")

    # ------------------------------------------------------------------
    # Scheduler side
    # ------------------------------------------------------------------
    def get_num_new_matched_tokens(self, request: "Request", num_computed_tokens: int) -> tuple[int, bool]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ):
        assert self.connector_scheduler is not None
        return self.connector_scheduler.update_state_after_alloc(request, blocks, num_external_tokens)

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> KVConnectorMetadata:
        assert self.connector_scheduler is not None
        if self.is_producer and hasattr(scheduler_output, "has_sync_kv_loads"):
            # Producer start_load_kv prepares per-step layer dispatch state and
            # TP-specific destination ports. Layer-wise sends during forward
            # require this setup before forward, even though P loads no KV.
            scheduler_output.has_sync_kv_loads = True
        return self.connector_scheduler.build_connector_meta(scheduler_output)

    def request_finished(self, request: "Request", block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished(request, block_ids)

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        assert self.connector_scheduler is not None
        return self.connector_scheduler.request_finished_all_groups(request, block_ids)

    # ------------------------------------------------------------------
    # Worker side
    # ------------------------------------------------------------------
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        assert self.connector_worker is not None
        self.connector_worker.register_kv_caches(kv_caches)

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        assert self.connector_worker is not None
        if self.is_consumer or getattr(self, "transfer_backend", "memfabric") == "kvio":
            return self.connector_worker.get_finished(finished_req_ids)
        return self.connector_worker.get_finished()

    def get_block_ids_with_load_errors(self) -> set[int]:
        assert self.connector_worker is not None
        return self.connector_worker.get_block_ids_with_load_errors()

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        assert self.connector_worker is not None
        self.connector_worker.start_load_kv(self._get_connector_metadata())

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Per-layer gate called before each layer's attention computation.

        D-side: no-op (SFA loads through ``SparseKVOffloadManager`` directly).
        P-side: before this layer writes HBM, wait for D to finish every pending
        read from the physical main/indexer storage slots touched by this layer.

        The per-layer send-done events are cleared when a READ_READY_BATCH is
        sent and set again by the pipelined MembPull send thread when READ_DONE
        arrives. Events are initially set, so the first occupant does not block.
        """
        if not self.is_producer:
            return
        match = _LAYER_IDX_RE.search(layer_name)
        if match is None:
            return
        layer_idx = int(match.group(1))
        self.wait_for_layer_send(layer_idx)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs,
    ) -> None:
        assert self.connector_worker is not None
        # SFA attention calls this every forward, including profiling / graph
        # capture where no per-step connector metadata is bound. Nothing to save
        # then; skip rather than trip _get_connector_metadata's assert.
        if not self.has_connector_metadata():
            return
        self.connector_worker.save_kv_layer(layer_name, kv_layer, attn_metadata, self._get_connector_metadata())

    def on_kv_cache_written(self, layer_name: str = "") -> None:
        # Producer-only early dispatch of the PD pull notification at scatter
        # time. Consumer pulls through SparseKVOffloadManager; skip there.
        if not self.is_producer or self.connector_worker is None:
            return
        if not self.has_connector_metadata():
            return
        hook = getattr(self.connector_worker, "on_kv_cache_written", None)
        if callable(hook):
            hook(layer_name, self._get_connector_metadata())

    def wait_for_save(self):
        # Decode KV writes are synchronized by SparseKVOffloadManager. P-side
        # completion is tracked by READ_DONE/storage_send_done_events.
        if self.is_consumer and self.connector_worker is not None:
            self.connector_worker.wait_for_save()

    # Phase 3: real per-req CPU-block count for the solution-1 threshold.
    def get_num_cpu_blocks(self, req_ids: list[str]) -> dict[str, int] | None:
        if self.connector_worker is None:
            return None
        return self.connector_worker.get_num_cpu_blocks(req_ids)

    def shutdown(self) -> None:
        for component in (self.connector_worker, self.connector_scheduler):
            shutdown = getattr(component, "shutdown", None)
            if callable(shutdown):
                shutdown()

    def close(self) -> None:
        self.shutdown()

    # P-side buffer-reuse gate: block until D has read a layer's source KV buffer,
    # so the buffer may be reused by a later layer.
    def wait_for_layer_send(self, layer_idx: int) -> None:
        worker = self.connector_worker
        if worker is None or not hasattr(worker, "wait_for_layer_send"):
            return
        worker.wait_for_layer_send(layer_idx)

    def wait_for_layer_reuse(self, layer_idx: int) -> None:
        worker = self.connector_worker
        if worker is not None:
            worker.wait_for_layer_reuse(layer_idx)
