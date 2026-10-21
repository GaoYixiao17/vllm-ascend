# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""DSA Lookup state, IndexShare plans and cache-consumption dependencies.

The manager owns KV storage. This backend owns lookup metadata and pool-row
assignment, and receives cache references explicitly without a manager dependency.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.utils import extract_layer_index
from vllm.utils.math_utils import cdiv

from vllm_ascend.utils import is_mtp_layer

DSA_INDEX_TILE_SIZE = 16 * 1024
DSA_FUSED_INDEX_CAPACITY = 128 * 1024
DSA_RESIDENT_SLOTS = 8192
DSA_TOPK = 2048
DSA_FREE_HEAD_SEGMENT_STRIDE = 16
DSA_METADATA_ONLY_MODE = 3
DSA_COMPACT_PLAN_CONTROL_OFFSET = DSA_TOPK + 32
DSA_LOOKUP_NORMAL = 0
DSA_LOOKUP_PREDICT = 1
DSA_LOOKUP_RECONCILE = 2


def _npu_index_capacity(max_model_len: int, lookup_backend: str = "turbo_lookup") -> int:
    """Round the forward index to the 16K tile consumed by DSA Lookup."""
    if lookup_backend == "fused_lookup_update":
        return DSA_FUSED_INDEX_CAPACITY
    return cdiv(max_model_len, DSA_INDEX_TILE_SIZE) * DSA_INDEX_TILE_SIZE


class DsaAttentionInputs(NamedTuple):
    seq_len_thresholds: torch.Tensor
    current_req_ids: torch.Tensor
    stable_prefix_lens: torch.Tensor
    full_kv_block_table: torch.Tensor
    full_kv_actual_seq: torch.Tensor
    full_q_actual_seq: torch.Tensor


def _npu_cache_geometry(
    vllm_config: VllmConfig, block_size: int, lookup_backend: str = "turbo_lookup"
) -> tuple[int, int, int]:
    speculative = vllm_config.speculative_config
    width = 1 if speculative is None else speculative.num_speculative_tokens + 1
    if lookup_backend == "fused_lookup_update":
        # The 10K kernel shares one 2K free list across all queries of a
        # request. Its two alternating tail blocks surround a fallback block.
        slots = DSA_RESIDENT_SLOTS + DSA_TOPK
        tail_base = (cdiv(DSA_RESIDENT_SLOTS, block_size) + cdiv(DSA_TOPK, block_size)) * block_size
        return width, slots, tail_base + 3 * block_size
    slots = DSA_RESIDENT_SLOTS + width * DSA_TOPK
    # Current speculative KV is not admitted to the persistent token index.
    # Reserve one tail slot per query and one independent sink per padding row.
    stride = cdiv(slots + 2 * width, block_size) * block_size
    return width, slots, stride


def _npu_layer_groups(layer_names: list[str], model_config) -> dict[str, tuple[str, ...]]:
    config = model_config.hf_text_config
    frequency = getattr(config, "index_topk_freq", 1)
    offset = getattr(config, "index_skip_topk_offset", 2)
    pattern = getattr(config, "index_topk_pattern", None)
    groups: list[list[str]] = []
    for name in sorted(layer_names, key=lambda name: (is_mtp_layer(config, name), extract_layer_index(name))):
        layer = extract_layer_index(name)
        draft = is_mtp_layer(config, name)
        shared = max(layer - offset + 1, 0) % frequency != 0
        if pattern is not None:
            shared = layer < len(pattern) and pattern[layer] == "S"
        if draft or not shared or not groups:
            groups.append([])
        groups[-1].append(name)
    return {name: tuple(group) for group in groups for name in group}


@dataclass
class DsaLookupState:
    index: torch.Tensor
    reverse: torch.Tensor
    free_slots: torch.Tensor
    free_head: torch.Tensor
    maintain_done: object | None = None
    payload_ready: object | None = None
    maintain_done_captured: bool = False
    payload_ready_captured: bool = False
    maintain_done_capture_generation: object | None = None
    payload_ready_capture_generation: object | None = None


@dataclass
class DsaPlan:
    topk: torch.Tensor
    membership: torch.Tensor
    block_table: torch.Tensor
    block_status: torch.Tensor
    current_slots: torch.Tensor
    pools: torch.Tensor
    modes: torch.Tensor | None
    resident_slots: torch.Tensor | None
    state: DsaLookupState
    group: tuple[str, ...]
    next_layer: int = 0
    maintain_done: object | None = None
    resident_layout: tuple[torch.Tensor | None, torch.Tensor, torch.Tensor] | None = None
    common_inputs: DsaAttentionInputs | None = None
    query_count: torch.Tensor | None = None
    control_offset: int = 16384
    leader_membership: torch.Tensor | None = None


class DsaPlanBackend:
    """Own persistent lookup state for one sparse offload manager."""

    def __init__(
        self,
        *,
        model_config,
        lookup_backend: str,
        block_size: int,
        geometry: tuple[int, int, int],
        pool_capacity: int,
        max_num_topk_rows: int,
        layer_names: list[str],
        topk_buffers_k: list[torch.Tensor],
        topk_buffers_v: list[torch.Tensor],
        tp_rank: int,
        async_maintain: bool,
        device: torch.device,
    ) -> None:
        self.model_config = model_config
        self.lookup_backend = lookup_backend
        self.block_size = block_size
        self.npu_width, self.npu_slot_count, self.npu_cache_stride = geometry
        self.npu_pool_capacity = pool_capacity
        self.max_num_topk_rows = max_num_topk_rows
        self.offload_layer_names = layer_names
        self.topk_buffers_k = topk_buffers_k
        self.topk_buffers_v = topk_buffers_v
        self.tp_rank = tp_rank
        self.async_maintain = async_maintain
        self.npu_index_capacity = _npu_index_capacity(model_config.max_model_len, lookup_backend)
        self.npu_request_pools: dict[str, int] = {}
        self.prediction_targets: frozenset[str] = frozenset()
        self._initialize_npu_lookup_states(device)

    @staticmethod
    def validate_operators(lookup_backend: str) -> None:
        names = (
            ("dsa_lookup_update",)
            if lookup_backend == "fused_lookup_update"
            else ("dsa_lookup_prepare_plan", "dsa_maintain")
        )
        for name in (*names, "sfa_offload"):
            if not hasattr(torch.ops._C_ascend, name):
                raise RuntimeError(f"NPU sparse offload requires custom operator {name}")

    @staticmethod
    def _capture_generation():
        if not is_forward_context_available():
            return None
        context = get_forward_context()
        if not context.capturing:
            return None
        return getattr(context, "_graph_capture_finalizers", None) or context

    @staticmethod
    def _wait_for_state(state: DsaLookupState) -> None:
        generation = DsaPlanBackend._capture_generation()
        capturing = generation is not None
        for name in ("maintain_done", "payload_ready"):
            event = getattr(state, name)
            if event is not None:
                captured = getattr(state, f"{name}_captured", False)
                event_generation = getattr(state, f"{name}_capture_generation", None)
                if captured and (not capturing or event_generation is not generation):
                    # Captured events belong to one graph build. A later build
                    # may be replayed without that build ever completing.
                    pass
                elif capturing and not captured:
                    # An eager record task is outside the graph being built.
                    # Resolve it on the host instead of capturing an orphan wait.
                    event.synchronize()
                else:
                    torch_npu.npu.current_stream().wait_event(event)
                setattr(state, name, None)
                setattr(state, f"{name}_captured", False)
                setattr(state, f"{name}_capture_generation", None)

    @staticmethod
    def _set_state_event(state: DsaLookupState, name: str, event) -> None:
        setattr(state, name, event)
        generation = DsaPlanBackend._capture_generation()
        captured = generation is not None
        setattr(state, f"{name}_captured", captured)
        setattr(state, f"{name}_capture_generation", generation)

    def set_npu_payload_ready(self, plan: DsaPlan, event) -> None:
        """Publish completion of a prediction Gather to the next Lookup."""
        self._set_state_event(plan.state, "payload_ready", event)

    def _initialize_npu_lookup_states(self, device: torch.device) -> None:
        self.npu_prolog_slot_buffers: dict[int | None, torch.Tensor] = {}
        self.npu_qsfa_cache_lengths = torch.full(
            (self.max_num_topk_rows,), self.npu_cache_stride, dtype=torch.int32, device=device
        )
        self.npu_fused_block_status = torch.zeros(
            (self.max_num_topk_rows, 1, DSA_TOPK + 16), dtype=torch.int32, device=device
        )
        self.npu_maintain_stream = torch_npu.npu.Stream() if self.async_maintain else None
        self.npu_layer_groups = _npu_layer_groups(self.offload_layer_names, self.model_config)
        self.npu_states: dict[str, DsaLookupState] = {}
        self.npu_capture_needs_reset = False
        fused = self.lookup_backend == "fused_lookup_update"
        self.npu_three_state_free = fused
        if fused:
            self.npu_initial_free_slots = torch.arange(
                DSA_RESIDENT_SLOTS, self.npu_slot_count, dtype=torch.int32, device=device
            )
        else:
            # Maintain enforces independent physical half budgets. Each
            # query's two 1024-entry lists start in their corresponding half.
            half_topk = DSA_TOPK // 2
            self.npu_initial_free_slots = (
                torch.arange(self.npu_width, dtype=torch.int32, device=device)[:, None, None] * half_topk
                + torch.arange(2, dtype=torch.int32, device=device)[None, :, None] * (self.npu_slot_count // 2)
                + torch.arange(half_topk, dtype=torch.int32, device=device)[None, None, :]
                + DSA_RESIDENT_SLOTS // 2
            ).flatten()
        for group in set(self.npu_layer_groups.values()):
            reverse = torch.full((self.npu_pool_capacity, self.npu_slot_count), -1, dtype=torch.int32, device=device)
            if self.npu_three_state_free:
                reverse[:, DSA_RESIDENT_SLOTS:].fill_(-2)
            heads = torch.zeros(
                (
                    self.npu_pool_capacity,
                    DSA_FREE_HEAD_SEGMENT_STRIDE if fused else self.npu_width * 2 * DSA_FREE_HEAD_SEGMENT_STRIDE,
                ),
                dtype=torch.int32,
                device=device,
            )
            if self.npu_three_state_free:
                heads[:, 3] = self.npu_initial_free_slots.numel()
            self.npu_states[group[0]] = DsaLookupState(
                torch.full((self.npu_pool_capacity, self.npu_index_capacity), -1, dtype=torch.int32, device=device),
                reverse,
                self.npu_initial_free_slots.expand(self.npu_pool_capacity, -1).clone(),
                heads,
            )
        pages = self.npu_cache_stride // self.block_size
        table_rows = max(self.npu_pool_capacity, self.max_num_topk_rows)
        self.npu_block_table = torch.zeros((table_rows, pages), dtype=torch.int32, device=device)
        self.npu_block_table[: self.npu_pool_capacity].copy_(
            torch.arange(self.npu_pool_capacity * pages, dtype=torch.int32, device=device).view(-1, pages)
        )
        for cache in (*self.topk_buffers_k, *self.topk_buffers_v):
            if cache.shape[:2] != (self.npu_pool_capacity, self.npu_cache_stride):
                raise ValueError("NPU sparse offload cache does not match the physical pool layout")

    def _validate_npu_maintain_capability(self, device: torch.device) -> None:
        # Older kernels silently ignore mode 3. Probe once at initialization,
        # where a host synchronization is safe, rather than corrupting replay.
        index = torch.full((1, self.npu_index_capacity), -1, dtype=torch.int32, device=device)
        reverse = torch.full((1, self.npu_slot_count), -1, dtype=torch.int32, device=device)
        free = self.npu_initial_free_slots.unsqueeze(0).clone()
        heads = torch.zeros((1, self.npu_width * 2 * DSA_FREE_HEAD_SEGMENT_STRIDE), dtype=torch.int32, device=device)
        pools = torch.zeros(self.npu_width, dtype=torch.int32, device=device)
        slots = torch.full((self.npu_width, DSA_TOPK), -1, dtype=torch.int32, device=device)
        modes = torch.zeros(self.npu_width, dtype=torch.int32, device=device)
        reverse[0, 0] = 0
        slots[0, 0] = 0
        modes[0] = DSA_METADATA_ONLY_MODE
        torch.ops._C_ascend.dsa_maintain(
            index, reverse, free, heads, pools, slots, modes, self.npu_width, 0, self.npu_width - 1
        )
        if int(index[0, 0].item()) != 0:
            raise RuntimeError("NPU fused offload requires DsaMaintain metadata-only row mode 3; rebuild custom ops")

    def assign_npu_request_pools(self, request_ids: list[str]) -> list[int]:
        """Assign stable device rows outside graph replay; reset before reuse.

        Unscheduled requests may retain a row until capacity is needed. A
        resumed evicted request starts cold, using the existing Host KV pool.
        State resets join any outstanding eager Maintain before row reuse.
        """
        if len(set(request_ids)) != len(request_ids) or len(request_ids) > self.npu_pool_capacity:
            raise ValueError("NPU sparse offload requires unique request IDs within pool capacity")
        if self.npu_capture_needs_reset:
            # Capture dummy rows mutate the persistent 10K metadata without
            # going through request assignment. Clear them before the first
            # real request can reuse those pool rows.
            for state in self.npu_states.values():
                self._wait_for_state(state)
                state.index.fill_(-1)
                state.reverse.fill_(-1)
                if self.npu_three_state_free:
                    state.reverse[:, DSA_RESIDENT_SLOTS:].fill_(-2)
                state.free_slots.copy_(self.npu_initial_free_slots.expand_as(state.free_slots))
                state.free_head.zero_()
                if self.npu_three_state_free:
                    state.free_head[:, 3] = self.npu_initial_free_slots.numel()
            torch_npu.npu.current_stream().synchronize()
            self.npu_request_pools.clear()
            self.npu_capture_needs_reset = False
        required = set(request_ids)
        for request_id in request_ids:
            if request_id in self.npu_request_pools:
                continue
            used = set(self.npu_request_pools.values())
            available = next((row for row in range(self.npu_pool_capacity) if row not in used), None)
            if available is None:
                victim = next(key for key in self.npu_request_pools if key not in required)
                available = self.npu_request_pools.pop(victim)
            for state in self.npu_states.values():
                self._wait_for_state(state)
                state.index[available].fill_(-1)
                state.reverse[available].fill_(-1)
                if self.npu_three_state_free:
                    state.reverse[available, DSA_RESIDENT_SLOTS:].fill_(-2)
                state.free_slots[available].copy_(self.npu_initial_free_slots)
                state.free_head[available].zero_()
                if self.npu_three_state_free:
                    state.free_head[available, 3] = self.npu_initial_free_slots.numel()
            self.npu_request_pools[request_id] = available
        return [self.npu_request_pools[key] + 1 for key in request_ids]

    def prepare_npu_fused_plan(
        self,
        layer_name: str,
        topk_token_positions: torch.Tensor,
        cum_query_lens: torch.Tensor,
        request_ids: torch.Tensor,
        sequence_lengths: torch.Tensor,
        block_table: torch.Tensor,
    ) -> DsaPlan:
        group = self.npu_layer_groups[layer_name]
        context = get_forward_context()
        plans = getattr(context, "_npu_sparse_offload_plans", None)
        if plans is None:
            plans = {}
            context._npu_sparse_offload_plans = plans
        if layer_name != group[0]:
            plan = plans.get(group[0])
            if plan is None or plan.next_layer >= len(plan.group) or plan.group[plan.next_layer] != layer_name:
                raise RuntimeError(f"NPU IndexShare follower {layer_name} has no matching owner plan")
            if plan.topk.shape != topk_token_positions.shape:
                raise RuntimeError("NPU IndexShare query shape changed inside a group")
            return plan

        if group[0] in plans:
            raise RuntimeError("NPU IndexShare owner reentered before all followers completed")
        plan = self._build_npu_lookup_plan(
            layer_name,
            topk_token_positions,
            cum_query_lens,
            request_ids,
            sequence_lengths,
            block_table,
            DSA_LOOKUP_RECONCILE if layer_name in self.prediction_targets else DSA_LOOKUP_NORMAL,
        )
        plans[group[0]] = plan
        if self.npu_maintain_stream is not None:
            try:
                self._submit_npu_maintain(plan)
            except Exception:
                if self._capture_generation() is None:
                    self.npu_maintain_stream.synchronize()
                else:
                    self.npu_capture_needs_reset = True
                plans.pop(group[0], None)
                raise
        return plan

    def prepare_npu_prediction_plan(
        self,
        layer_name: str,
        topk_token_positions: torch.Tensor,
        cum_query_lens: torch.Tensor,
        request_ids: torch.Tensor,
        sequence_lengths: torch.Tensor,
        block_table: torch.Tensor,
    ) -> DsaPlan:
        """Reserve final slots for speculative KV without committing resident state."""
        group = self.npu_layer_groups[layer_name]
        if layer_name != group[0]:
            raise ValueError("Hidden-state prefetch must target an IndexShare leader")
        plan = self._build_npu_lookup_plan(
            layer_name,
            topk_token_positions,
            cum_query_lens,
            request_ids,
            sequence_lengths,
            block_table,
            DSA_LOOKUP_PREDICT,
        )
        return plan

    def _build_npu_lookup_plan(
        self,
        layer_name: str,
        topk_token_positions: torch.Tensor,
        cum_query_lens: torch.Tensor,
        request_ids: torch.Tensor,
        sequence_lengths: torch.Tensor,
        block_table: torch.Tensor,
        lookup_phase: int = DSA_LOOKUP_NORMAL,
    ) -> DsaPlan:
        group = self.npu_layer_groups[layer_name]
        context = get_forward_context()
        if context.capturing and not self.npu_request_pools:
            # Dummy capture rows can reserve prediction slots even when the
            # graph is later discarded. Reset them before assigning real IDs.
            self.npu_capture_needs_reset = True
        tokens, topk = topk_token_positions.shape
        if topk != DSA_TOPK or tokens > self.max_num_topk_rows:
            raise ValueError("NPU sparse offload expects bounded decode rows with TopK=2048")
        requests = cum_query_lens.numel()
        if requests <= 0 or requests > self.npu_pool_capacity:
            raise ValueError("NPU decode request count exceeds pool capacity")
        rows = requests * self.npu_width
        state = self.npu_states[group[0]]
        # Lookup consumes the free list and reverse map. A prediction publishes
        # metadata and payload on separate streams, so both must be visible
        # before another Lookup can reuse any slot.
        self._wait_for_state(state)
        result = torch.ops._C_ascend.dsa_lookup_prepare_plan(
            state.index,
            state.reverse,
            state.free_slots,
            state.free_head,
            topk_token_positions,
            request_ids,
            sequence_lengths,
            cum_query_lens,
            block_table,
            self.npu_width - 1,
            self.npu_cache_stride,
            is_mtp_layer(self.model_config.hf_text_config, layer_name),
            self.tp_rank == 0,
            True,  # One signed-slot plan shared by C8 and C16.
            lookup_phase,
        )
        resident_slots, membership, packed = result
        offset = rows * DSA_TOPK
        expanded_pools = packed[offset : offset + rows]
        offset += rows * 5
        maintain_modes = packed[offset : offset + rows]
        offset += rows
        query = packed[offset : offset + tokens * DSA_TOPK].view(tokens, DSA_TOPK)
        offset += tokens * DSA_TOPK
        current_slots = packed[offset : offset + tokens]
        offset += tokens
        thresholds = packed[offset : offset + tokens]
        offset += tokens
        pool_ids = packed[offset : offset + 2 * tokens].view(torch.int64)
        offset += 2 * tokens
        prefixes, visible, token_cumulative = packed[offset : offset + 3 * tokens].view(3, tokens).unbind(0)
        offset += 3 * tokens
        table_end = offset + tokens * block_table.shape[1]
        token_table = packed[offset:table_end].view(tokens, block_table.shape[1])
        common = DsaAttentionInputs(thresholds, pool_ids, prefixes, token_table, visible, token_cumulative)
        membership = membership.unsqueeze(1)
        block_status = self.npu_fused_block_status[:tokens]
        resident_layout = None
        if self.topk_buffers_k[0].dtype == torch.int8:
            # C8 derives slots and direct pool addressing from membership.
            resident_layout = (None, self.npu_block_table[:tokens], self.npu_qsfa_cache_lengths[:tokens])
        plan = DsaPlan(
            query,
            membership,
            self.npu_block_table,
            block_status,
            current_slots,
            expanded_pools[:rows],
            maintain_modes,
            resident_slots,
            state,
            group,
        )
        plan.control_offset = DSA_COMPACT_PLAN_CONTROL_OFFSET
        plan.resident_layout = resident_layout
        plan.common_inputs = common
        if lookup_phase == DSA_LOOKUP_RECONCILE:
            plan.leader_membership = (
                packed[cdiv(table_end, 8) * 8 :].view(torch.int16).view(tokens, 1, DSA_COMPACT_PLAN_CONTROL_OFFSET + 16)
            )
        return plan

    def _submit_npu_maintain(self, plan: DsaPlan) -> None:
        assert self.npu_maintain_stream is not None
        # The consumer only reads the immutable plan and KV payload. Maintain
        # updates metadata in parallel; a later state mutation joins its event.
        ready = torch_npu.npu.current_stream().record_event()
        with torch_npu.npu.stream(self.npu_maintain_stream):
            self.npu_maintain_stream.wait_event(ready)
            self._maintain_npu_plan(plan)
            plan.maintain_done = self.npu_maintain_stream.record_event()
        state = plan.state
        for tensor in (
            plan.pools,
            plan.modes,
            plan.resident_slots,
            state.index,
            state.reverse,
            state.free_slots,
            state.free_head,
        ):
            tensor.record_stream(self.npu_maintain_stream)

    def prepare_fused_lookup_update_plan(
        self,
        layer_name: str,
        topk: torch.Tensor,
        cumulative: torch.Tensor,
        request_ids: torch.Tensor,
        sequence_lengths: torch.Tensor,
        token_to_req: torch.Tensor,
        host_block_table: torch.Tensor,
    ) -> DsaPlan:
        """Build one 10K transaction and share its SFA route across the group."""
        group = self.npu_layer_groups[layer_name]
        context = get_forward_context()
        if context.capturing and not self.npu_request_pools:
            self.npu_capture_needs_reset = True
        plans = getattr(context, "_npu_sparse_offload_plans", None)
        if plans is None:
            plans = {}
            context._npu_sparse_offload_plans = plans
        if layer_name != group[0]:
            plan = plans.get(group[0])
            if plan is None or plan.next_layer >= len(group) or group[plan.next_layer] != layer_name:
                raise RuntimeError(f"NPU IndexShare follower {layer_name} has no matching owner plan")
            if plan.topk.shape != topk.shape:
                raise RuntimeError("NPU IndexShare query shape changed inside a group")
            return plan
        if group[0] in plans:
            raise RuntimeError("NPU IndexShare owner reentered before its followers completed")
        tokens, width = topk.shape
        requests = cumulative.numel()
        if width != DSA_TOPK or tokens < requests or tokens > self.max_num_topk_rows:
            raise ValueError("Fused lookup requires bounded [query, 2048] input")
        if requests <= 0 or requests > self.npu_pool_capacity:
            raise ValueError("Fused lookup request count exceeds pool capacity")
        state = self.npu_states[group[0]]
        if state.payload_ready is not None:
            if get_forward_context().capturing:
                # The previous eager step's record task is outside this graph.
                # A captured wait on it has no matching record task in CANN.
                state.payload_ready.synchronize()
            else:
                torch_npu.npu.current_stream().wait_event(state.payload_ready)
            state.payload_ready = None
        mapped, misses, membership, attention_topk, query_table, query_info, query_host_table, query_count = (
            torch.ops._C_ascend.dsa_lookup_update(
                state.index,
                state.reverse,
                state.free_slots,
                state.free_head,
                request_ids,
                cumulative,
                topk,
                sequence_lengths,
                token_to_req,
                host_block_table,
                self.block_size,
                int(is_mtp_layer(self.model_config.hf_text_config, layer_name)),
                self.tp_rank == 0,
            )
        )
        current_slots = query_info[2]
        row_pools = query_info[1]
        status = self.npu_fused_block_status[:tokens]
        plan = DsaPlan(
            attention_topk,
            membership,
            self.npu_block_table,
            status,
            current_slots,
            row_pools,
            None,
            None,
            state,
            group,
        )
        plan.common_inputs = DsaAttentionInputs(
            query_info[0],
            query_info[5],
            query_info[3],
            query_host_table,
            query_info[4],
            query_info[6],
        )
        plan.query_count = query_count
        if self.topk_buffers_k[0].dtype == torch.int8:
            plan.resident_layout = (mapped.unsqueeze(1), query_table, self.npu_qsfa_cache_lengths[:tokens])
        plans[group[0]] = plan
        return plan

    def prepare_npu_prolog_slot_buffer(self, common, tokens, draft_index):
        # Metadata builders run before replay: output addresses must survive
        # repeated builds, including transitions between capture batch sizes.
        if (
            not hasattr(self, "npu_prolog_slot_buffers")
            or common.token_to_req is None
            or common.req_ids_tensor is None
            or common.token_to_req.numel() == 0
            or tokens <= 0
            or tokens > self.max_num_topk_rows
        ):
            return None
        if draft_index not in self.npu_prolog_slot_buffers:
            self.npu_prolog_slot_buffers[draft_index] = torch.empty(
                self.max_num_topk_rows, dtype=torch.int64, device=self.topk_buffers_k[0].device
            )
        return (
            self.npu_prolog_slot_buffers[draft_index][:tokens],
            common.token_to_req,
            common.req_ids_tensor[: common.num_reqs],
            common.query_start_loc[1 : common.num_reqs + 1],
            self.npu_width,
            self.npu_slot_count,
            self.npu_cache_stride,
            self.npu_pool_capacity,
            self.lookup_backend == "fused_lookup_update",
            self.block_size,
        )

    def prepare_fused_positions(
        self,
        common,
        source,
        positions,
        tokens,
        draft_index,
        *,
        actual_tokens=None,
        computed_tokens=None,
        query_offsets=None,
        advance=False,
        max_position=0,
        copy_tokens=None,
    ):
        from vllm_ascend.ops.triton.sparse_offload_plan import prepare_positions_and_prolog_slots

        args = self.prepare_npu_prolog_slot_buffer(common, tokens, draft_index)
        if args is None:
            return None
        output = prepare_positions_and_prolog_slots(
            source,
            common.positions,
            positions,
            args,
            tokens if actual_tokens is None else actual_tokens,
            computed_tokens=computed_tokens,
            query_offsets=query_offsets,
            advance=advance,
            max_position=max_position,
            copy_tokens=copy_tokens,
        )
        common.offload_prolog_slot_mapping = output
        return output

    def prepare_turbo_host_slots(self, common, tokens, draft_index):
        args = self.prepare_npu_prolog_slot_buffer(common, tokens, draft_index)
        if args is None:
            return None
        pool_ids = common.offload_pool_ids_cpu
        if pool_ids is None or pool_ids.device.type != "cpu":
            raise ValueError("Turbo Host slots require CPU request pool IDs")
        output = args[0]
        rows = np.arange(tokens, dtype=np.int64)
        # Every inactive row gets the same independent sink as the device path.
        values = rows // self.npu_width * self.npu_cache_stride
        values += self.npu_slot_count + self.npu_width + rows % self.npu_width
        starts = common.query_start_loc_cpu[: common.num_reqs + 1].numpy()
        requests = np.repeat(np.arange(common.num_reqs), np.diff(starts))[:tokens]
        count = requests.size
        pools = np.zeros(common.num_reqs, dtype=np.int64)
        pools[: pool_ids.numel()] = pool_ids.numpy()
        selected = pools[requests] - 1
        local = rows[:count] - starts[requests]
        active = (selected >= 0) & (selected < self.npu_pool_capacity) & (local < self.npu_width)
        values[:count] = np.where(
            active, selected * self.npu_cache_stride + self.npu_slot_count + local, values[:count]
        )
        # Fresh pinned storage lets the allocator retain each H2D source until
        # DMA finishes, even when the next async batch is prepared immediately.
        staging = torch.empty(tokens, dtype=torch.int64, device="cpu", pin_memory=output.device.type == "npu")
        staging.copy_(torch.from_numpy(values))
        output.copy_(staging, non_blocking=True)
        return output

    def get_npu_prolog_slots(self, metadata, tokens):
        prepared = getattr(metadata, "prolog_slot_mapping", None)
        if prepared is not None and prepared.numel() == tokens:
            return prepared
        from vllm_ascend.ops.triton.sparse_offload_plan import prolog_slots

        if metadata.token_to_req is None or metadata.req_ids_tensor is None:
            raise ValueError("Offload Prolog requires request mapping")
        context = get_forward_context()
        cached = getattr(context, "_npu_prolog_slots", None)
        if cached is None:
            cached = {}
            context._npu_prolog_slots = cached
        key = (id(metadata), tokens)
        if key not in cached:
            cache = self.topk_buffers_k[0]
            slots = prolog_slots(
                metadata.token_to_req,
                metadata.req_ids_tensor,
                metadata.cum_query_lens,
                tokens,
                self.npu_width,
                self.npu_slot_count,
                cache.shape[1],
                cache.shape[0],
                positions=metadata.positions[:tokens] if self.lookup_backend == "fused_lookup_update" else None,
                fused_layout=self.lookup_backend == "fused_lookup_update",
                page_size=self.block_size,
            )
            # Retain metadata so its identity cannot be reused within this step.
            cached[key] = (metadata, slots)
        return cached[key][1]

    def finish_npu_fused_layer(self, layer_name: str, plan: DsaPlan) -> None:
        if plan.group[plan.next_layer] != layer_name:
            raise RuntimeError("NPU IndexShare layers must execute in group order")
        plan.next_layer += 1
        if plan.next_layer == len(plan.group):
            if self.lookup_backend == "fused_lookup_update":
                # The fused Lookup has already published the new index, while
                # each group layer fills its own KV payload during SFA. The
                # next Lookup must not consume that index before the last
                # layer's payload writes have completed.
                # Graph replay orders these writes and the next Lookup on its
                # captured stream. Do not export a graph event to the next
                # capture: its wait would lack a record task in that graph.
                if not get_forward_context().capturing:
                    self._set_state_event(
                        plan.state,
                        "payload_ready",
                        torch_npu.npu.current_stream().record_event(),
                    )
                del get_forward_context()._npu_sparse_offload_plans[plan.group[0]]
                return
            # Immutable payload readers do not consume Maintain's metadata.
            # Join before its next mutation, or at the graph capture boundary.
            if plan.maintain_done is not None:
                context = get_forward_context()
                finalizers = getattr(context, "_graph_capture_finalizers", None)
                if context.capturing and finalizers is not None:
                    self._set_state_event(plan.state, "maintain_done", plan.maintain_done)
                    finalizers.callback(
                        self._join_npu_maintain,
                        plan.state,
                        plan.maintain_done,
                    )
                elif not context.capturing and is_mtp_layer(self.model_config.hf_text_config, layer_name):
                    # Eager draft projection/MLP/logits do not consume lookup
                    # metadata. Join at next state access or pool reset instead.
                    self._set_state_event(plan.state, "maintain_done", plan.maintain_done)
                else:
                    torch_npu.npu.current_stream().wait_event(plan.maintain_done)
            else:
                self._maintain_npu_plan(plan)
            del get_forward_context()._npu_sparse_offload_plans[plan.group[0]]

    @staticmethod
    def _join_npu_maintain(state, event) -> None:
        # A subsequent Lookup may already have consumed this dependency.
        if state.maintain_done is event:
            # This callback is owned by the ExitStack of the capture that
            # recorded ``event``. The scope restores its context attribute
            # before callbacks run, so rechecking the current generation here
            # would skip the required auxiliary-stream join.
            torch_npu.npu.current_stream().wait_event(event)
            state.maintain_done = None
            state.maintain_done_captured = False
            state.maintain_done_capture_generation = None

    def _maintain_npu_plan(self, plan: DsaPlan) -> None:
        state = plan.state
        torch.ops._C_ascend.dsa_maintain(
            state.index,
            state.reverse,
            state.free_slots,
            state.free_head,
            plan.pools,
            plan.resident_slots,
            plan.modes,
            plan.pools.numel(),
            0,
            self.npu_width - 1,
        )
