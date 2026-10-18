# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Prefetch each IndexShare follower's exact historical KV misses."""

import torch
import torch_npu
from vllm.forward_context import get_forward_context

from vllm_ascend.attention.utils import wait_for_kv_layer_from_connector
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    DSA_COMPACT_PLAN_CONTROL_OFFSET,
)

_FULL_PLAN_CONTROL_OFFSET = 16 * 1024
_PLAN_CONTROL_WORDS = 16
_GATHER_CORES = 32


def indexshare_plan_width(backend):
    control = DSA_COMPACT_PLAN_CONTROL_OFFSET if backend == "turbo_lookup" else _FULL_PLAN_CONTROL_OFFSET
    return control + _PLAN_CONTROL_WORDS


class DsaIndexSharePrefetch:
    def __init__(self, manager):
        if not hasattr(torch.ops._C_ascend, "dsa_kv_gather"):
            raise RuntimeError("IndexShare prefetch requires the dsa_kv_gather custom op")
        self.manager = manager
        self.stream = torch_npu.npu.Stream()
        self.pending = {}
        self.consumer_plan = torch.empty(
            (manager.max_num_topk_rows, 1, indexshare_plan_width(manager.lookup_backend)),
            dtype=torch.int16,
            device=manager.topk_buffers_k[0].device,
        )

    def _join_pending(self):
        for done, _ in self.pending.values():
            torch_npu.npu.current_stream().wait_event(done)
        self.pending.clear()

    def drain(self):
        """Finish an interrupted forward before its pool rows can be reassigned."""
        self.stream.synchronize()
        self.pending.clear()

    def submit_next(self, layer_name, plan):
        if plan.next_layer + 1 >= len(plan.group):
            return
        follower = plan.group[plan.next_layer + 1]
        wait_for_kv_layer_from_connector(follower)
        layer = self.manager._get_offload_layer_id(follower)
        host_k, host_v = self.manager.get_fused_overlap_cpu_kv_inputs(follower)
        context = get_forward_context()
        finalizers = getattr(context, "_graph_capture_finalizers", None)
        if context.capturing and finalizers is not None and not getattr(context, "_dsa_prefetch_finalizer", False):
            # A failed/partial capture must still join every auxiliary branch.
            finalizers.callback(self._join_pending)
            context._dsa_prefetch_finalizer = True
        # The previous SFA has finished reading the reusable ready plan. Only
        # historical slots are copied, so the next Prolog can write its tail.
        self.stream.wait_event(torch_npu.npu.current_stream().record_event())
        with torch_npu.npu.stream(self.stream):
            ready = torch.ops._C_ascend.dsa_kv_gather(
                plan.topk,
                plan.membership,
                plan.common_inputs.stable_prefix_lens,
                plan.common_inputs.full_kv_block_table,
                self.manager.topk_buffers_k[layer],
                self.manager.topk_buffers_v[layer],
                host_k,
                host_v,
                self.consumer_plan[: plan.topk.shape[0]],
                self.manager.block_size,
                plan.control_offset,
                _GATHER_CORES,
            )
            done = self.stream.record_event()
        for tensor in (plan.topk, plan.membership, *plan.common_inputs):
            tensor.record_stream(self.stream)
        self.pending[follower] = (done, ready)

    def consume(self, layer_name, plan):
        pending = self.pending.pop(layer_name, None)
        if pending is None:
            return plan.membership
        done, ready = pending
        torch_npu.npu.current_stream().wait_event(done)
        return ready
