# SPDX-License-Identifier: Apache-2.0
"""Small NPU capture/replay validation of the isolated MTP audit hook.

Uses production mapped prepare/commit kernels, two independently captured
Graphs sharing one device event counter, dynamic metadata and bounded overflow.
No model is loaded. This validates instrumentation, not model MTP correctness.
"""

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import mtp_tail_audit as audit
import torch
import torch_npu  # noqa: F401
from memfabric_hybrid import offload

import vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager as manager_module
from vllm_ascend.ops.triton.sparse_offload_plan import commit_completed_tail_blocks, prepare_tail_pages


class Harness:
    def _initialize_tail_pages(self, device):
        self.num_layers, self.mtp_layer_id, self.npu_cache_stride, self.block_size = 2, 1, 768, 128
        self.offload_layer_names = ["target", "mtp"]
        self.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=0))
        self.cache = torch.zeros((2, 1, 768, 1, 656), dtype=torch.int8, device=device)
        self.host = offload.empty([2, 4, 128, 1, 656], dtype=torch.int8, pin_memory=True)
        self.host.fill_(17)
        self.tail_tags = torch.full((2, 2, 1, 2), -1, dtype=torch.int32, device=device)
        self.tail_dirty = torch.zeros_like(self.tail_tags)
        self.tail_valid = torch.zeros((*self.tail_tags.shape, 128), dtype=torch.uint8, device=device)
        self.tail_errors = torch.zeros((2, 1), dtype=torch.int32, device=device)
        self.tail_origin = torch.full((1,), -1, dtype=torch.int32, device=device)
        self.tail_confirmed = torch.zeros(1, dtype=torch.int32, device=device)
        self.tail_request_pools = torch.full((1,), -1, dtype=torch.int32, device=device)
        self.tail_host_blocks = torch.full((1, 2), -1, dtype=torch.int32, device=device)
        self.addresses = torch.tensor(
            [[self.cache[i].data_ptr() for i in range(2)], [0, 0], [self.host[i].data_ptr() for i in range(2)], [0, 0]],
            dtype=torch.int64,
            device=device,
        )

    def _get_offload_layer_id(self, name):
        return self.offload_layer_names.index(name)

    def prepare_npu_tail_pages(self, name, metadata):
        layer = self._get_offload_layer_id(name)
        prepare_tail_pages(
            self.cache[layer],
            self.host[layer],
            metadata,
            self.tail_tags[0, layer],
            self.tail_valid[0, layer],
            self.tail_dirty[0, layer],
            self.tail_errors[layer],
            self.tail_confirmed,
            self.tail_origin,
            self.tail_request_pools,
            self.tail_host_blocks,
            128,
            layer == 0,
            host_address=self.addresses[2, layer : layer + 1],
        )

    def writeback_completed_blocks(self, common, sampled):
        commit_completed_tail_blocks(
            self.addresses,
            self.tail_tags,
            self.tail_valid,
            self.tail_dirty,
            self.tail_request_pools,
            self.tail_host_blocks,
            self.tail_confirmed,
            sampled,
            1,
            self.cache[0],
            0,
            128,
            True,
        )


def run(args):
    original = manager_module.SparseKVOffloadManager
    # Isolated process: patch the hook's class lookup only, never product code.
    manager_module.SparseKVOffloadManager = Harness
    try:
        audit.install(args.output)
    finally:
        manager_module.SparseKVOffloadManager = original
    manager = Harness()
    manager._initialize_tail_pages(torch.device("npu"))
    metadata = SimpleNamespace(
        num_decodes=1,
        req_ids_tensor=torch.tensor([1], device="npu"),
        seq_lens=torch.tensor([128], device="npu", dtype=torch.int32),
        cum_query_lens=torch.tensor([4], device="npu", dtype=torch.int32),
        positions=torch.arange(124, 128, device="npu", dtype=torch.int32),
        prolog_slot_mapping=torch.arange(508, 512, device="npu", dtype=torch.int64),
        block_table=torch.tensor([[3, 2, 1, 0]], device="npu", dtype=torch.int32),
    )
    samples = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64, device="npu")
    position_offsets = torch.arange(4, dtype=torch.int32, device="npu")
    graphs = []

    def reset():
        manager.tail_tags.fill_(-1)
        manager.tail_dirty.zero_()
        manager.tail_valid.zero_()
        manager.tail_errors.zero_()
        manager.tail_origin.fill_(-1)
        manager._tail_audit_cursor.zero_()

    def body(names):
        for name in names:
            manager.prepare_npu_tail_pages(name, metadata)
            manager.cache[manager._get_offload_layer_id(name)].fill_(17)

    # Two graph objects freeze different Python paths but must use the same
    # dynamic device cursor and newly supplied metadata on every replay.
    for names in (("target", "mtp"), ("mtp",)):
        reset()
        body(names)
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            body(names)
        graphs.append(graph)
    reset()
    manager._tail_audit_steps = 0
    for end in (128, 256, 384, 128):
        reset()
        metadata.seq_lens.fill_(end)
        metadata.positions.copy_(position_offsets + end - 4)
        graphs[0].replay()
        metadata.seq_lens.add_(1)
        metadata.positions.add_(1)
        graphs[1].replay()
        manager.writeback_completed_blocks(metadata, samples)
    # More events than capacity: index clamps safely, while the true count
    # continues to advance. Dump must report overflow instead of hiding it.
    reset()
    for _ in range(audit._CAPACITY + 1):
        graphs[1].replay()
    manager.writeback_completed_blocks(metadata, samples)
    audit.dump_all()
    path = next(args.output.glob("tail-dp0-pid*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 5
    for row, end in zip(rows[:4], (128, 256, 384, 128)):
        assert row["event_count"] == 3 and not row["event_overflow"], row
        assert [event["layer"] for event in row["events"]] == [[0], [1], [1]]
        assert [event["seq_lens"][0] for event in row["events"]] == [end, end, end + 1]
        assert [event["positions"][0] for event in row["events"]] == [end - 4, end - 4, end - 3]
    assert rows[4]["event_count"] == audit._CAPACITY + 1 and rows[4]["event_overflow"]
    # The last valid row is the only saturation target. A step beyond the
    # history capacity must not index outside the allocation.
    manager._tail_audit_steps = audit._STEPS
    sentinel = manager._tail_audit_history[-1].clone()
    manager.writeback_completed_blocks(metadata, samples)
    assert torch.equal(manager._tail_audit_history[-1], sentinel)
    manager._tail_audit_steps = manager._tail_audit_dumped  # Avoid dumping unused rows at exit.
    for graph in graphs:
        graph.reset()
    return dict(
        status="PASS",
        dynamic_steps=4,
        events_per_step=3,
        event_overflow_detected=True,
        step_overflow_guard=True,
        peak_hbm_bytes=torch.npu.max_memory_allocated(),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.npu.set_device(0)
    config = offload.OffloadConfig()
    config.device_id, config.rank_id, config.world_size = 0, 0, 1
    config.reserve_size = config.alloc_size = 64 << 20
    config.scene = offload.Scene.SHARED
    assert offload.initialize(config) == 0
    try:
        result = run(args)
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
    finally:
        torch.npu.synchronize()
        gc.collect()
        offload.uninitialize()


if __name__ == "__main__":
    main()
