# SPDX-License-Identifier: Apache-2.0
"""Full 79-layer/16-pool writeback validation/commit Graph compiler regression.

No transport, model, Host mapping or remote pool is created. Synthetic completed
PUT descriptors exercise the real post-Wait validation and dirty publication.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.kvio_writeback import commit_writeback, validate_writeback


def run():
    capacity, pools, page = 2 * 79 * 16 * 2, 16, 128
    states_cpu = torch.arange(capacity, dtype=torch.int64).flip(0)
    logical_cpu = states_cpu % 2
    host_cpu = 100 + states_cpu % 2
    snapshot = torch.stack((states_cpu, logical_cpu, host_cpu), dim=1).npu()
    tags_initial = (torch.arange(capacity, dtype=torch.int32) % 2).npu()
    tags = tags_initial.clone()
    dirty = torch.ones(capacity, dtype=torch.int32, device="npu")
    valid = torch.ones(capacity, page, dtype=torch.uint8, device="npu")
    host = torch.tensor([[100, 101]], dtype=torch.int32).repeat(pools, 1).npu()
    lengths_cpu = torch.arange(capacity, dtype=torch.int64) * 17 + 83968
    workspace = SimpleNamespace(
        io_nums=torch.zeros(2, dtype=torch.int64, device="npu"),
        mr_ids=torch.empty(131072, dtype=torch.int64, device="npu"),
        block_lengths=lengths_cpu.npu(),
        error_code=torch.zeros(1, dtype=torch.int32, device="npu"),
    )
    latch = torch.zeros(1, dtype=torch.int32, device="npu")
    counters = torch.tensor([7, 11, 13], dtype=torch.int64, device="npu")
    records = []

    def reset(count, failure):
        tags.copy_(tags_initial)
        dirty.fill_(1)
        workspace.io_nums[0] = count
        workspace.io_nums[1] = 0
        workspace.error_code.zero_()
        latch.zero_()
        counters.copy_(torch.tensor([7, 11, 13], dtype=torch.int64, device="npu"))
        if failure == "tag":
            tags[int(states_cpu[count - 1])] = 99
        elif failure == "transport":
            workspace.error_code.fill_(-55)
        torch.npu.synchronize()

    def execute(record_io):
        validate_writeback(snapshot, tags, valid, dirty, host, workspace, latch, pools, page)
        commit_writeback(snapshot, dirty, workspace, latch, counters, record_io=record_io)

    def verify(count, failure, record_io, mode):
        torch.npu.synchronize()
        expected = torch.ones(capacity, dtype=torch.int32)
        if failure is None:
            expected[states_cpu[:count]] = 0
        assert torch.equal(dirty.cpu(), expected), (count, failure, record_io, "dirty")
        expected_counter = [7, 11, 13]
        if record_io:
            expected_counter[0] += 1
            if failure is None:
                expected_counter[1] += count
                expected_counter[2] += int(lengths_cpu[:count].sum())
        assert counters.cpu().tolist() == expected_counter, (count, failure, record_io, "counters")
        assert int(latch.cpu()[0]) == ({None: 0, "tag": -53, "transport": -55}[failure])
        row = dict(mode=mode, capacity=capacity, count=count, failure=failure, record_io=record_io, status="PASS")
        print(json.dumps(row), flush=True)
        records.append(row)

    for record_io in (False, True):
        # First compile the exact failing full geometry, including valid_count
        # generation validation. All later cases reuse these fixed tensors.
        reset(capacity, None)
        execute(record_io)
        verify(capacity, None, record_io, "eager-warmup")
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            execute(record_io)
        # The first two replays specifically test a full->empty transition.
        for count, failure in (
            (5056, None),
            (0, None),
            (1, None),
            (255, None),
            (256, None),
            (257, None),
            (4096, None),
            (5056, "tag"),
            (5056, "transport"),
        ):
            reset(count, failure)
            graph.replay()
            verify(count, failure, record_io, "graph")
        graph.reset()
    return dict(status="PASS", checks=records, peak_hbm_bytes=torch.npu.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    result = run()
    args.result.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
