# SPDX-License-Identifier: Apache-2.0
"""Real full-size plan/validate/commit compile and Graph metadata regression.

No transport or model. Faults are synthetic completion metadata, not actual
URMA failures. Recovery resets the isolated fixture, not a poisoned runtime.
Explicit source SHA prevents accidentally testing an installed old package when
the source worktree differs from the runtime wheel.
"""

import argparse
import hashlib
import json
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import torch
import torch_npu  # noqa: F401


def run(args):
    source = args.source.resolve(strict=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert digest == args.expected_sha256, (str(source), digest, args.expected_sha256)
    api = SimpleNamespace(**run_path(str(source)))
    provenance = dict(source=str(source), sha256=digest)
    print(json.dumps(dict(provenance=provenance)), flush=True)
    layers, pools, page, width, stride, pages, capacity = 79, 16, 128, 656, 16768, 1024, 5056
    geometry_cpu = torch.zeros((2 * layers, 6), dtype=torch.int64)
    for layer in range(layers):
        geometry_cpu[layer] = torch.tensor([layer, layer * pages * page * width, pages, width, stride, 0])
        geometry_cpu[layers + layer] = torch.tensor([layer, 0, pages, 0, stride, 0])
    geometry = geometry_cpu.npu()
    snapshot = torch.full((capacity, 3), -1, dtype=torch.int64, device="npu")
    state_shape = (2, layers, pools, 2)
    initial_tags = (torch.arange(capacity, dtype=torch.int32) % 2).reshape(state_shape).npu()
    tags = initial_tags.clone()
    valid = torch.ones((*state_shape, page), dtype=torch.uint8, device="npu")
    dirty = torch.ones(state_shape, dtype=torch.int32, device="npu")
    request_pools = torch.arange(pools, dtype=torch.int32, device="npu")
    host = torch.tensor([[100, 101]], dtype=torch.int32).repeat(pools, 1).npu()
    confirmed = torch.full((pools,), 256, dtype=torch.int32, device="npu")
    samples = torch.full((pools, 4), -1, dtype=torch.int64, device="npu")
    ws = SimpleNamespace(
        io_nums=torch.zeros(2, dtype=torch.int64, device="npu"),
        error_code=torch.zeros(1, dtype=torch.int32, device="npu"),
        mr_ids=torch.empty(131072, dtype=torch.int64, device="npu"),
        mr_offsets=torch.empty(131072, dtype=torch.int64, device="npu"),
        remote_offsets=torch.empty(131072, dtype=torch.int64, device="npu"),
        block_lengths=torch.empty(131072, dtype=torch.int64, device="npu"),
    )
    latch = torch.zeros(1, dtype=torch.int32, device="npu")
    counters = torch.zeros(3, dtype=torch.int64, device="npu")
    generation_delta = torch.zeros(1, dtype=torch.int32, device="npu")
    transport_error = torch.zeros(1, dtype=torch.int32, device="npu")
    records = []

    def reset(changed):
        tags.copy_(initial_tags)
        generation_delta.zero_()
        transport_error.zero_()
        dirty.fill_(int(changed))
        latch.zero_()
        ws.error_code.zero_()
        counters.zero_()
        ws.io_nums.zero_()
        torch.npu.synchronize()

    def execute(requests, *, inject=False):
        api.plan_writeback(
            geometry,
            snapshot,
            tags,
            valid,
            dirty,
            request_pools,
            host,
            confirmed,
            samples[:requests],
            ws,
            pools,
            layers,
            page,
            requests,
        )
        if inject:
            # Fixed-address, device-only operations replay after planning. Alter
            # the final active K state, so validation must reject the whole batch
            # even after inspecting all preceding descriptors successfully.
            last_state = ((layers - 1) * pools + requests - 1) * 2 + 1
            tags.view(-1)[last_state : last_state + 1].add_(generation_delta)
            # Preserve any genuine planner error. Model a failed transport
            # completion only when the emitted plan itself is valid.
            ws.error_code.copy_(torch.where(ws.error_code != 0, ws.error_code, transport_error))
        api.validate_writeback(snapshot, tags, valid, dirty, host, ws, latch, pools, page)
        api.commit_writeback(snapshot, dirty, ws, latch, counters)

    def verify(requests, changed, mode):
        torch.npu.synchronize()
        count = 2 * layers * requests if changed else 0
        assert ws.io_nums.cpu().tolist() == [count, 0]
        assert latch.cpu().item() == 0
        assert counters.cpu().tolist() == [1, count, count * page * width]
        expected = torch.full(state_shape, int(changed), dtype=torch.int32)
        expected[0, :, :requests] = 0
        assert torch.equal(dirty.cpu(), expected)
        row = dict(mode=mode, requests=requests, changed=changed, io_count=count, status="PASS")
        print(json.dumps(row), flush=True)
        records.append(row)

    def verify_failure(requests, failure, *, calls=1, generation_changed=False):
        torch.npu.synchronize()
        count = 2 * layers * requests
        expected_error = -53 if failure == "generation" else -55
        assert ws.io_nums.cpu().tolist() == [count, 0]
        assert ws.error_code.cpu().item() == expected_error
        assert latch.cpu().item() == expected_error
        assert torch.equal(dirty.cpu(), torch.ones(state_shape, dtype=torch.int32))
        # Attempt count remains visible; failed descriptors/bytes never publish.
        assert counters.cpu().tolist() == [calls, 0, 0]
        last_state = ((layers - 1) * pools + requests - 1) * 2 + 1
        assert snapshot[count - 1].cpu().tolist() == [last_state, 1, 101]
        assert tags.view(-1)[last_state].cpu().item() == 1 + int(generation_changed)
        row = dict(
            mode="graph",
            requests=requests,
            failure=failure,
            poisoned_replay=calls > 1,
            io_count=count,
            counters=[calls, 0, 0],
            status="PASS",
        )
        print(json.dumps(row), flush=True)
        records.append(row)

    for requests in (1, 16):
        reset(True)
        execute(requests)
        verify(requests, True, "eager")
        reset(True)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            execute(requests)
        for changed in (True, False, True):
            reset(changed)
            graph.replay()
            verify(requests, changed, "graph")
        graph.reset()

        # Prewarm the device injection operations outside capture, then keep
        # both fault values dynamic while reusing one captured execution chain.
        reset(True)
        execute(requests, inject=True)
        verify(requests, True, "eager-injection-warmup")
        reset(True)
        fault_graph = torch.npu.NPUGraph()
        with torch.npu.graph(fault_graph):
            execute(requests, inject=True)

        reset(True)
        generation_delta.fill_(1)
        fault_graph.replay()
        verify_failure(requests, "generation", generation_changed=True)

        # Removing the injection must NOT auto-recover a latched failure.
        # Planner clears batch error, but validate must restore the first error.
        tags.copy_(initial_tags)
        generation_delta.zero_()
        fault_graph.replay()
        verify_failure(requests, "generation", calls=2)

        reset(True)
        fault_graph.replay()
        verify(requests, True, "graph-generation-fixture-reset-recovery")

        reset(True)
        transport_error.fill_(-55)
        fault_graph.replay()
        verify_failure(requests, "transport")
        transport_error.zero_()
        fault_graph.replay()
        verify_failure(requests, "transport", calls=2)

        reset(True)
        fault_graph.replay()
        verify(requests, True, "graph-transport-fixture-reset-recovery")
        fault_graph.reset()
    return dict(status="PASS", provenance=provenance, checks=records, peak_hbm_bytes=torch.npu.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    result = run(args)
    args.result.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
