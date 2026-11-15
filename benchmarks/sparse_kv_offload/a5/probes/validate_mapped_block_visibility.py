# SPDX-License-Identifier: Apache-2.0
"""Production mapped block PUT, immediate device load and CPU byte visibility.

Run one worker per selected device. No model or external pool is used. This
probe intentionally adds no fence/cache flush between PUT and device readback.
The default Triton reader can share dirty L2 lines with the writer and is only
a baseline. --gather-library adds the separate AscendC MTE consumer before it;
the caller must configure that library's matching OPP before starting Python.
"""

import argparse
import gc
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401
from memfabric_hybrid import offload
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.sparse_offload_plan import commit_completed_tail_blocks


@triton.jit
def read_mapped(addresses, output, ELEMENTS: tl.constexpr, BLOCK: tl.constexpr):
    layer = tl.program_id(0)
    source = tl.load(addresses + layer).to(tl.pointer_type(tl.int8))
    for tile in range(tl.cdiv(ELEMENTS, BLOCK)):
        offset = tile * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(source + offset, offset < ELEMENTS, other=0)
        tl.store(output + layer * ELEMENTS + offset, values, offset < ELEMENTS)


def mapped_geometry(layers, prefix, allocation, reserve):
    """Pure CPU bounds checks before any NPU context or Host allocation."""
    if type(layers) is not int or not 1 <= layers <= 79:
        raise ValueError("layers must be 1..79")
    if type(prefix) is not int or prefix < 0 or prefix % 64:
        raise ValueError("Host prefix must be nonnegative and 64-byte aligned")
    block_bytes = 128 * 656
    payload = layers * 4 * block_bytes
    if prefix and prefix < block_bytes:
        raise ValueError("Nonzero prefix must leave one complete low-address guard block")
    if allocation is None:
        allocation = prefix + payload
    if type(allocation) is not int or not prefix + payload <= allocation < 1 << 63:
        raise ValueError("Mapped backing must cover prefix plus payload in signed int64")
    if type(reserve) is not int or not allocation <= reserve < 1 << 63:
        raise ValueError("MemFabric reserve must cover the requested mapped backing")
    return allocation, payload, block_bytes if prefix else 0


def run(args):
    layers, page, width, stride, blocks = args.layers, 128, 656, 768, 4
    cpu_source = torch.arange(layers * stride * width, dtype=torch.int64).reshape(layers, stride, width)
    source = torch.empty((layers, stride, width), dtype=torch.int8, device="npu")
    # Preserve the production packed FP8 shape; transport receives its byte view.
    fp8 = source.view(torch.float8_e4m3fn)
    allocation, payload_bytes, guard_bytes = mapped_geometry(
        layers, args.host_prefix_bytes, args.mapped_bytes, args.reserve_bytes
    )
    # Allocate/register the actual large mapping, but never fill its unused
    # prefix or suffix. Only the payload window and low-address guard are touched.
    backing = offload.empty([allocation], dtype=torch.int8, pin_memory=True)
    host = backing[args.host_prefix_bytes : args.host_prefix_bytes + payload_bytes].view(layers, blocks, page, width)
    guard = backing[:guard_bytes]
    mapping = dict(
        backing_base=backing.data_ptr(),
        requested_backing_bytes=allocation,
        actual_tensor_storage_bytes=backing.untyped_storage().nbytes(),
        configured_pool_reserve_bytes=args.reserve_bytes,
        configured_pool_alloc_bytes=args.reserve_bytes,
        payload_bytes=payload_bytes,
        low_guard_bytes=guard_bytes,
        layer_pointers=[host[layer].data_ptr() for layer in range(layers)],
        layer_offsets=[host[layer].data_ptr() - backing.data_ptr() for layer in range(layers)],
        physical_residency="not measured; tensor storage size is not an RSS measurement",
    )
    print(json.dumps(dict(mapping=mapping)), flush=True)
    addresses = torch.tensor(
        [
            [source[layer].data_ptr() for layer in range(layers)],
            [0] * layers,
            [host[layer].data_ptr() for layer in range(layers)],
            [0] * layers,
        ],
        dtype=torch.int64,
        device="npu",
    )
    tags = torch.full((2, layers, 1, 2), -1, dtype=torch.int32, device="npu")
    tags[0, :, :, 1] = 1
    valid = torch.zeros((*tags.shape, page), dtype=torch.uint8, device="npu")
    valid[0, :, :, 1] = 1
    dirty = torch.zeros_like(tags)
    pools = torch.tensor([0], dtype=torch.int32, device="npu")
    host_blocks = torch.tensor([[3, 2]], dtype=torch.int32, device="npu")
    confirmed = torch.tensor([252], dtype=torch.int32, device="npu")
    samples = torch.full((1, 4), -1, dtype=torch.int64, device="npu")
    readback = torch.empty_like(host, device="npu")
    gather_inputs = []
    gather_output = None
    if args.gather_library:
        torch.ops.load_library(args.gather_library)
        gather = torch.ops._C_ascend.dsa_kv_gather_mf_bench
        topk, control = 2048, 2080
        # Repeated source tokens use distinct destination slots, avoiding any
        # consumer-side duplicate-store race while checking all four Host pages.
        query = (torch.arange(topk, dtype=torch.int32, device="npu") % (blocks * page)).reshape(1, topk)
        member_cpu = torch.zeros((1, 1, control + 16), dtype=torch.int16)
        member_cpu[0, 0, control - topk : control] = -torch.arange(1, topk + 1, dtype=torch.int16)
        member_cpu[0, 0, control + 6] = topk
        member = member_cpu.npu()
        prefix = torch.tensor([blocks * page], dtype=torch.int32, device="npu")
        table = torch.arange(blocks, dtype=torch.int32, device="npu").reshape(1, blocks)
        gather_output = torch.empty((layers, 1, topk, width), dtype=torch.uint8, device="npu")
        value = torch.empty((1, topk, 0), dtype=torch.uint8, device="npu")
        host_empty = torch.empty((blocks, page, 0), dtype=torch.uint8)
        for layer in range(layers):
            gather_inputs.append(
                (
                    query,
                    member,
                    prefix,
                    table,
                    gather_output[layer],
                    value,
                    host[layer].view(torch.uint8),
                    host_empty,
                    torch.empty_like(member),
                    page,
                    control,
                    args.gather_cores,
                )
            )
    records = []

    def execute():
        commit_completed_tail_blocks(
            addresses,
            tags,
            valid,
            dirty,
            pools,
            host_blocks,
            confirmed,
            samples,
            1,
            fp8[0:1].view(torch.int8),
            0,
            page,
            True,
        )
        # No host reads or waits here. Graph capture also prevents a hidden
        # device-to-host result check in the binding from silently passing.
        for inputs in gather_inputs:
            gather(*inputs)
        read_mapped[(layers,)](addresses[2], readback, blocks * page * width, 2048)

    def reset(version, accepted, changed):
        expected_source = ((cpu_source * 29 + version * 37) % 256).to(torch.int8)
        source.copy_(expected_source.npu())
        guard.fill_(53)
        host.fill_(-53)
        readback.fill_(-87)
        if gather_output is not None:
            gather_output.fill_(0xA5)
        dirty.zero_()
        dirty[0, :, :, 1] = int(changed)
        samples.fill_(-1)
        samples[0, :accepted] = 42
        torch.npu.synchronize()
        expected = torch.full(host.shape, -53, dtype=torch.int8)
        if accepted == 4 and changed:
            expected[:, 2] = expected_source[:, stride - page :]
        return expected

    def verify(expected, mode, accepted, changed):
        torch.npu.synchronize()
        cpu_ok = torch.equal(host, expected)
        guard_ok = bool((guard == 53).all())
        device_ok = torch.equal(readback.cpu(), expected)
        mte_ok = None
        if gather_output is not None:
            expected_mte = expected.view(layers, blocks * page, width).repeat(1, 4, 1).view(torch.uint8)
            mte_ok = torch.equal(gather_output[:, 0].cpu(), expected_mte)
        remaining = dirty[0, :, :, 1].cpu()
        dirty_ok = bool((remaining == int(changed and accepted < 4)).all())
        result = dict(
            mode=mode,
            layers=layers,
            accepted=accepted,
            dirty=changed,
            cpu_payload=cpu_ok,
            device_payload=device_ok,
            mte_payload=mte_ok,
            dirty_state=dirty_ok,
            low_guard=guard_ok,
        )
        records.append(result)
        print(json.dumps(result), flush=True)
        assert cpu_ok and device_ok and dirty_ok and guard_ok and mte_ok is not False, result

    reset(0, 4, True)
    execute()  # Compile before capture.
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        execute()
    for iteration in range(args.repeats):
        for accepted, changed in ((0, True), (1, True), (3, True), (4, True), (4, False)):
            for mode in ("eager", "graph"):
                expected = reset(iteration * 10 + accepted + int(changed), accepted, changed)
                execute() if mode == "eager" else graph.replay()
                verify(expected, mode, accepted, changed)
    del graph
    return dict(status="PASS", mapping=mapping, records=records, max_memory_allocated=torch.npu.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=79)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument(
        "--gather-library", help="Optional mapped AscendC MTE bench binding, e.g. /tmp/kvgather-mf/binding.so"
    )
    parser.add_argument("--gather-cores", type=int, default=8)
    parser.add_argument("--host-prefix-bytes", type=int, default=0)
    parser.add_argument(
        "--mapped-bytes", type=int, help="Actual Host backing tensor allocation, not just a reservation"
    )
    parser.add_argument("--reserve-bytes", type=int, default=64 << 20)
    args = parser.parse_args()
    try:
        mapped_geometry(args.layers, args.host_prefix_bytes, args.mapped_bytes, args.reserve_bytes)
    except ValueError as error:
        parser.error(str(error))
    torch.npu.set_device(0)
    config = offload.OffloadConfig()
    config.device_id, config.rank_id, config.world_size = 0, 0, 1
    config.reserve_size = config.alloc_size = args.reserve_bytes
    config.scene = offload.Scene.SHARED
    assert offload.initialize(config) == 0
    try:
        result = run(args)
        args.result.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        torch.npu.synchronize()
        gc.collect()
        offload.uninitialize()


if __name__ == "__main__":
    main()
