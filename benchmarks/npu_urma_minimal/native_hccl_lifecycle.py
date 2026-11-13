#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Exercise owned and HCCL-borrowed RA lifetimes with actual NPU GET/PUT."""
import argparse
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_descriptors import GET_OPCODE, PUT_OPCODE
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_urma import KVIOPrimitiveURMA


def exercise(args, name):
    local = torch.zeros(8192, dtype=torch.uint8, device="npu")
    expected = torch.arange(576).to(torch.uint8)
    local[64:640].copy_(expected)
    config = SimpleNamespace(
        kvio_urma_library=args.library,
        kvio_urma_kernel=args.kernel,
        kvio_urma_endpoint=args.endpoint,
        kvio_urma_device=args.device,
        kvio_urma_aivs=8,
    )
    primitive = KVIOPrimitiveURMA((local,), args.remote_bytes, config, max_io=16)
    try:
        ws = primitive.workspace
        ws.io_nums.copy_(torch.tensor([1, 0], dtype=torch.int64, device="npu"))
        ws.mr_ids[0] = 0
        ws.mr_offsets[0] = 64
        ws.block_ids[0] = 2
        ws.block_lengths[0] = 576
        ws.hash_table[2, 0] = 2
        # Dedicated scratch page at the end of this experiment's Host segment.
        ws.hash_table[2, 1] = args.remote_bytes - 4096
        for opcode in (PUT_OPCODE, GET_OPCODE):
            if opcode == GET_OPCODE:
                local.fill_(0xA5)
            primitive.transfer(opcode)
            torch.npu.synchronize()
            assert int(ws.error_code.cpu()[0]) == 0
            assert int(ws.wait_out.cpu()[0]) == 1
        torch.testing.assert_close(local[64:640].cpu(), expected)
        assert bool((local[:64].cpu() == 0xA5).all())
        assert bool((local[640:].cpu() == 0xA5).all())
    finally:
        primitive.close()
    print(name + "_NPU_GET_PUT_CLOSE_PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("library", "kernel", "endpoint"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--device", default="udmac0d1e2")
    parser.add_argument("--remote-bytes", type=int, required=True)
    parser.add_argument("--port", type=int, default=59510)
    args = parser.parse_args()
    torch.npu.set_device(0)
    exercise(args, "OWNED_RA")
    dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{args.port}", rank=0, world_size=1)
    try:
        group = dist.distributed_c10d._get_default_group()
        group._get_backend(torch.device("npu")).get_hccl_comm_name(0)
        for cycle in range(2):
            exercise(args, f"HCCL_BORROWED_RA_{cycle}")
            value = torch.ones(1, device="npu")
            dist.all_reduce(value)
            torch.npu.synchronize()
            torch.testing.assert_close(value.cpu(), torch.ones(1))
            print("HCCL_STILL_USABLE_AFTER_NATIVE_CLOSE", cycle, flush=True)
    finally:
        dist.destroy_process_group()
