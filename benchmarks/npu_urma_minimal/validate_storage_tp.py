#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Low-HBM multi-rank real URMA Gather, owner PUT and group failure validation."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401
from validate_native_optimizations import PAGE, Fixture

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import SparseKVOffloadManager


def worker(rank, a):
    torch.npu.set_device(rank)
    torch.npu.set_per_process_memory_fraction(0.01)
    dist.init_process_group("hccl", init_method=f"tcp://127.0.0.1:{a.port}", rank=rank, world_size=a.world_size)
    # ProcessGroupHCCL creates its communicator lazily. Establish ownership
    # before native URMA probes/borrows the process-wide RA service.
    warmup = torch.ones(1, device="npu")
    dist.all_reduce(warmup)
    torch.npu.synchronize()
    assert warmup.item() == a.world_size
    cpu = dist.new_group(backend="gloo")
    a.device_map = {int(k): v for k, v in json.loads(a.devices).items()}
    a.initialize_remote = rank == 0
    f = Fixture(a)
    records = []
    try:
        dist.barrier(group=cpu)
        m = object.__new__(SparseKVOffloadManager)
        m.native_storage, m.storage_backend, m.kvio_stream = f.backend, None, torch.npu.Stream()
        m.topk_buffers_k, m.topk_buffers_v = f.keys, f.values
        m.max_num_topk_rows, m.lookup_backend, m.block_size = f.rows, "turbo_lookup", PAGE
        m.tp_size, m.tp_rank = a.world_size, rank
        m.tp_group = SimpleNamespace(cpu_group=cpu, all_reduce=lambda t: dist.all_reduce(t))
        m._get_offload_layer_id = f.names.index
        pool = m._get_storage_backend()

        def gather():
            plan = f.lookup()
            for layer, name in enumerate(f.names):
                m.gather_kv(name, plan, plan.membership, consumer_plan=f.ready[layer])
            return plan

        for rate in (0.0, 0.9, 1.0):
            f.reset(rate)
            plan = gather()
            torch.npu.synchronize()
            f.check(plan)
            pool.check_step()
            records.append(dict(mode="gather", hit_rate=rate, status="PASS"))
        f.reset(0.0)
        stream = torch.npu.Stream()
        stream.wait_event(torch.npu.current_stream().record_event())
        with torch.npu.stream(stream):
            gather()
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        f.graphs.append(graph)
        with torch.npu.graph(graph, stream=stream):
            gather()
        for shift, rate in enumerate((0.9, 1.0, 0.0)):
            f.reset(rate, 17 * (shift + 1))
            graph.replay()
            torch.npu.synchronize()
            # check() uses the captured logical plan; use actual resident/ready
            # bytes via the storage parity helper instead of stale eager plans.
            from validate_storage_pool import check_bytes

            check_bytes(f)
            pool.check_step()
            records.append(dict(mode="graph", hit_rate=rate, status="PASS"))
        f.backend.configure_writeback(1, PAGE)
        shape = (2, 2, 1, 2)
        m.tail_tags = torch.full(shape, -1, dtype=torch.int32, device="npu")
        m.tail_dirty = torch.ones(shape, dtype=torch.int32, device="npu")
        m.tail_valid = torch.zeros((*shape, PAGE), dtype=torch.uint8, device="npu")
        m.tail_tags[..., 0], m.tail_tags[..., 1] = 2, 1
        m.tail_valid[..., 0, :4] = 1
        m.tail_valid[..., 1, :] = 1
        m.tail_request_pools = torch.tensor([0], dtype=torch.int32, device="npu")
        m.tail_host_blocks = torch.tensor([[2, 1]], dtype=torch.int32, device="npu")
        m.tail_confirmed = torch.tensor([2 * PAGE - 4], dtype=torch.int32, device="npu")
        m.tail_visibility = torch.zeros(1, device="npu")
        m.tail_writeback_done = None
        sampled = torch.full((1, 4), 42, dtype=torch.int64, device="npu")
        for plane, caches in enumerate((f.keys, f.values)):
            for layer, cache in enumerate(caches):
                cache[:, -PAGE:].fill_(31 + plane * 2 + layer)
                f.source[layer][plane][1].fill_(31 + plane * 2 + layer)
        m.writeback_completed_blocks(SimpleNamespace(num_decodes=1), sampled)
        torch.npu.synchronize()
        assert bool((m.tail_dirty[..., 0].cpu() == 1).all())
        assert bool((m.tail_dirty[..., 1].cpu() == 0).all())
        stats = f.backend.stats
        assert stats["put_descriptors"] == (4 if rank == 0 else 0), stats
        f.reset(0.0)
        gather()
        torch.npu.synchronize()
        check_bytes(f)
        records.append(dict(mode="owner_put", put_descriptors=stats["put_descriptors"], status="PASS"))
        # A follower's invalid page route must poison every peer and retain
        # dirty state everywhere, even if the owner completed its physical PUT.
        m.tail_dirty[..., 1] = 1
        if rank == a.world_size - 1:
            m.tail_host_blocks[0, 1] = -1
        try:
            m.writeback_completed_blocks(SimpleNamespace(num_decodes=1), sampled)
        except RuntimeError as error:
            assert f"TP{a.world_size} failed" in str(error)
        else:
            raise AssertionError("Peer failure was not propagated")
        assert bool((m.tail_dirty[..., 1].cpu() == 1).all())
        assert f.backend.error_code() != 0
        records.append(dict(mode="peer_failure_no_dirty_publication", status="PASS"))
        (a.output / f"rank-{rank}.json").write_text(
            json.dumps(
                dict(rank=rank, records=records, max_allocated=torch.npu.max_memory_allocated(), status="PASS"),
                indent=2,
            )
            + "\n"
        )
    finally:
        f.close()
        dist.destroy_process_group()


def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    mp.spawn(worker, args=(a,), nprocs=a.world_size, join=True)
    result = [json.loads((a.output / f"rank-{r}.json").read_text()) for r in range(a.world_size)]
    assert all(row["status"] == "PASS" for row in result)
    (a.output / "results.json").write_text(
        json.dumps(dict(world_size=a.world_size, status="PASS", ranks=result), indent=2) + "\n"
    )
    print("STORAGE_TP_REAL_URMA_PASS", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "library", "kernel", "devices"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--world-size", type=int, default=2)
    p.add_argument("--port", type=int, default=29544)
    p.add_argument("--rows", type=int, default=4)
    p.add_argument("--aivs", type=int, default=2)
    p.add_argument("--fused-gather", action="store_true", help="Use experimental two-launch logical URMA Gather")
    p.add_argument("--window", type=int, default=16)
    main(p.parse_args())
