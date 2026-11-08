# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Independent CPU processes exercise actual Gloo TP readiness/error collectives."""

import datetime
import multiprocessing
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.ut.kv_offload.test_kvio_pd_worker import D_ID, GENERATION, TOKENS, config, d_metadata, layouts
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h import kvio_pd_worker as module


def _run_rank(rank, size, failed_rank, rendezvous, scenario, results):
    """Each process owns its worker and enters the real CPU collective group."""
    try:
        dist.init_process_group(
            backend="gloo",
            init_method="file://" + rendezvous,
            rank=rank,
            world_size=size,
            timeout=datetime.timedelta(seconds=8),
        )
        settings = config()
        settings.parallel_config.tensor_parallel_size = size
        with (
            patch.object(module, "get_tensor_model_parallel_rank", return_value=rank),
            patch.object(module, "get_tp_group", return_value=SimpleNamespace(cpu_group=dist.group.WORLD)),
            patch.object(module, "get_ip", return_value="127.0.0.1"),
        ):
            worker = module.KVIOPDConsumerWorker(settings, True, layouts())
        worker._components = {("0", "indexer"): SimpleNamespace(group=1, block_size=4)}
        worker._device = torch.device("cpu")
        if scenario == "allocation":
            if rank == failed_rank:
                worker._owners[(1, 2)] = "different-request"
            try:
                worker.start_load_kv(d_metadata())
            except RuntimeError as error:
                assert "TP group failed" in str(error)
            else:
                raise AssertionError("Rank-local lease failure must fail the whole TP group")
        else:
            state = module._ReceiveRequest(D_ID, GENERATION, TOKENS, [1, 3], [2, 5], time.monotonic() + 30)
            worker._requests[module.get_external_request_id(D_ID)] = state
            if scenario == "generation":
                if rank == failed_rank:
                    state.generation += "-different"
                state.complete.add(("0", "indexer"))
                try:
                    worker.get_finished()
                except RuntimeError as error:
                    assert "different request generations" in str(error)
                else:
                    raise AssertionError("Mismatched generations must never become ready")
            else:
                if rank != failed_rank:
                    state.complete.add(("0", "indexer"))
                assert worker.get_finished() == (set(), set())
                if rank != failed_rank:
                    assert worker._tp_pending_finished == {(D_ID, GENERATION)}
                    assert state.reported
                if scenario == "ready":
                    state.complete.add(("0", "indexer"))
                    assert worker.get_finished() == (set(), {D_ID})
                    assert worker.get_finished() == (set(), set())
                    assert not worker._tp_pending_finished
                else:
                    if rank == failed_rank:
                        if scenario == "timeout":
                            state.deadline = time.monotonic() - 1
                        else:
                            worker._failure = RuntimeError(f"rank-{rank} receiver failure")
                    try:
                        worker.get_finished()
                    except RuntimeError as error:
                        assert "TP group failed" in str(error)
                    else:
                        raise AssertionError("A local receive failure must fail every rank")
        if scenario != "ready":
            assert worker._failure is not None
            # Every peer is poisoned, but still reaches the next collective
            # boundary instead of one rank returning or throwing beforehand.
            try:
                worker.get_block_ids_with_load_errors()
            except RuntimeError as error:
                assert "TP group failed" in str(error)
            else:
                raise AssertionError("A failed TP worker cannot resume")
        results.put({"rank": rank, "scenario": scenario, "passed": True})
    except BaseException:
        results.put({"rank": rank, "scenario": scenario, "passed": False, "traceback": traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize(
    "size,scenario,failed_rank",
    [(size, "ready", size - 1) for size in (2, 4, 8)]
    + [
        (size, scenario, failed_rank)
        for size in (2, 4, 8)
        for scenario in ("timeout", "failure", "allocation", "generation")
        for failed_rank in range(1, size)
    ],
)
def test_real_gloo_tp_completion_and_rank_local_errors_are_collective(tmp_path, size, scenario, failed_rank):
    """Bound process lifetime so an inconsistent collective order is an explicit failure."""
    if not dist.is_gloo_available():
        pytest.skip("CPU Gloo is required for the TP process regression")
    # The CPU-only UT runtime supplies import mocks. Fork inherits those mocks;
    # each child then creates an independent real Gloo process group and worker.
    context = multiprocessing.get_context("fork")
    results = context.Queue()
    rendezvous = str(tmp_path / "gloo-rendezvous")
    processes = [
        context.Process(target=_run_rank, args=(rank, size, failed_rank, rendezvous, scenario, results))
        for rank in range(size)
    ]
    try:
        for process in processes:
            process.start()
        for process in processes:
            process.join(timeout=20)
        assert not any(process.is_alive() for process in processes), "TP CPU collective did not terminate"
        assert all(process.exitcode == 0 for process in processes)
        reports = [results.get(timeout=2) for _ in processes]
        assert {report["rank"] for report in reports} == set(range(size))
        assert all(report["passed"] for report in reports), reports
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
        results.close()
