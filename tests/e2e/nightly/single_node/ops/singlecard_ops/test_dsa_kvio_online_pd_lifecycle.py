# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Live P/D multi-request, cancellation and bounded-history acceptance.

CPU smoke: python -m tests.e2e.nightly.single_node.ops.singlecard_ops.test_dsa_kvio_online_pd_lifecycle --device cpu
The device tests use two independent production connector processes on one NPU.
"""

import argparse
import multiprocessing
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops.test_dsa_kvio_online_pd import (
    BLOCKS,
    HOT,
    NAMES,
    PAGE,
    TOKENS,
    _attention,
    _cache,
    _connector,
    _reply,
)

_ACTIVE_FIELDS = (
    "_requests",
    "_owners",
    "_cancelled_terminal",
    "_request_generations",
    "_sessions",
    "_progress",
    "_hashes",
    "_completed_requests",
    "_cancelled_requests",
)
_BOUNDED_FIELDS = ("_receipts", "_tombstones")
_HISTORY_LIMIT = 64


def _request(name, generation, seed, tokens, *, mapping="a", serial=0):
    blocks = (tokens + PAGE - 1) // PAGE
    p_main, p_indexer, d_main, d_indexer = (
        ([5, 2], [4, 1], [1, 6], [2, 7]) if mapping == "a" else ([0, 3, 4], [0, 2, 3], [2, 3, 4], [0, 1, 3])
    )
    assert blocks <= min(map(len, (p_main, p_indexer, d_main, d_indexer)))
    return {
        "name": name,
        "generation": generation,
        "seed": seed,
        "tokens": tokens,
        "p_id": f"{name}P{serial:08d}",
        "d_id": f"{name}D{serial:08d}",
        "p_main": p_main[:blocks],
        "p_indexer": p_indexer[:blocks],
        "d_main": d_main[:blocks],
        "d_indexer": d_indexer[:blocks],
    }


def _fill_source(caches, packed, spec, device):
    fresh = _payload_caches(packed, spec, device)
    for name, tensors in caches.items():
        blocks = spec["p_indexer"] if "indexer" in name else spec["p_main"]
        for target, source in zip(tensors, fresh[name]):
            for block in blocks:
                target[block].copy_(source[block])


def _payload_caches(packed, spec, device="cpu"):
    caches = _cache(packed, spec["seed"])
    if not spec.get("baseline_payload", False):
        tokens = torch.arange(BLOCKS * PAGE).reshape(BLOCKS, PAGE, 1, 1)
        for layer, name in enumerate(NAMES):
            if packed:
                key = caches[name][0]
                key[..., :512].copy_(((tokens + spec["seed"] + layer) % 13 + 1).to(torch.int8))
                key[..., 512:640].view(torch.bfloat16).copy_((tokens % 17 + spec["seed"] + layer + 1) / 64)
                key[..., 640:].view(torch.float32).copy_((tokens % 5 + 1) / 16)
            indexer, scale = caches[name + ".indexer"]
            indexer.copy_(((tokens + spec["seed"] + layer) % 61 - 30).to(torch.int8))
            scale.copy_((tokens % 7 + 1) / 16)
    return {name: tuple(tensor.to(device) for tensor in tensors) for name, tensors in caches.items()}


def _update_golden(golden, packed, spec, start, end, layers):
    """Independent logical-token mapping; never consult received coverage."""
    expected = _payload_caches(packed, spec)
    for name, tensors in golden.items():
        if not any(name == layer or name == layer + ".indexer" for layer in layers):
            continue
        source_ids = spec["p_indexer"] if "indexer" in name else spec["p_main"]
        target_ids = spec["d_indexer"] if "indexer" in name else spec["d_main"]
        for target, source in zip(tensors, expected[name]):
            token = start
            while token < end:
                block, offset = divmod(token, PAGE)
                count = min(end - token, PAGE - offset)
                destination = target[target_ids[block], offset : offset + count]
                destination.copy_(source[source_ids[block], offset : offset + count].reshape_as(destination))
                token += count


def _assert_golden(caches, golden):
    # Compare the entire allocation, including unrelated requests, padding and
    # recycled block tails, using exact byte representation for BF16/scales.
    for name, tensors in caches.items():
        for actual, expected in zip(tensors, golden[name]):
            torch.testing.assert_close(
                actual.contiguous().view(torch.uint8).cpu(),
                expected.contiguous().view(torch.uint8),
                rtol=0,
                atol=0,
            )


def _state_counts(worker):
    return {
        "active": {name: len(getattr(worker, name)) for name in _ACTIVE_FIELDS if hasattr(worker, name)},
        "bounded": {name: len(getattr(worker, name)) for name in _BOUNDED_FIELDS if hasattr(worker, name)},
        "poisoned": worker._failure is not None,
        "cancelled": worker.audit_state().get("cancelled", 0),
    }


def _lifecycle_peer(pipe, producer, packed, device):
    connector = None
    try:
        if device != "cpu":
            import torch_npu  # noqa: F401

            torch.npu.set_device(device)
            from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
            from vllm_ascend.utils import enable_custom_op

            init_device_properties_triton()
            if not enable_custom_op():
                raise RuntimeError("Lifecycle NPU fixture requires matching native custom operators")
        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h import kvio_pd_worker
        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_transport import Sender
        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import (
            SfaPDConsumerMetadata,
            SfaPDProducerMetadata,
        )
        from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage

        caches = _cache(packed, 0, device)
        backend = None
        if not producer:
            dtype, kw, vw = (torch.int8, 656, 0) if packed else (torch.bfloat16, 512, 64)
            keys = [torch.zeros((1, HOT, kw), dtype=dtype, device=device) for _ in NAMES]
            values = [torch.zeros((1, HOT, vw), dtype=dtype, device=device) for _ in NAMES]
            host_k = [torch.zeros((BLOCKS, PAGE, kw), dtype=dtype) for _ in NAMES]
            host_v = [torch.zeros((BLOCKS, PAGE, vw), dtype=dtype) for _ in NAMES]
            backend = NativeUrmaStorage(NAMES, keys, values, host_k, host_v, max_rows=1)
            for name in NAMES:
                caches[name] = tuple(tensor for tensor in backend.remote_caches(name) if tensor.numel())
            for name, tensors in caches.items():
                if "indexer" in name:
                    for tensor in tensors:
                        tensor.zero_()
        golden = {
            name: tuple(torch.zeros(tensor.shape, dtype=tensor.dtype) for tensor in tensors)
            for name, tensors in caches.items()
        }
        manager = SimpleNamespace(offload_layer_names=NAMES, native_storage=backend)
        connector = _connector(producer, manager)
        with patch.object(kvio_pd_worker, "get_sparse_kv_offload_manager", return_value=manager):
            connector.register_kv_caches(caches)
        worker = connector.connector_worker
        late_frames = {}
        pipe.send({"ready": True, "endpoint": None if producer else worker.endpoint})
        while True:
            command = pipe.recv()
            operation = command["op"]
            specs = command.get("requests", [])
            if operation == "allocate":
                metadata = SfaPDConsumerMetadata()
                for spec in specs:
                    metadata.add_request(
                        spec["d_id"],
                        spec["d_main"],
                        spec["d_indexer"],
                        kvio_generation=spec["generation"],
                        num_tokens=spec["tokens"],
                    )
                connector.bind_connector_metadata(metadata)
                connector.start_load_kv(None)
            elif operation == "send":
                metadata = SfaPDProducerMetadata()
                for spec in specs:
                    _fill_source(caches, packed, spec, device)
                    metadata.add_new_req(
                        spec["p_id"],
                        [spec["p_main"], spec["p_indexer"]],
                        {
                            "kvio_generation": spec["generation"],
                            "remote_host": "127.0.0.1",
                            "remote_port": int(command["endpoint"].rsplit(":", 1)[1]),
                            "remote_tp_size": 1,
                            "remote_pcp_size": 1,
                            "remote_dcp_size": 1,
                        },
                        prompt_len=spec["tokens"],
                        local_computed_tokens=spec.get("end", spec["tokens"]),
                        chunk_finish=spec.get("final", True),
                    )
                connector.bind_connector_metadata(metadata)
                connector.start_load_kv(None)
                for name in command.get("layers", NAMES):
                    connector.on_kv_cache_written(name)
                    connector.save_kv_layer(name, None, SimpleNamespace())
            elif operation == "expect":
                for spec in specs:
                    _update_golden(
                        golden,
                        packed,
                        spec,
                        spec.get("start", 0),
                        spec.get("end", spec["tokens"]),
                        command.get("layers", NAMES),
                    )
                _assert_golden(caches, golden)
            elif operation == "check":
                _assert_golden(caches, golden)
            elif operation == "finished":
                sending, receiving = connector.get_finished(set(command.get("ids", [])))
                pipe.send({"sending": sending, "receiving": receiving, "state": _state_counts(worker)})
                continue
            elif operation == "capture_late":
                spec = specs[0]
                key = ("0", "k")
                start, sequence, _ = worker._progress[(spec["name"], spec["generation"], *key)]
                session = worker._sessions[command["endpoint"], spec["name"], spec["generation"]]
                component = worker._components[key]
                header = worker._header("data", spec["name"], spec["generation"], session, *key, sequence)
                header.update(
                    producer_session=worker.session,
                    start_token=start,
                    end_token=start + 1,
                    dtype=str(component.tensor.dtype),
                    token_bytes=component.token_bytes,
                    final=False,
                )
                late_frames[spec["name"], spec["generation"]] = (header, b"\x7f" * component.token_bytes)
            elif operation == "late":
                spec = specs[0]
                header, payload = late_frames[spec["name"], spec["generation"]]
                reply = Sender().send(command["endpoint"], header, payload)
                assert reply.get("cancelled") is True
                assert reply["generation"] == spec["generation"]
                assert reply["producer_session"] == worker.session
                assert reply["receiver_session"] == header["session"]
            elif operation == "attention":
                assert device != "cpu"
                spec = specs[0]
                assert spec["tokens"] == TOKENS and spec["p_main"] == [5, 2] and spec["d_main"] == [1, 6]
                pipe.send({"get_stats": _attention(backend, packed, spec["seed"])})
                continue
            elif operation == "state":
                pipe.send(_state_counts(worker))
                continue
            elif operation == "stop":
                pipe.send(
                    {
                        "audit": worker.audit_state(),
                        "state": _state_counts(worker),
                        "memfabric": [
                            name
                            for name in sys.modules
                            if name == "memfabric_hybrid" or name.startswith("memfabric_hybrid.")
                        ],
                    }
                )
                return
            else:
                raise AssertionError(f"Unknown lifecycle command: {operation}")
            pipe.send({"ok": True})
    except BaseException:
        pipe.send({"error": traceback.format_exc()})
    finally:
        if connector is not None:
            connector.shutdown()
        pipe.close()


def _completed_hashes(audit):
    return {
        key: value
        for receipt in audit["receipts"].values()
        if receipt["status"] == "complete"
        for key, value in receipt["component_hashes"].items()
    }


def _assert_empty(state):
    assert not state["poisoned"]
    assert not any(state["active"].values()), state
    assert all(count <= _HISTORY_LIMIT for count in state["bounded"].values()), state


def _run_lifecycle(device, packed, cycles=80):
    context = multiprocessing.get_context("spawn")
    peers = []
    try:
        for producer in (True, False):
            parent, child = context.Pipe()
            process = context.Process(target=_lifecycle_peer, args=(child, producer, packed, device))
            process.start()
            child.close()
            peers.append((parent, process))
        p, d = peers[0][0], peers[1][0]
        _reply(p)
        endpoint = _reply(d)["endpoint"]

        def call(pipe, operation, **values):
            pipe.send({"op": operation, **values})
            return _reply(pipe)

        first = _request("multi-a", "cancelled-generation", 1, TOKENS)
        other = _request("multi-b", "surviving-generation", 2, 263, mapping="b")
        partial = [{**first, "end": 129, "final": False}, {**other, "end": 130, "final": False}]
        call(d, "allocate", requests=[first, other])
        for layers in (NAMES[:1], NAMES[1:]):
            call(p, "send", requests=partial, endpoint=endpoint, layers=layers)
            call(d, "expect", requests=partial, layers=layers)
            assert call(d, "finished")["receiving"] == set()
        call(p, "capture_late", requests=[first], endpoint=endpoint)
        assert call(d, "finished", ids=[first["d_id"]])["receiving"] == {first["d_id"]}
        assert call(d, "finished")["receiving"] == set()

        call(p, "send", requests=[first, other], endpoint=endpoint)
        call(d, "expect", requests=[{**other, "start": 130}])
        assert call(d, "finished")["receiving"] == {other["d_id"]}
        for pipe, field in ((p, "p_id"), (d, "d_id")):
            call(pipe, "finished", ids=[first[field], other[field]])
            _assert_empty(call(pipe, "state"))

        replacement = _request("multi-a", "replacement-generation", 4, TOKENS, serial=1)
        call(d, "allocate", requests=[replacement])
        call(p, "late", requests=[first], endpoint=endpoint)
        call(d, "check")  # Old DATA has different bytes and must write nothing.
        call(p, "send", requests=[replacement], endpoint=endpoint)
        call(d, "expect", requests=[replacement])
        assert call(d, "finished")["receiving"] == {replacement["d_id"]}
        for pipe, field in ((p, "p_id"), (d, "d_id")):
            call(pipe, "finished", ids=[replacement[field]])
            _assert_empty(call(pipe, "state"))
        cancellation_baseline = [call(pipe, "state")["cancelled"] for pipe in (p, d)]
        assert cancellation_baseline == [1, 1]

        for index in range(cycles):
            spec = _request(
                f"bounded-{index}",
                f"loop-generation-{index}",
                5 + index % 17,
                (1, 127, 128, 129, 145, 255)[index % 6],
                mapping="a" if index % 2 == 0 else "b",
            )
            call(d, "allocate", requests=[spec])
            call(p, "send", requests=[spec], endpoint=endpoint)
            call(d, "expect", requests=[spec])
            assert call(d, "finished")["receiving"] == {spec["d_id"]}
            for peer_index, (pipe, field) in enumerate(((p, "p_id"), (d, "d_id"))):
                call(pipe, "finished", ids=[spec[field]])
                state = call(pipe, "state")
                _assert_empty(state)
                assert state["cancelled"] == cancellation_baseline[peer_index]

        final = _request("resident-final", "resident-generation", 23, TOKENS)
        final["baseline_payload"] = True  # Preserve the existing native-SFA oracle unchanged.
        call(d, "allocate", requests=[final])
        call(p, "send", requests=[final], endpoint=endpoint)
        call(d, "expect", requests=[final])
        assert call(d, "finished")["receiving"] == {final["d_id"]}
        attention = call(d, "attention", requests=[final]) if device != "cpu" else None
        for pipe, field in ((p, "p_id"), (d, "d_id")):
            call(pipe, "finished", ids=[final[field]])
        reports = [call(pipe, "stop") for pipe in (p, d)]
        for report in reports:
            assert not report["memfabric"]
            _assert_empty(report["state"])
            assert report["audit"]["failed"] == 0
            assert report["audit"]["complete"] == cycles + 3
            assert report["audit"]["cancelled"] == 1
        assert _completed_hashes(reports[0]["audit"]) == _completed_hashes(reports[1]["audit"])
        return {"device": device, "packed": packed, "cycles": cycles, "audits": reports, "attention": attention}
    finally:
        for pipe, process in peers:
            pipe.close()
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()


@pytest.mark.parametrize("packed", [False, True], ids=["bf16", "c8-packed"])
def test_live_multi_request_cancel_reuse_and_bounded_history(packed):
    _run_lifecycle("npu:0", packed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cycles", type=int, default=80)
    options = parser.parse_args()
    for packed_case in (False, True):
        report = _run_lifecycle(options.device, packed_case, options.cycles)
        print({"passed": True, "packed": packed_case, "device": options.device, "cycles": report["cycles"]})
