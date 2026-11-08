# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Two live production connector processes, with no snapshot restore path.

CPU smoke: python -m tests.e2e.nightly.single_node.ops.singlecard_ops.test_dsa_kvio_online_pd --device cpu
NPU pytest uses one card for the two isolated fixture processes. This is a
component acceptance test; real model acceptance uses run_online_pd.py.
"""

import argparse
import hashlib
import multiprocessing
import sys
import traceback
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

PAGE = 128
BLOCKS = 8
TOKENS = 145
HOT = 2048
CONTROL = 2080
NAMES = ["model.layers.0.self_attn", "model.layers.8.self_attn"]
P_MAIN, P_INDEXER = [5, 2], [4, 1]
D_MAIN, D_INDEXER = [1, 6], [2, 7]
P_ID, D_ID = "online" + "P" * 9, "online" + "D" * 9


def _cache(packed, seed, device="cpu"):
    """Valid BF16 or packed-C8 payloads freshly generated on the P side."""
    result = {}
    for layer, name in enumerate(NAMES):
        if packed:
            key = torch.zeros((BLOCKS, PAGE, 1, 656), dtype=torch.int8)
            key[..., :512] = (seed + layer) % 7 + 1
            key[..., 512:640].view(torch.bfloat16).fill_((seed + layer + 1) / 32)
            key[..., 640:].view(torch.float32).fill_(1)
            planes = (key,)
        else:
            key = torch.arange(BLOCKS * PAGE * 512).remainder(31).reshape(BLOCKS, PAGE, 1, 512)
            key = ((key + seed + layer) / 128).to(torch.bfloat16)
            value = torch.full((BLOCKS, PAGE, 1, 64), (seed + layer + 1) / 32, dtype=torch.bfloat16)
            planes = (key, value)
        indexer = torch.full((BLOCKS, PAGE, 1, 128), seed + layer, dtype=torch.int8)
        scale = torch.full((BLOCKS, PAGE, 1, 1), (seed + 1) / 16, dtype=torch.float32)
        result[name] = tuple(plane.to(device) for plane in planes)
        result[name + ".indexer"] = (indexer.to(device), scale.to(device))
    return result


def _layout():
    return SimpleNamespace(
        num_blocks=BLOCKS,
        kv_cache_groups=[
            SimpleNamespace(layer_names=NAMES, kv_cache_spec=SimpleNamespace(block_size=PAGE)),
            SimpleNamespace(
                layer_names=[name + ".indexer" for name in NAMES], kv_cache_spec=SimpleNamespace(block_size=PAGE)
            ),
        ],
    )


def _config(producer):
    return SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            data_parallel_rank=0,
        ),
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_producer" if producer else "kv_consumer",
            is_kv_producer=producer,
            is_kv_consumer=not producer,
            engine_id="process-fixture",
            kv_port=0,
            kv_connector_extra_config={
                "transfer_backend": "kvio",
                "kvio_mock": True,
                "use_layerwise": True,
                "pd_read_timeout_s": 120,
                "kvio_pd_max_chunk_bytes": 16384,
            },
        ),
    )


def _connector(producer, manager):
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h import kvio_pd_worker
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector import SfaRemoteD2HConnector

    offload = SimpleNamespace(enabled=not producer, transfer_backend="kvio", kvio_mock=True)
    with (
        patch("vllm_ascend.ascend_config.init_ascend_config"),
        patch(
            "vllm_ascend.ascend_config.get_ascend_config",
            return_value=SimpleNamespace(sparse_kv_offload_config=offload),
        ),
        patch.object(kvio_pd_worker, "get_ip", return_value="127.0.0.1"),
    ):
        connector = SfaRemoteD2HConnector(_config(producer), KVConnectorRole.WORKER, _layout())
    # This substitutes the singleton owner only; the connector, workers,
    # transport, destination buffers and data movement remain production code.
    connector._fixture_manager = manager
    return connector


def _bytes(tensor):
    return tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def _validate_destination(caches, packed, seed):
    expected = _cache(packed, seed)
    hashes = {}
    for name, tensors in caches.items():
        source_ids, target_ids = (P_INDEXER, D_INDEXER) if "indexer" in name else (P_MAIN, D_MAIN)
        for component, (actual, source) in enumerate(zip(tensors, expected[name])):
            for token in range(TOKENS):
                assert _bytes(actual[target_ids[token // PAGE], token % PAGE]) == _bytes(
                    source[source_ids[token // PAGE], token % PAGE]
                )
            # The last page tail and an entirely unrelated page stay untouched.
            assert not actual[target_ids[-1], TOKENS % PAGE :].count_nonzero().cpu().item()
            assert not actual[0].count_nonzero().cpu().item()
            hashes[f"{name}/{component}"] = hashlib.sha256(
                b"".join(_bytes(actual[target_ids[token // PAGE], token % PAGE]) for token in range(TOKENS))
            ).hexdigest()
    return hashes


def _attention(backend, packed, seed):
    import vllm_ascend.ops  # noqa: F401 - initialize operators in the normal worker order
    from vllm_ascend.attention.sfa_kv_offload import DeviceOperator
    from vllm_ascend.ops.triton.sparse_offload_plan import resident_plan_inputs

    device = backend.remote_pool.device
    width, dtype = (656, torch.int8) if packed else (512, torch.bfloat16)
    local_key = backend.primitive.local_regions[0].view(dtype).reshape(1, HOT, width)
    local_value = (
        torch.empty((1, HOT, 0), dtype=dtype, device=device)
        if packed
        else backend.primitive.local_regions[1].view(dtype).reshape(1, HOT, 64)
    )
    member = torch.zeros((1, 1, CONTROL + 16), dtype=torch.int16, device=device)
    member[0, 0, CONTROL + 6] = HOT
    selected = [0, 2, 127, 128, 144]
    route = torch.arange(1, len(selected) + 1, dtype=torch.int32, device=device)
    member[0, 0, CONTROL - HOT : CONTROL - HOT + len(selected)] = (-route).to(torch.int16)
    topk = torch.full((1, HOT), -1, dtype=torch.int32, device=device)
    topk[0, : len(selected)] = torch.tensor(selected, dtype=torch.int32, device=device)
    plan = SimpleNamespace(
        topk=topk,
        control_offset=CONTROL,
        block_table=torch.arange(HOT // PAGE, dtype=torch.int32, device=device).reshape(1, -1),
        common_inputs=SimpleNamespace(
            stable_prefix_lens=torch.tensor([TOKENS], dtype=torch.int32, device=device),
            full_kv_block_table=torch.tensor([D_MAIN], dtype=torch.int32, device=device),
        ),
    )
    query = torch.full((1, 16, 512), 1 / 32, dtype=torch.bfloat16, device=device)
    rope = torch.full((1, 16, 64), 1 / 64, dtype=torch.bfloat16, device=device)
    cumulative = torch.ones(1, dtype=torch.int32, device=device)
    lengths = torch.full((1,), HOT, dtype=torch.int32, device=device)
    impl = SimpleNamespace(scale=576**-0.5, sfa_qsfa_tile_size=PAGE, qk_rope_head_dim=64)

    def sfa(key, value, ready):
        indices, table = resident_plan_inputs(topk, ready, plan.block_table, CONTROL)
        return DeviceOperator.execute_sparse_flash_attention_process(
            impl,
            query,
            rope,
            (key.reshape(-1, PAGE, 1, width), value.reshape(HOT // PAGE, PAGE, 1, value.shape[-1])),
            indices,
            None,
            cumulative,
            lengths,
            block_table=table,
        )

    def execute():
        ready = backend.gather(NAMES[0], plan, member, local_key, local_value, PAGE)
        return sfa(local_key, local_value, ready)

    expected_planes = _cache(packed, seed)[NAMES[0]]
    gold_key, gold_value = torch.zeros_like(local_key), torch.zeros_like(local_value)
    for slot, token in enumerate(selected):
        gold_key[0, slot].copy_(expected_planes[0][P_MAIN[token // PAGE], token % PAGE, 0].to(device))
        if not packed:
            gold_value[0, slot].copy_(expected_planes[1][P_MAIN[token // PAGE], token % PAGE, 0].to(device))
    ready = member.clone()
    ready[0, 0, CONTROL - HOT : CONTROL - HOT + len(selected)] = route.to(torch.int16)
    gold = sfa(gold_key, gold_value, ready)
    actual = execute()
    torch.npu.synchronize()
    backend.check_step()
    torch.testing.assert_close(actual.cpu(), gold.cpu(), atol=0, rtol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        replayed = execute()
    try:
        for _ in range(3):
            local_key.zero_()
            local_value.zero_()
            graph.replay()
            torch.npu.synchronize()
            backend.check_step()
            torch.testing.assert_close(replayed.cpu(), gold.cpu(), atol=0, rtol=0)
    finally:
        graph.reset()
        torch.npu.synchronize()
    return backend.stats


def _peer(pipe, producer, packed, device):
    connector = None
    try:
        if device != "cpu":
            import torch_npu  # noqa: F401

            torch.npu.set_device(device)
            from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
            from vllm_ascend.utils import enable_custom_op

            # Spawn creates fresh interpreters and does not inherit the parent
            # pytest conftest's native operator/device initialization.
            init_device_properties_triton()
            if not enable_custom_op():
                raise RuntimeError("Online P/D NPU fixture requires matching native custom operator bindings")
        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h import kvio_pd_worker
        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_transport import Sender, TransportError
        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import (
            SfaPDConsumerMetadata,
            SfaPDProducerMetadata,
        )
        from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend

        caches = _cache(packed, 0, device)
        backend = None
        if not producer:
            dtype, kw, vw = (torch.int8, 656, 0) if packed else (torch.bfloat16, 512, 64)
            keys = [torch.zeros((1, HOT, kw), dtype=dtype, device=device) for _ in NAMES]
            values = [torch.zeros((1, HOT, vw), dtype=dtype, device=device) for _ in NAMES]
            hosts_k = [torch.zeros((BLOCKS, PAGE, kw), dtype=dtype) for _ in NAMES]
            hosts_v = [torch.zeros((BLOCKS, PAGE, vw), dtype=dtype) for _ in NAMES]
            backend = KVIOBackend(NAMES, keys, values, hosts_k, hosts_v, max_rows=1)
            for name in NAMES:
                caches[name] = tuple(t for t in backend.remote_caches(name) if t.numel())
            for name, tensors in caches.items():
                if "indexer" in name:
                    for tensor in tensors:
                        tensor.zero_()
        manager = SimpleNamespace(offload_layer_names=NAMES, kvio_backend=backend)
        connector = _connector(producer, manager)
        with patch.object(kvio_pd_worker, "get_sparse_kv_offload_manager", return_value=manager):
            connector.register_kv_caches(caches)
        pipe.send({"ready": True, "endpoint": None if producer else connector.connector_worker.endpoint})
        while True:
            command = pipe.recv()
            op = command["op"]
            if op == "stop":
                pipe.send(
                    {
                        "audit": connector.connector_worker.audit_state(),
                        "memfabric": [
                            name
                            for name in sys.modules
                            if name == "memfabric_hybrid" or name.startswith("memfabric_hybrid.")
                        ],
                    }
                )
                return
            generation = command.get("generation", "")
            if op == "allocate":
                meta = SfaPDConsumerMetadata()
                meta.add_request(D_ID, D_MAIN, D_INDEXER, kvio_generation=generation, num_tokens=TOKENS)
                connector.bind_connector_metadata(meta)
                connector.start_load_kv(None)
            elif op == "send":
                for name, tensors in _cache(packed, command["seed"], device).items():
                    for target, source in zip(caches[name], tensors):
                        target.copy_(source)
                meta = SfaPDProducerMetadata()
                meta.add_new_req(
                    P_ID,
                    [P_MAIN, P_INDEXER],
                    {
                        "kvio_generation": generation,
                        "remote_host": "127.0.0.1",
                        "remote_port": int(command["endpoint"].rsplit(":", 1)[1]),
                        "remote_tp_size": 1,
                        "remote_pcp_size": 1,
                        "remote_dcp_size": 1,
                    },
                    prompt_len=TOKENS,
                    local_computed_tokens=TOKENS,
                    chunk_finish=True,
                )
                connector.bind_connector_metadata(meta)
                connector.start_load_kv(None)
                for name in command["layers"]:
                    connector.on_kv_cache_written(name)
                    connector.save_kv_layer(name, None, SimpleNamespace())
            elif op == "pending":
                assert connector.get_finished(set()) == (set(), set())
            elif op == "verify":
                assert connector.get_finished(set()) == (set(), {D_ID})
                result = {"hashes": _validate_destination(caches, packed, command["seed"])}
                if device != "cpu":
                    result["get_stats"] = _attention(backend, packed, command["seed"])
                pipe.send(result)
                continue
            elif op == "cleanup":
                connector.get_finished({P_ID if producer else D_ID})
            elif op == "stale":
                header = {
                    "version": 1,
                    "session": "old-session",
                    "request_id": "online",
                    "generation": generation,
                    "op": "open",
                    "layer": "",
                    "component": "",
                    "seq": 0,
                }
                try:
                    Sender().send(command["endpoint"], header)
                except TransportError:
                    pass
                else:
                    raise AssertionError("Stale generation was accepted")
            else:
                raise AssertionError(f"Unknown command {op}")
            pipe.send({"ok": True})
    except BaseException:
        pipe.send({"error": traceback.format_exc()})
    finally:
        if connector is not None:
            connector.shutdown()
        pipe.close()


def _reply(pipe):
    if not pipe.poll(180):
        raise TimeoutError("Live P/D fixture timed out")
    result = pipe.recv()
    assert "error" not in result, result.get("error")
    return result


def _run_case(device, packed):
    context = multiprocessing.get_context("spawn")
    peers = []
    try:
        for producer in (True, False):
            parent, child = context.Pipe()
            process = context.Process(target=_peer, args=(child, producer, packed, device))
            process.start()
            child.close()
            peers.append((parent, process))
        p, d = peers[0][0], peers[1][0]
        _reply(p)
        endpoint = _reply(d)["endpoint"]

        def call(pipe, op, **values):
            pipe.send({"op": op, **values})
            return _reply(pipe)

        call(d, "allocate", generation="generation-one")
        call(p, "send", generation="generation-one", endpoint=endpoint, seed=1, layers=NAMES[:1])
        call(d, "pending")  # Draft/MTP cache is required before completion.
        call(p, "send", generation="generation-one", endpoint=endpoint, seed=1, layers=NAMES[1:])
        first = call(d, "verify", seed=1)
        call(p, "cleanup")
        call(d, "cleanup")
        call(d, "allocate", generation="cancelled-generation")
        call(p, "send", generation="cancelled-generation", endpoint=endpoint, seed=2, layers=NAMES[:1])
        call(d, "cleanup")
        call(p, "cleanup")
        call(d, "allocate", generation="replacement-generation")
        call(p, "stale", generation="cancelled-generation", endpoint=endpoint)
        call(p, "send", generation="replacement-generation", endpoint=endpoint, seed=3, layers=NAMES)
        replacement = call(d, "verify", seed=3)
        assert first["hashes"] != replacement["hashes"]
        reports = [call(pipe, "stop") for pipe in (p, d)]
        for report in reports:
            assert not report["memfabric"]
            assert report["audit"]["failed"] == 0
            assert report["audit"]["complete"] == 2
        assert reports[0]["audit"]["component_hashes"] == reports[1]["audit"]["component_hashes"]
        return {"packed": packed, "device": device, "audits": reports, "destination": replacement}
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
def test_two_process_live_connector_and_resident_attention(packed):
    _run_case("npu:0", packed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    for packed_case in (False, True):
        result = _run_case(arguments.device, packed_case)
        print({"passed": True, "packed": result["packed"], "device": result["device"]})
