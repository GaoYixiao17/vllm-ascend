# SPDX-License-Identifier: Apache-2.0
"""Snapshot replay must restore device caches before publishing readiness."""

import hashlib
import importlib.util
import json
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_worker import _Component, _layer_number

RUNNER = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload/a5/runner"


@pytest.fixture
def replay(tmp_path, monkeypatch):
    paths = ModuleType("benchmark_paths")
    paths.INPUT = paths.RUN = paths.SNAPSHOT = tmp_path
    monkeypatch.setitem(sys.modules, "benchmark_paths", paths)
    spec = importlib.util.spec_from_file_location("a5_staged_restore_test", RUNNER / "staged_kv_restore.py")
    restore = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(restore)
    worker_module = ModuleType("vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_worker")
    worker_module.get_external_request_id = lambda request_id: request_id
    worker_module._layer_number = _layer_number

    class Worker:
        def register_kv_caches(self, caches):
            pass

        def start_load_kv(self, metadata):
            for req in metadata.requests:
                self._requests.setdefault(req.req_id, SimpleNamespace(complete=set()))

    worker_module.KVIOPDConsumerWorker = Worker
    monkeypatch.setitem(sys.modules, worker_module.__name__, worker_module)
    restore.patch(worker_module)
    monkeypatch.setattr(torch.npu, "synchronize", Mock())

    def create(*, scale=True, rows_per_block=1, dtype=torch.int8, omit_scale=False):
        worker = Worker()
        names = ["model.layers.0.self_attn", "model.layers.6.self_attn"]
        worker.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_rank=0), model_config=SimpleNamespace(model="six-layer")
        )
        worker.kv_cache_config = SimpleNamespace(num_blocks=8)
        worker._lock = threading.RLock()
        worker._requests, worker._components = {}, {}
        uploaded, payloads, layers = [], [], []

        def upload(name, key, value, *, block_ids):
            assert len(block_ids) == key.shape[0]
            uploaded.append((name, block_ids.tolist()))

        worker.offload_manager = SimpleNamespace(
            offload_layer_names=names, native_storage=SimpleNamespace(upload_snapshot=Mock(side_effect=upload))
        )
        for name in names:
            layer_id = _layer_number(name)
            payload = {"k": torch.arange(48, dtype=torch.uint8).reshape(2, 4, 1, 6)}
            targets = {"k": torch.zeros((8, 4, 1, 6), dtype=torch.uint8)}
            for key, width, kind in [("indexer", 3, dtype)] + ([("scale", 1, torch.float32)] if scale else []):
                shape = (8 * rows_per_block, 4 // rows_per_block, 1, width)
                targets[key] = torch.full(shape, -1, dtype=kind)
                source = torch.arange(2 * 4 * width).reshape(2 * rows_per_block, *shape[1:]).to(kind)
                if not (key == "scale" and omit_scale):
                    payload[key] = source
            for key, tensor in targets.items():
                worker._components[layer_id, key] = _Component.create(tensor, 0 if key == "k" else 1, 4, 8)
            info = {key: {"external_block_size": 4, "scale": 1 if key == "k" else rows_per_block} for key in payload}
            file = tmp_path / f"layer-{layer_id}.pt"
            torch.save(payload, file)
            layers.append(
                {
                    "layer": name,
                    "file": file.name,
                    "file_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                    "components": info,
                }
            )
            payloads.append(payload)
        (tmp_path / "capture_summary.json").write_text('{"status":"captured_rank_consistency_passed"}')
        (tmp_path / "manifest.json").write_text(json.dumps({"tp_rank": 0, "prompt_tokens": 8, "layers": layers}))
        worker.register_kv_caches({})
        req = SimpleNamespace(req_id="replay", num_tokens=8, main_block_ids=[6, 1, 7], indexer_block_ids=[4, 2, 3])
        return worker, SimpleNamespace(requests=[req]), payloads, uploaded

    return create


@pytest.mark.parametrize("scale", [False, True])
@pytest.mark.parametrize("rows_per_block", [1, 2])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_restores_noncontiguous_indexer_blocks_before_ready(replay, scale, rows_per_block, dtype, monkeypatch):
    worker, metadata, payloads, uploaded = replay(scale=scale, rows_per_block=rows_per_block, dtype=dtype)
    before = {key: component.byte_blocks.clone() for key, component in worker._components.items()}

    def synchronized():
        assert not worker._kvio_ready
        assert not worker._requests["replay"].complete

    monkeypatch.setattr(torch.npu, "synchronize", synchronized)
    worker.start_load_kv(metadata)
    assert [ids for _, ids in uploaded] == [[6, 1], [6, 1]]
    for layer_id, payload in zip(("0", "6"), payloads):
        for key in ("indexer", "scale"):
            if key not in payload:
                continue
            target = worker._components[layer_id, key].byte_blocks
            assert torch.equal(target[[4, 2]], payload[key].view(torch.uint8).reshape(2, -1))
            untouched = [0, 1, 3, 5, 6, 7]
            assert torch.equal(target[untouched], before[layer_id, key][untouched])
    assert worker._requests["replay"].complete == worker._components.keys()
    assert worker._kvio_ready == worker._kvio_restored == {"replay"}
    worker.start_load_kv(metadata)
    assert len(uploaded) == 2  # Repeated metadata must not overwrite an active decode.


def test_missing_snapshot_component_fails_registration(replay):
    with pytest.raises(AssertionError, match="components"):
        replay(omit_scale=True)


@pytest.mark.parametrize("failure", ["upload", "layout", "synchronize"])
def test_failure_never_marks_request_complete(replay, monkeypatch, failure):
    worker, metadata, _, _ = replay()
    if failure == "upload":
        worker.offload_manager.native_storage.upload_snapshot.side_effect = RuntimeError("upload failed")
    elif failure == "layout":
        worker._kvio_staged_manifest["layers"][0]["components"]["indexer"]["scale"] = 9
    else:
        monkeypatch.setattr(torch.npu, "synchronize", Mock(side_effect=RuntimeError("copy failed")))
    with pytest.raises((RuntimeError, AssertionError)):
        worker.start_load_kv(metadata)
    assert not worker._kvio_ready and not worker._kvio_restored
    assert not worker._requests["replay"].complete
