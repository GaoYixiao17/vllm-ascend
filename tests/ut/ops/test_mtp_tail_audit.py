# SPDX-License-Identifier: Apache-2.0
"""CPU checks for isolated diagnostic recording, not Graph validation."""

import json
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import torch


def test_tail_audit_defers_all_host_reads_until_explicit_dump(monkeypatch, tmp_path):
    class Manager:
        def _initialize_tail_pages(self, device):
            self.num_layers, self.mtp_layer_id = 2, 1
            self.tail_tags = torch.zeros((2, 2, 1, 2), dtype=torch.int32)
            self.tail_dirty = torch.ones_like(self.tail_tags)
            self.tail_valid = torch.ones((*self.tail_tags.shape, 128), dtype=torch.uint8)
            self.tail_errors = torch.zeros((2, 1), dtype=torch.int32)
            self.tail_origin = torch.tensor([124], dtype=torch.int32)
            self.tail_confirmed = torch.tensor([124], dtype=torch.int32)
            self.tail_host_blocks = torch.tensor([[3, 2]], dtype=torch.int32)
            self.offload_layer_names = ["target", "mtp"]
            self.npu_cache_stride, self.block_size = 768, 128
            self.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=4))

        def _get_offload_layer_id(self, name):
            return self.offload_layer_names.index(name)

        def prepare_npu_tail_pages(self, name, metadata):
            return "prepared"

        def writeback_completed_blocks(self, common, sampled):
            self.tail_dirty.zero_()
            return "committed"

    module = "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager"
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(SparseKVOffloadManager=Manager))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    script = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload/a5/probes/mtp_tail_audit.py"
    audit = run_path(str(script))
    audit["install"](tmp_path)
    manager = Manager()
    manager._initialize_tail_pages("cpu")
    metadata = SimpleNamespace(
        seq_lens=torch.tensor([128]),
        cum_query_lens=torch.tensor([4]),
        positions=torch.tensor([124, 125, 126, 127]),
        req_ids_tensor=torch.tensor([1]),
        prolog_slot_mapping=torch.tensor([508, 509, 510, 511]),
    )
    cpu = torch.Tensor.cpu

    def reject_cpu_read(self, *args, **kwargs):
        raise AssertionError("audit inserted a mid-request host read")

    monkeypatch.setattr(torch.Tensor, "cpu", reject_cpu_read)
    for _ in range(2):
        for name in manager.offload_layer_names:
            assert manager.prepare_npu_tail_pages(name, metadata) == "prepared"
        assert manager.writeback_completed_blocks(metadata, torch.tensor([[1, 2, 3, 4]])) == "committed"
        metadata.positions.add_(4)
    assert not list(tmp_path.glob("*.jsonl"))
    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    audit["dump_all"]()
    rows = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    assert len(rows) == 2
    assert [row["event_count"] for row in rows] == [2, 2]
    assert rows[0]["events"][0]["positions"] == [124, 125, 126, 127]
    assert rows[1]["events"][0]["positions"] == [128, 129, 130, 131]
    assert rows[0]["events"][1]["layer"] == [1]
    assert rows[0]["sampled"] == [1, 2, 3, 4]
    assert not any(row["event_overflow"] or row["step_overflow"] for row in rows)
    audit["dump_all"]()
    assert len(next(tmp_path.glob("*.jsonl")).read_text().splitlines()) == 2
