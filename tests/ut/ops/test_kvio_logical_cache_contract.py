# SPDX-License-Identifier: Apache-2.0
"""Group-scoped cache uses actual planner validation and distinct layer MRs."""

import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


def descriptors():
    module = SimpleNamespace(
        **run_path(str(ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/storage_plan.py"))
    )
    with patch.dict(sys.modules, {"vllm_ascend.distributed.kv_transfer.sparse_kv_offload.storage_plan": module}):
        return run_path(
            str(ROOT / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_descriptors.py"),
            run_name="vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_descriptors",
        )


def test_group_translation_reused_only_within_its_explicit_step_cache():
    exports = descriptors()
    key1, key2 = [torch.empty((1, 8448, 1, 4), dtype=torch.uint8) for _ in range(2)]
    planner = exports["KVIODescriptorPlanner"]((key1, key2), max_io=4096, direct=True)
    query = torch.zeros((1, 2048), dtype=torch.int32)
    ranks = torch.zeros_like(query)
    membership = torch.zeros((1, 1, 2096), dtype=torch.int16)
    prefix = torch.tensor([4096], dtype=torch.int32)
    table = torch.arange(32, dtype=torch.int32)[None]
    empty = torch.empty(0, dtype=torch.uint8)
    ready = torch.empty_like(membership)
    metadata = torch.tensor([0, 32], dtype=torch.int64)
    translated, bound = [], []
    implementation = SimpleNamespace(
        translate=lambda *args: translated.append(args), bind=lambda *args: bound.append(args)
    )
    cache = {}
    with patch.dict(sys.modules, {"vllm_ascend.ops.triton.kvio_logical_plan": implementation}):
        for key, mr, remote in [(key1, 0, 0), (key2, 1, 1 << 32)]:
            result = planner.plan(
                query,
                membership,
                prefix,
                table,
                key,
                empty,
                torch.tensor([remote, 32]),
                metadata,
                ready,
                128,
                2080,
                2,
                key_mr_id=mr,
                miss_ranks=ranks,
                logical_cache=cache,
            )
            assert result is ready
        assert len(translated) == 1 and len(bound) == 2
        assert bound[0][1] is bound[1][1]
        assert [x[3] for x in bound] == [0, 1]
        assert [x[5] for x in bound] == [0, 1 << 32]
        table.add_(1)
        planner.plan(
            query,
            membership,
            prefix,
            table,
            key1,
            empty,
            metadata,
            metadata,
            ready,
            128,
            2080,
            2,
            miss_ranks=ranks,
            logical_cache={},
        )
        assert len(translated) == 2
    assert planner.workspace.block_ids.numel() == planner.workspace.hash_table.numel() == 0
    assert planner.workspace.remote_offsets.numel() == 4096
    assert planner.workspace.storage_offsets.numel() == 0
    planner.close()


def test_group_reuse_rejects_incompatible_value_page_geometry():
    exports = descriptors()
    key = torch.empty((1, 8448, 1, 4), dtype=torch.uint8)
    value = torch.empty((1, 8448, 1, 2), dtype=torch.uint8)
    planner = exports["KVIODescriptorPlanner"]((key, value), max_io=4096, direct=True)
    query = torch.zeros((1, 2048), dtype=torch.int32)
    membership = torch.zeros((1, 1, 2096), dtype=torch.int16)

    with pytest.raises(ValueError, match="matching token and page geometry"):
        planner.plan(
            query,
            membership,
            torch.tensor([4096], dtype=torch.int32),
            torch.zeros((1, 32), dtype=torch.int32),
            key,
            value,
            torch.tensor([0, 32]),
            torch.tensor([4096, 16]),
            membership.clone(),
            128,
            2080,
            2,
        )
    planner.close()
