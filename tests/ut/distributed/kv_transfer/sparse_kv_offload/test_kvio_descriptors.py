# SPDX-License-Identifier: Apache-2.0
"""Descriptor contracts independent of a CPU or mock payload transport."""

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_descriptors import (
    KVIODescriptorPlanner,
    create_workspace,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.native_storage import NativeUrmaStorage


@pytest.mark.parametrize("capacity", [0, -1, 3])
def test_workspace_rejects_invalid_descriptor_capacity(capacity):
    with pytest.raises(ValueError, match="power of two"):
        create_workspace("cpu", capacity)


def test_missing_runtime_config_cannot_allocate_a_local_remote_pool():
    key = torch.empty(1, 8, 1, 4)
    value = torch.empty(1, 8, 1, 2)
    with pytest.raises(ValueError, match="requires a runtime configuration"):
        NativeUrmaStorage(["layer"], [key], [value], [key], [value], 1)


def test_descriptor_geometry_uses_byte_widths_and_registered_regions():
    key = torch.empty(1, 8, 1, 512, dtype=torch.bfloat16)
    value = torch.empty(1, 8, 1, 64, dtype=torch.bfloat16)
    planner = KVIODescriptorPlanner((key, value), max_io=8)
    membership = torch.zeros(1, 1, 2096, dtype=torch.int16)
    args = (
        torch.zeros(1, 2048, dtype=torch.int32),
        membership,
        torch.tensor([128], dtype=torch.int32),
        torch.zeros(1, 1, dtype=torch.int32),
        key,
        value,
        torch.tensor([0, 4]),
        torch.tensor([4096, 4]),
        membership.clone(),
        128,
        2080,
        32,
        0,
        1,
    )
    assert planner._validate_plan(*args) == (0, 4096, 4, 1024, 128)
    bad = list(args)
    bad[4] = key.clone()
    with pytest.raises(ValueError, match="registered MR"):
        planner._validate_plan(*bad)
    planner.close()
    with pytest.raises(RuntimeError, match="closed"):
        planner._validate_plan(*args)
