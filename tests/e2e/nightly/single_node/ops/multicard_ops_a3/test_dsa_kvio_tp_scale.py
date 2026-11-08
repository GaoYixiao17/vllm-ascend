# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Explicit TP4/8 device acceptance, independent of the existing TP2 entry.

Each process maps the same cold inode and owns its local resident caches.
Both eager and captured GETs observe CPU updates and owner-only cross-page
PUT. Every possible nonowner is separately injected as the failing rank;
group failure must retain dirty state and reject output publication.

These tests require four/eight visible NPUs, respectively. They are separate
from the two-card fixtures so selecting those fixtures still requires two.
No native RDMA or MemFabric data path is exercised.
"""

import pytest

from tests.e2e.nightly.single_node.ops.multicard_ops_a3.test_dsa_kvio_tp2 import (
    _run_workers,
)
from tests.e2e.nightly.single_node.ops.multicard_ops_a3.test_dsa_kvio_tp2 import (
    _worker as eager_worker,
)
from tests.e2e.nightly.single_node.ops.multicard_ops_a3.test_dsa_kvio_tp2_graph import (
    _worker as graph_worker,
)


@pytest.mark.parametrize(
    "world_size,failure_rank",
    [(size, rank) for size in (4, 8) for rank in range(1, size)],
    ids=[f"tp{size}-failure-rank{rank}" for size in (4, 8) for rank in range(1, size)],
)
@pytest.mark.parametrize("packed", [False, True], ids=["bf16-k-rope", "c8-packed"])
@pytest.mark.parametrize("graph", [False, True], ids=["eager", "full-graph"])
def test_kvio_tp_scale_shared_inode_owner_put_and_nonowner_failure(tmp_path, world_size, failure_rank, packed, graph):
    _run_workers(
        tmp_path,
        packed,
        world_size=world_size,
        failure_rank=failure_rank,
        worker=graph_worker if graph else eager_worker,
    )
