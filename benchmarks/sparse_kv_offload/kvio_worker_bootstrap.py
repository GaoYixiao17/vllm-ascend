# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Install only the offline KVIO mock fixture; leave MemFabric imports unused."""

import head_weight_compare
import profile_hook
import staged_kv_restore as restore
from benchmark_paths import BINDING_DIR

import vllm_ascend

if BINDING_DIR is not None:
    vllm_ascend.__path__.insert(0, str(BINDING_DIR))

FACTORY = "vllm.distributed.kv_transfer.kv_connector.factory"
TARGETS = frozenset(
    {
        FACTORY,
        "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager",
        "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler",
    }
)


def patch(module):
    if module.__name__ == FACTORY:
        module.KVConnectorFactory.register_connector(
            "KVIOMockSnapshotConnector", "kvio_snapshot_connector", "KVIOMockSnapshotConnector"
        )
    else:
        restore.patch(module)


restore.install(targets=TARGETS, patch_module=patch)
head_weight_compare.install()
profile_hook.install()
