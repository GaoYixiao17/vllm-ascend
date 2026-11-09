# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Admit only sequential MTP3 for the established symmetric KVIO topology."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tests.ut.distributed.kv_transfer.sparse_kv_offload.test_kvio_tp2_config import config, offload
from tests.ut.kv_offload.test_kvio_pd_connector import config as connector_config
from tests.ut.kv_offload.test_kvio_pd_connector import offload as connector_offload
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector import SfaRemoteD2HConnector
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import _npu_cache_geometry
from vllm_ascend.utils import AscendDeviceType


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("eager", [False, True])
def test_mtp3_preserves_request_pool_and_target_verify_geometry(tp, batch, eager):
    vc = config(tp)
    vc.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=3)
    vc.model_config.enforce_eager = eager
    vc.scheduler_config = SimpleNamespace(max_num_seqs=batch, max_num_batched_tokens=4 * batch)
    with patch("vllm_ascend.ascend_config.get_ascend_device_type", return_value=AscendDeviceType.A3):
        offload()._validate_preconditions(vc)
    width, slots, stride = _npu_cache_geometry(vc, 128)
    assert (width, slots, stride) == (4, 8192 + 4 * 2048, 8192 + 4 * 2048 + 3 * 128)
    assert vc.scheduler_config.max_num_seqs == batch
    assert vc.scheduler_config.max_num_batched_tokens == 4 * batch
    assert 4 * batch * 2048 * 2 <= 131072  # Worst-case K and V descriptors.
    for producer in (False, True):
        transfer = connector_config(producer)
        transfer.parallel_config.tensor_parallel_size = tp
        transfer.speculative_config = vc.speculative_config
        transfer.model_config.enforce_eager = True if producer else eager
        transfer.scheduler_config = vc.scheduler_config
        connector = object.__new__(SfaRemoteD2HConnector)
        connector.is_producer, connector.is_consumer, connector.use_layerwise = producer, not producer, True
        connector._validate_kvio_config(transfer, connector_offload(producer))


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize(
    "method,width", [("mtp", 0), ("mtp", 1), ("mtp", 2), ("mtp", 4), ("draft_model", 3), ("eagle3", 3), (None, 3)]
)
def test_other_speculation_is_rejected_at_both_entry_points(tp, method, width):
    speculative = SimpleNamespace(method=method, num_speculative_tokens=width)
    vc = config(tp)
    vc.speculative_config = speculative
    with pytest.raises(ValueError, match="MTP3"):
        offload()._validate_preconditions(vc)
    transfer = connector_config()
    transfer.parallel_config.tensor_parallel_size = tp
    transfer.speculative_config = speculative
    connector = object.__new__(SfaRemoteD2HConnector)
    connector.is_producer, connector.is_consumer, connector.use_layerwise = False, True, True
    with pytest.raises(ValueError, match="MTP3"):
        connector._validate_kvio_config(transfer, connector_offload())
