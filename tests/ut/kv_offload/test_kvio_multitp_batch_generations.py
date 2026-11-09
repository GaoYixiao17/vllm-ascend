# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""HTTP prompt-list children retain independent pool allocation identities."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from tests.ut.kv_offload.test_kvio_pd_connector import config
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import SfaPDProducerMetadata
from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.scheduler import SFAPDRD2HScheduler

_PACKAGE = "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h"


@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("batch", [2, 4])
def test_child_generation_is_shared_between_roles_and_replaced_independently(tp, batch):
    vc = config()
    vc.parallel_config.tensor_parallel_size = tp
    cache = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["model.layers.0.self_attn"], kv_cache_spec=SimpleNamespace(block_size=4))
        ]
    )
    with patch(_PACKAGE + ".scheduler.get_ip", return_value="127.0.0.1"):
        scheduler = SFAPDRD2HScheduler(vc, True, cache)
    scheduler._submit_metaserver_request = Mock()
    requests, messages = {}, {}

    def allocate(choice):
        # Preserve the actual parent-choice suffix when EngineCore adds its ID.
        request_id = f"cmpl-real-{choice}-12345678"
        request = SimpleNamespace(
            request_id=request_id,
            prompt_token_ids=list(range(8)),
            num_computed_tokens=0,
            kv_transfer_params={"do_remote_prefill": True, "metaserver": "http://unused"},
        )
        blocks = [2 * choice, 2 * choice + 1]
        scheduler.update_state_after_alloc(request, SimpleNamespace(get_block_ids=lambda: (blocks,)), 8)
        message = scheduler._submit_metaserver_request.call_args.kwargs["message"]
        assert message["request_id"] == f"cmpl-real-{choice}"
        assert message["remote_tp_size"] == tp
        return request, message

    try:
        for choice in reversed(range(batch)):
            requests[choice], messages[choice] = allocate(choice)
        generations = {choice: row["kvio_generation"] for choice, row in messages.items()}
        assert len(set(generations.values())) == batch
        received = scheduler.build_connector_meta(SimpleNamespace(finished_req_ids=set()))
        assert {row.req_id for row in received.requests} == {request.request_id for request in requests.values()}
        for choice, request in requests.items():
            row = next(row for row in received.requests if row.req_id == request.request_id)
            assert row.kvio_generation == generations[choice]
            assert row.main_block_ids == row.indexer_block_ids == [2 * choice, 2 * choice + 1]
            producer = SfaPDProducerMetadata()
            producer.add_new_req(request.request_id, [[2 * choice, 2 * choice + 1]], messages[choice], prompt_len=8)
            assert producer.requests[request.request_id].kvio_generation == generations[choice]
        retired = requests[1]
        scheduler.request_finished_all_groups(retired, ([2, 3],))
        assert retired.request_id not in scheduler._kvio_allocations
        requests[1], replacement = allocate(1)
        assert replacement["kvio_generation"] not in generations.values()
        for choice in set(range(batch)) - {1}:
            assert scheduler._kvio_allocations[requests[choice].request_id][0] == generations[choice]
        meta = scheduler.build_connector_meta(SimpleNamespace(finished_req_ids={retired.request_id}))
        assert len(meta.requests) == 1
        assert meta.requests[0].kvio_generation == replacement["kvio_generation"]
        assert meta.finished_req_ids == {retired.request_id}
    finally:
        scheduler.shutdown()
