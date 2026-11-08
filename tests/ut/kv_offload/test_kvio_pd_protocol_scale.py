# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Wire identity bounds for symmetric TP1/2/4/8 KVIO groups."""

import pytest

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_protocol import (
    VERSION,
    ProtocolError,
    decode_header,
    encode_header,
    make_reply,
    validate_header,
    validate_reply,
)


def header(**identity):
    return {
        "version": VERSION,
        "session": "session",
        "request_id": "request",
        "generation": "generation",
        "layer": "layer",
        "component": "key",
        "seq": 0,
        **identity,
    }


@pytest.mark.parametrize("size,rank", [(size, rank) for size in (1, 2, 4, 8) for rank in range(size)])
def test_each_supported_rank_roundtrips_its_exact_identity(size, rank):
    request = decode_header(encode_header(header(tp_size=size, tp_rank=rank)))
    validate_header(request)
    reply = make_reply(request, result={"received_bytes": 3})
    validate_reply(request, decode_header(encode_header(reply)))
    assert reply["tp_size"] == size and reply["tp_rank"] == rank
    wrong = {**reply, "tp_rank": (rank + 1) % size}
    if size > 1:
        with pytest.raises(ProtocolError, match="TP rank identity"):
            validate_reply(request, wrong)


@pytest.mark.parametrize("size", [0, 3, 5, 6, 7, 16, True, 4.0, "4", None])
def test_wire_rejects_unsupported_or_noninteger_group_sizes(size):
    with pytest.raises(ProtocolError, match="TP identity"):
        validate_header(header(tp_size=size, tp_rank=0))


@pytest.mark.parametrize("size", [1, 2, 4, 8])
@pytest.mark.parametrize("rank", [-1, True, 0.0, "0", None])
def test_wire_rejects_invalid_ranks_in_each_supported_group(size, rank):
    with pytest.raises(ProtocolError, match="TP identity"):
        validate_header(header(tp_size=size, tp_rank=rank))


@pytest.mark.parametrize("size", [1, 2, 4, 8])
def test_wire_requires_rank_and_size_together_and_rejects_rank_at_size(size):
    for identity in ({"tp_rank": 0}, {"tp_size": size}, {"tp_size": size, "tp_rank": size}):
        with pytest.raises(ProtocolError, match="TP identity"):
            validate_header(header(**identity))


def test_legacy_tp1_envelope_without_optional_identity_still_works():
    request = header()
    validate_header(request)
    validate_reply(request, make_reply(request))
