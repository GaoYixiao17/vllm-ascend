# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import snapshot_prefix
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.shared_prefix import SharedPrefixLayout


def test_prefix_recovery_and_private_tails(tmp_path, monkeypatch):
    tokens = list(range(128))
    digest = snapshot_prefix(tokens, {})[1]
    monkeypatch.setenv("KVIO_SHARED_PREFIX_DIGEST", digest)
    monkeypatch.setenv("KVIO_SHARED_PREFIX_TOKENS", "128")
    monkeypatch.setenv("KVIO_SHARED_TAIL_PAGES", "1")
    monkeypatch.setenv("KVIO_SHARED_RUN_ID", "test")
    params = {"do_remote_prefill": True, "snapshot_prefix_tokens": 128}
    assert snapshot_prefix(tokens + [1000], params) == (128, digest, True)
    with pytest.raises(ValueError, match="do not match"):
        snapshot_prefix(tokens[::-1] + [1000], params)
    pool = tmp_path / "endpoint.yaml"
    pool.write_text("peers: [{jetties: [{segs: [{remote_size: 4000000000}]}]}]")
    manager = SimpleNamespace(
        block_size=128,
        npu_pool_capacity=16,
        max_model_len=256,
        tp_size=1,
        sparse_kv_offload_config=SimpleNamespace(keep_device_kv_cache=False),
        offload_layer_names=["layer"],
        k_caches_cpu=[torch.empty(1, 128, device="meta")],
        v_caches_cpu=[torch.empty(0, device="meta")],
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(model="test")),
    )
    owners = [SharedPrefixLayout(manager, pool, i + 4, i, 4) for i in range(4)]
    assert [o.first for o in owners] == [2, 18, 34, 50]
    assert all(o.limit == o.first + 16 and o.pages == 66 for o in owners)
    for owner in owners:
        with pytest.raises(ValueError, match="exporter has"):
            owner.register(manager, [], 4000000001)
        owner.register(manager, [[0, 0, 66, 4]], 66 * 512)
    with pytest.raises(RuntimeError, match="Incomplete"), owners[0].snapshot(digest, 128):
        pass
    assert not owners[0].ready.exists()
    with owners[1].snapshot(digest, 128) as write:
        assert write and owners[1].snapshot_ids(0, 0, [7], torch.empty(128)) == [1]
        owners[1].written.add((0, 0))
    with owners[0].snapshot(digest, 128) as write:
        assert not write
