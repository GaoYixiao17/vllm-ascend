# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU process sharing, lifecycle and group-commit contracts for TP KVIO."""

import json
import os
import subprocess
import sys
from unittest.mock import MagicMock

import pytest
import torch

from tests.ut.distributed.kv_transfer.sparse_kv_offload.test_kvio_writeback import PAGE, POOLS, STRIDE, writeback_case
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_backend import KVIOBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_shared_store import KVIOSharedStore


def test_two_mappings_share_one_physical_segment_and_owner_waits_for_peers(tmp_path):
    path = tmp_path / "cold.kv"
    owner = KVIOSharedStore.create(path, 8193)
    peer = KVIOSharedStore.attach(path, 8193)
    owner.tensor[:8] = torch.arange(8, dtype=torch.uint8)
    torch.testing.assert_close(peer.tensor[:8], owner.tensor[:8])
    peer.tensor[3] = 91
    assert int(owner.tensor[3]) == 91
    for field in ("st_dev", "st_ino", "size"):
        assert owner.audit_identity[field] == peer.audit_identity[field]
    assert owner.device_address != peer.device_address
    with pytest.raises(RuntimeError, match="peers detach"):
        owner.close()
    assert not owner.closed
    peer.close()
    peer.close()
    owner.close()
    assert owner.closed and not path.exists()


def test_unlinked_segment_outlives_owner_until_last_peer_detaches(tmp_path):
    path = tmp_path / "cold.kv"
    owner = KVIOSharedStore.create(path, 4096)
    peer = KVIOSharedStore.attach(path, 4096)
    identity = owner.audit_identity
    owner.tensor.fill_(43)
    path.unlink()
    owner.close(unlink=False)
    assert owner.closed
    assert int(peer.tensor[100]) == 43
    assert peer.audit_identity["st_ino"] == identity["st_ino"]
    peer.tensor[100] = 19
    peer.close(unlink=False)
    assert peer.closed


def test_distinct_cpu_process_attaches_without_copying_segment(tmp_path):
    path = tmp_path / "cold.kv"
    owner = KVIOSharedStore.create(path, 8192)
    owner.tensor[:4] = torch.tensor([3, 5, 7, 11], dtype=torch.uint8)
    script = """
import json,sys
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.kvio_shared_store import KVIOSharedStore
store=KVIOSharedStore.attach(sys.argv[1],8192)
assert store.tensor[:4].tolist()==[3,5,7,11]
store.tensor[1]=97
print(json.dumps(store.audit_identity))
store.close()
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True, check=True)
    identity = json.loads(result.stdout.strip().splitlines()[-1])
    assert int(owner.tensor[1]) == 97
    assert identity["st_dev"] == owner.audit_identity["st_dev"]
    assert identity["st_ino"] == owner.audit_identity["st_ino"]
    owner.close()


@pytest.mark.parametrize("failure", ["size", "existing", "file-size", "zero"])
def test_shared_store_rejects_mismatches_without_damaging_owner(tmp_path, failure):
    path = tmp_path / "cold.kv"
    owner = KVIOSharedStore.create(path, 4096)
    if failure == "size":
        with pytest.raises(ValueError, match="header/size"):
            KVIOSharedStore.attach(path, 4097)
    elif failure == "existing":
        with pytest.raises(FileExistsError):
            KVIOSharedStore.create(path, 4096)
    elif failure == "file-size":
        with path.open("ab") as stream:
            stream.write(b"x")
        with pytest.raises(ValueError, match="file size"):
            KVIOSharedStore.attach(path, 4096)
    else:
        with pytest.raises(ValueError, match="positive"):
            KVIOSharedStore.attach(path, 0)
    owner.tensor[0] = 13
    assert int(owner.tensor[0]) == 13
    owner.close()


def test_mapping_registration_and_unregister_have_explicit_lifetime(tmp_path):
    mapping = MagicMock()
    mapping.register.side_effect = lambda address, size: address + 4096
    path = tmp_path / "cold.kv"
    store = KVIOSharedStore.create(path, 17, mapping=mapping)
    address, size = mapping.register.call_args.args
    assert address % 4096 == 0 and size == 4096
    assert store.device_address == address + 4096
    assert store.audit_identity["host_address"] == address
    mapping.unregister.assert_not_called()
    store.close()
    store.close()
    mapping.unregister.assert_called_once_with(address)


def test_failed_attachment_registration_does_not_leak_a_peer_lease(tmp_path):
    path = tmp_path / "cold.kv"
    owner = KVIOSharedStore.create(path, 4096)
    mapping = MagicMock()
    mapping.register.side_effect = RuntimeError("cannot register")
    with pytest.raises(RuntimeError, match="cannot register"):
        KVIOSharedStore.attach(path, 4096, mapping=mapping)
    owner.close()
    assert not path.exists()


def make_shared_backend(store, packed=False):
    original, names, keys, values, args = writeback_case(packed)
    host_keys, host_values = [], []
    offset = 0
    for name in names:
        for plane, destination in zip(original.remote_caches(name), (host_keys, host_values)):
            size = plane.numel() * plane.element_size()
            destination.append(
                store.tensor[offset : offset + size].view(plane.dtype).view(*plane.shape[:2], 1, plane.shape[-1])
            )
            offset += size
    backend = KVIOBackend(names, keys, values, host_keys, host_values, 2, shared_store=store)
    backend.configure_writeback(POOLS, PAGE)
    return backend, names, keys, values, args


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("failure_rank", [None, 0, 1])
def test_only_owner_puts_and_group_error_precedes_every_dirty_commit(tmp_path, packed, failure_rank):
    original, *_ = writeback_case(packed)
    path = tmp_path / "cold.kv"
    owner_store = KVIOSharedStore.create(path, original.remote_pool_bytes)
    peer_store = KVIOSharedStore.attach(path, original.remote_pool_bytes)
    backends = [make_shared_backend(store, packed) for store in (owner_store, peer_store)]
    dirty_before = [item[4][2].clone() for item in backends]
    for rank, (backend, names, keys, values, args) in enumerate(backends):
        assert backend.remote_pool.data_ptr() == backend.shared_store.tensor.data_ptr()
        assert backend.remote_caches(names[0])[0].device.type == "cpu"
        if rank:
            for plane in (*keys, *values):
                plane.fill_(99)
        backend.submit_writeback(*args, write=rank == 0)
        torch.testing.assert_close(args[2], dirty_before[rank])
    # A follower's distinct resident payload must never overwrite the owner.
    owner_backend, names, owner_keys, owner_values, owner_args = backends[0]
    for layer, name in enumerate(names):
        for local, remote in zip((owner_keys[layer], owner_values[layer]), owner_backend.remote_caches(name)):
            expected = torch.zeros_like(remote)
            for pool, parity in ((0, 0), (0, 1), (1, 0)):
                start = pool * STRIDE + STRIDE - 3 * PAGE + parity * 2 * PAGE
                expected[owner_args[4][pool, parity], :, 0] = local[start : start + PAGE]
            torch.testing.assert_close(remote, expected, rtol=0, atol=0)
    if failure_rank is not None:
        backends[failure_rank][4][0][0, 0, 0, 0] += 5
    for backend, _, _, _, args in backends:
        backend.validate_writeback(args[0], args[1], args[2], args[4])
    group_error = min(item[0].error_code() for item in backends)
    for rank, (backend, _, _, _, args) in enumerate(backends):
        backend.publish_group_error(group_error)
        backend.finalize_writeback(args[2], record_io=rank == 0)
        if failure_rank is not None:
            torch.testing.assert_close(args[2], dirty_before[rank])
            with pytest.raises(RuntimeError, match="poisoned"):
                backend.check_step()
        else:
            assert int(args[2].sum()) < int(dirty_before[rank].sum())
            backend.check_step()
    assert backends[1][0].stats["put_descriptors"] == backends[1][0].stats["put_calls"] == 0
    assert backends[0][0].stats["put_descriptors"] == (0 if failure_rank is not None else 3 * 2 * (1 if packed else 2))
    assert os.stat(path).st_ino == owner_store.audit_identity["st_ino"]
    peer_store.close()
    owner_store.close()


def test_backend_close_is_idempotent_and_prevents_use_after_unmap(tmp_path):
    original, *_ = writeback_case()
    path = tmp_path / "cold.kv"
    owner_store = KVIOSharedStore.create(path, original.remote_pool_bytes)
    peer_store = KVIOSharedStore.attach(path, original.remote_pool_bytes)
    owner, names, _, _, args = make_shared_backend(owner_store)
    peer, *_ = make_shared_backend(peer_store)
    with pytest.raises(RuntimeError, match="peers detach"):
        owner.close()
    assert owner.remote_pool.data_ptr() == owner_store.tensor.data_ptr()
    assert not owner_store.closed
    peer.close()
    owner.close()
    owner.close()
    assert not path.exists() and owner_store.closed and peer_store.closed
    with pytest.raises(RuntimeError, match="backend is closed"):
        owner.remote_caches(names[0])
    with pytest.raises(RuntimeError, match="backend is closed"):
        owner.submit_writeback(*args)
    with pytest.raises(RuntimeError, match="primitive is closed"):
        owner.primitive.transfer()


def test_unregister_failure_keeps_store_alive_for_explicit_retry(tmp_path):
    path = tmp_path / "cold.kv"
    mapping = MagicMock()
    mapping.register.side_effect = lambda address, size: address
    store = KVIOSharedStore.create(path, 4096, mapping=mapping)
    mapping.unregister.side_effect = RuntimeError("unregister failed")
    with pytest.raises(RuntimeError, match="unregister failed"):
        store.close()
    assert not store.closed and path.exists()
    store.tensor[0] = 21
    assert int(store.tensor[0]) == 21
    mapping.unregister.side_effect = None
    store.close()
    assert store.closed and not path.exists()


def test_default_hbm_mock_backend_also_exposes_explicit_close():
    backend, names, *_ = writeback_case()
    backend.close()
    backend.close()
    with pytest.raises(RuntimeError, match="backend is closed"):
        backend.host_metadata(names[0])
