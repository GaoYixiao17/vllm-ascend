# SPDX-License-Identifier: Apache-2.0
"""Pure CPU snapshot identity, byte geometry and P/D directory contracts."""

import copy
import importlib.util
import sys
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/distributed/kv_transfer/sparse_kv_offload/asu_layout.py"
SPEC = importlib.util.spec_from_file_location("asu_layout_contract", SOURCE)
ASU = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = ASU
SPEC.loader.exec_module(ASU)


def layout(**overrides):
    values = dict(
        version=1,
        block_size=4,
        capacity_slots=16,
        remote_block_stride=32,
        planes=(ASU.PlaneLayout(0, 0, 8, 0), ASU.PlaneLayout(0, 1, 2, 1), ASU.PlaneLayout(1, 0, 8, 2)),
    )
    return ASU.KVLayout(**(values | overrides))


def snapshot(**overrides):
    values = dict(
        version=1,
        namespace=7,
        model_id=11,
        generation=42,
        layout=layout(),
        slot_map={"0:0:81": 9, "0:1:81": 2, "0:0:19": 5, "0:1:19": 8, "1:0:81": 3},
    )
    return ASU.StorageSnapshot(**(values | overrides))


def directory(value=None):
    return ASU.DenseSlotDirectory(value or snapshot(), namespace=7, model_id=11, generation=42, num_blocks=8)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(version=0),
        dict(version=True),
        dict(block_size=0),
        dict(capacity_slots=0),
        dict(capacity_slots=2**31 + 1),
        dict(remote_block_stride=31),
        dict(remote_block_stride=2**63 - 1),
        dict(planes=()),
        dict(planes=(ASU.PlaneLayout(0, 1, 8),)),
        dict(planes=(ASU.PlaneLayout(0, 0, 8), ASU.PlaneLayout(0, 0, 8))),
    ],
)
def test_layout_rejects_invalid_version_geometry_and_duplicate_planes(overrides):
    with pytest.raises(ValueError):
        layout(**overrides)


@pytest.mark.parametrize(
    "overrides",
    [dict(layer_id=-1), dict(plane=2), dict(plane=True), dict(token_bytes=0), dict(region_id=-1), dict(base_offset=-1)],
)
def test_plane_rejects_invalid_geometry(overrides):
    with pytest.raises(ValueError):
        ASU.PlaneLayout(**(dict(layer_id=0, plane=0, token_bytes=8) | overrides))


def test_regions_check_capacity_offsets_overlap_and_duplicate_registration():
    value = layout()
    value.validate_regions((ASU.RegionBinding(0, 256), ASU.RegionBinding(1, 64), ASU.RegionBinding(2, 256)), 8)
    for regions in (
        (ASU.RegionBinding(0, 255), ASU.RegionBinding(1, 64), ASU.RegionBinding(2, 256)),
        (ASU.RegionBinding(0, 256),),
        (ASU.RegionBinding(0, 256), ASU.RegionBinding(0, 256)),
    ):
        with pytest.raises(ValueError):
            value.validate_regions(regions, 8)
    shared = layout(planes=(ASU.PlaneLayout(0, 0, 8), ASU.PlaneLayout(0, 1, 2, base_offset=256)))
    shared.validate_regions((ASU.RegionBinding(0, 320),), 8)
    overlap = layout(planes=(ASU.PlaneLayout(0, 0, 8), ASU.PlaneLayout(0, 1, 2, base_offset=255)))
    with pytest.raises(ValueError, match="overlap"):
        overlap.validate_regions((ASU.RegionBinding(0, 320),), 8)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(version=2),
        dict(namespace=""),
        dict(namespace="7"),
        dict(namespace=True),
        dict(model_id=True),
        dict(generation=-1),
        dict(slot_map={}),
        dict(slot_map={"0:0:81": 16}),
        dict(slot_map={"0:0:81": True}),
        dict(slot_map={"0:0:81": 1, "0:1:81": 1}),
        dict(slot_map={"0:2:81": 1}),
        dict(slot_map={"9:0:81": 1}),
        dict(slot_map={"00:0:81": 1}),
        dict(slot_map={"0:0:-1": 1}),
        dict(slot_map={"0:0:1:9": 1}),
    ],
)
def test_snapshot_rejects_bad_identity_missing_map_and_aliasing(overrides):
    with pytest.raises(ValueError):
        snapshot(**overrides)


def test_snapshot_copies_input_and_is_immutable():
    slots = {"0:0:81": 2}
    value = snapshot(slot_map=slots)
    slots["0:0:81"] = 3
    assert value.slot_map["0:0:81"] == 2
    with pytest.raises(TypeError):
        value.slot_map["0:0:81"] = 4


def test_manifest_round_trip_and_identity_validation():
    original = snapshot()
    restored = ASU.StorageSnapshot.from_manifest(original.to_manifest())
    assert restored.layout.storage_compatible_with(original.layout)
    assert dict(restored.slot_map) == dict(original.slot_map)
    assert ASU.StorageSnapshot.from_manifest(original.to_manifest(), layout=original.layout) == original
    for changes in (dict(namespace=8), dict(model_id=12), dict(generation=43)):
        with pytest.raises(ValueError, match="mismatch"):
            original.verify_identity(**(dict(namespace=7, model_id=11, generation=42) | changes))
    with pytest.raises(ValueError, match="layout mismatch"):
        ASU.StorageSnapshot.from_manifest(original.to_manifest(), layout=layout(block_size=2))
    with pytest.raises(ValueError, match="version"):
        ASU.StorageSnapshot.from_manifest(original.to_manifest() | dict(version=2), allow_legacy=True)


def test_legacy_requires_optin_and_explicit_generation_never_infers_zero():
    slots = {"0:0:81": 2}
    with pytest.raises(ValueError, match="allow_legacy"):
        ASU.StorageSnapshot.from_manifest(slots)
    for missing in ("layout", "namespace", "model_id", "generation"):
        args = dict(layout=layout(), namespace=7, model_id=11, generation=42)
        del args[missing]
        with pytest.raises(ValueError, match="explicit"):
            ASU.StorageSnapshot.from_manifest(slots, allow_legacy=True, **args)
    value = ASU.StorageSnapshot.from_manifest(
        slots, allow_legacy=True, layout=layout(), namespace=7, model_id=11, generation=0
    )
    assert value.legacy and value.generation == 0
    with pytest.raises(ValueError, match="stride mismatch"):
        ASU.StorageSnapshot.from_manifest(
            dict(slot_map=slots, remote_block_stride=33),
            allow_legacy=True,
            layout=layout(),
            namespace=7,
            model_id=11,
            generation=42,
        )


def test_disjoint_pd_block_mapping_both_planes_and_key_only():
    value = directory()
    assert value.bind_blocks(0, [81, 19], [6, 1]) == ((9, 2), (5, 8))
    assert value.rows(0, [1, 6]) == ((5, 8), (9, 2))
    assert value.bind_blocks(1, [81], [6]) == ((3, -1),)
    with pytest.raises(ValueError, match="unbound"):
        value.rows(0, [2])


@pytest.mark.parametrize(
    "sources,destinations",
    [
        ([81, 19], [1, 1]),
        ([81, 81], [1, 2]),
        ([81], [8]),
        ([81], [-1]),
        ([81], [True]),
        ([-1], [1]),
        ([81], []),
        ([81, 99], [1, 2]),
    ],
)
def test_failed_bind_is_atomic(sources, destinations):
    value = directory()
    value.bind_blocks(0, [19], [7])
    revision = value.revision
    with pytest.raises(ValueError):
        value.bind_blocks(0, sources, destinations)
    assert value.revision == revision and value.rows(0, [7]) == ((5, 8),)
    with pytest.raises(ValueError, match="unbound"):
        value.rows(0, [1])


def test_missing_value_plane_rejects_whole_plan():
    value = snapshot(slot_map={"0:0:81": 2})
    with pytest.raises(ValueError, match="Missing dense slot"):
        directory(value).bind_blocks(0, [81], [1])


def test_release_invalidates_all_layers_then_explicit_rebind_and_retire():
    value = directory()
    value.bind_blocks(0, [81], [1])
    value.bind_blocks(1, [81], [1])
    with pytest.raises(ValueError, match="Release"):
        value.bind_blocks(0, [19], [1])
    value.release([1])
    for layer in (0, 1):
        with pytest.raises(ValueError, match="released"):
            value.rows(layer, [1])
    assert value.bind_blocks(0, [19], [1]) == ((5, 8),)
    value.invalidate()
    for operation in (lambda: value.rows(0, [1]), lambda: value.bind_blocks(0, [81], [1]), lambda: value.release([1])):
        with pytest.raises(RuntimeError, match="invalidated"):
            operation()


def test_old_snapshot_generation_rejected_on_new_directory():
    with pytest.raises(ValueError, match="generation mismatch"):
        ASU.DenseSlotDirectory(snapshot(), namespace=7, model_id=11, generation=43, num_blocks=8)


def test_directory_candidate_copy_shares_only_immutable_snapshot():
    original = directory()
    original.bind_blocks(0, [81], [1])
    candidate = copy.deepcopy(original)
    assert candidate.snapshot is original.snapshot
    candidate.release([1])
    candidate.bind_blocks(0, [19], [1])
    assert original.rows(0, [1]) == ((9, 2),)
    assert candidate.rows(0, [1]) == ((5, 8),)
    assert original.revision != candidate.revision
    candidate.invalidate()
    assert original.rows(0, [1]) == ((9, 2),)


def test_pd_placement_is_local_and_snapshot_contains_only_remote_geometry():
    producer = layout()
    consumer = layout(
        planes=(ASU.PlaneLayout(0, 0, 8, 5, 32), ASU.PlaneLayout(0, 1, 2, 5, 512), ASU.PlaneLayout(1, 0, 8, 6, 256))
    )
    assert producer != consumer
    assert producer.storage_compatible_with(consumer)
    assert producer.storage_signature == consumer.storage_signature
    value = snapshot(layout=producer).to_manifest()
    assert all("region_id" not in item and "base_offset" not in item for item in value["layout"]["planes"])
    restored = ASU.StorageSnapshot.from_manifest(value, layout=consumer, namespace=7, model_id=11, generation=42)
    assert restored.layout == consumer
    assert directory(restored).bind_blocks(0, [81, 19], [6, 1]) == ((9, 2), (5, 8))
    for invalid in (
        layout(block_size=2),
        layout(capacity_slots=15),
        layout(remote_block_stride=64),
        layout(planes=(ASU.PlaneLayout(0, 0, 4),)),
    ):
        assert not producer.storage_compatible_with(invalid)


@pytest.mark.parametrize("method", ["fork", "copy"])
def test_transaction_fork_changes_and_invalidation_are_independent(method):
    original = directory()
    original.bind_blocks(0, [81], [1])
    candidate = getattr(original, method)()
    assert candidate.snapshot is original.snapshot
    assert candidate.revision == original.revision
    assert candidate.rows(0, [1]) == original.rows(0, [1])
    candidate.release([1])
    candidate.bind_blocks(0, [19], [1])
    assert original.rows(0, [1]) == ((9, 2),)
    assert candidate.rows(0, [1]) == ((5, 8),)
    original.invalidate()
    assert candidate.rows(0, [1]) == ((5, 8),)
    retired = getattr(original, method)()
    assert retired.revision == original.revision
    with pytest.raises(RuntimeError, match="invalidated"):
        retired.rows(0, [1])
    candidate.invalidate()
    with pytest.raises(RuntimeError, match="invalidated"):
        candidate.rows(0, [1])
