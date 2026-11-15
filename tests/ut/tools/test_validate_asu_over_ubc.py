# SPDX-License-Identifier: Apache-2.0
"""CPU route/oracle checks; no URMA, NPU or model acceptance is implied."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[3] / "benchmarks/npu_urma_minimal/validate_asu_over_ubc.py"
SPEC = importlib.util.spec_from_file_location("asu_over_ubc_validator", PATH)
VALIDATOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VALIDATOR)


def test_artifacts_must_be_complete_and_endpoint_replacement_changes_fingerprint(tmp_path):
    paths = {name: tmp_path / name for name in ("library", "kernel", "endpoint")}
    for name, path in paths.items():
        path.write_bytes(name.encode())
    args = SimpleNamespace(**paths)
    before = VALIDATOR.artifact_fingerprints(args)
    paths["endpoint"].write_bytes(b"")
    with pytest.raises(ValueError, match="Empty endpoint"):
        VALIDATOR.artifact_fingerprints(args)
    paths["endpoint"].write_bytes(b"new registration")
    after = VALIDATOR.artifact_fingerprints(args)
    assert before["endpoint"] != after["endpoint"]
    assert before["library"] == after["library"] and before["kernel"] == after["kernel"]


@pytest.mark.parametrize("seed", [3, 19, 41])
def test_scattered_tokens_cover_each_bound_block_and_sparse_destinations(seed):
    v = VALIDATOR
    routes = v.token_routes(seed)
    assert len(routes) == 8
    assert len({destination for _, _, destination in routes}) == 8
    assert {block for block, _, _ in routes} == set(v.SOURCE_BLOCKS)
    assert {0, v.LOCAL_BLOCKS * v.BLOCK_SIZE - 1}.issubset({destination for _, _, destination in routes})
    assert list(routes) != sorted(routes)
    actual = v.destination_oracle(seed)
    for spec in v.geometry("decoder"):
        for block, token, destination in routes:
            offset = spec["view_offset"] + spec["base_offset"] + destination * spec["token_bytes"]
            assert actual[spec["region_id"]][offset : offset + spec["token_bytes"]] == v.payload(
                spec["plane"], block, token, seed
            )


def test_producer_and_decoder_use_different_mrs_and_offsets():
    p, d = VALIDATOR.geometry("producer"), VALIDATOR.geometry("decoder")
    for source, target in zip(p, d):
        assert source["region_id"] != target["region_id"]
        assert source["base_offset"] != target["base_offset"]
        assert source["view_offset"] != target["view_offset"]
    assert len(set(VALIDATOR.slot_map().values())) == 2 * len(VALIDATOR.SOURCE_BLOCKS)


@pytest.mark.parametrize("role", ["producer", "decoder"])
def test_full_buffer_oracle_preserves_mr_prefix_and_suffix_guards(role):
    v = VALIDATOR
    actual = v.source_oracle(3)[0] if role == "producer" else v.destination_oracle(3)
    for spec in v.geometry(role):
        start = spec["view_offset"] + spec["base_offset"]
        end = start + v.LOCAL_BLOCKS * v.BLOCK_SIZE * spec["token_bytes"]
        assert actual[spec["region_id"]][:start] == bytes([v.SENTINEL]) * start
        assert actual[spec["region_id"]][end:] == bytes([v.SENTINEL]) * (len(actual[spec["region_id"]]) - end)


@pytest.mark.parametrize("corruption", ["prefix", "payload", "suffix", "unused_token"])
def test_oracle_detects_payload_and_untouched_memory_corruption(corruption):
    v = VALIDATOR
    expected = v.destination_oracle(3)
    actual = [bytearray(value) for value in expected]
    spec = v.geometry("decoder")[0]
    offset = spec["view_offset"] + spec["base_offset"]
    if corruption == "prefix":
        offset -= 1
    elif corruption == "suffix":
        offset += v.LOCAL_BLOCKS * v.BLOCK_SIZE * spec["token_bytes"]
    elif corruption == "unused_token":
        used = {destination for _, _, destination in v.token_routes(3)}
        unused = next(token for token in range(v.LOCAL_BLOCKS * v.BLOCK_SIZE) if token not in used)
        offset += unused * spec["token_bytes"]
    actual[spec["region_id"]][offset] ^= 1
    with pytest.raises(AssertionError, match="guard mismatch"):
        v.verify_buffers(actual, expected)


def test_reused_slots_change_payload_routes_and_whole_pool_crc():
    first, first_crc = VALIDATOR.source_oracle(3)
    second, second_crc = VALIDATOR.source_oracle(19)
    assert first != second and first_crc != second_crc
    assert VALIDATOR.token_routes(3) != VALIDATOR.token_routes(19)


@pytest.mark.parametrize(
    "state,expected",
    [
        ("success", False),
        ("no_work", False),
        ("failed_unknown_inflight", True),
        ("pending_device", True),
    ],
)
def test_unknown_completion_requires_quarantine_not_reuse(state, expected):
    assert VALIDATOR.requires_quarantine(SimpleNamespace(state=state)) is expected
    assert VALIDATOR.requires_quarantine(None) is False


@pytest.mark.parametrize("count", [0, 1, 8])
def test_dynamic_count_oracle_uses_prefix_of_dynamic_routes(count):
    v = VALIDATOR
    routes = v.token_routes(41)
    actual = v.destination_oracle(3, count, route_seed=41)
    for spec in v.geometry("decoder"):
        for index, (block, token, destination) in enumerate(routes):
            offset = spec["view_offset"] + spec["base_offset"] + destination * spec["token_bytes"]
            expected = (
                v.payload(spec["plane"], block, token, 3)
                if index < count
                else bytes([v.SENTINEL]) * spec["token_bytes"]
            )
            assert actual[spec["region_id"]][offset : offset + spec["token_bytes"]] == expected


def test_cli_defaults_require_graph_and_optional_error_quarantine_is_explicit():
    args = VALIDATOR.parser().parse_args(
        [
            "--endpoint",
            "/tmp/endpoint",
            "--library",
            "/tmp/library",
            "--kernel",
            "/tmp/kernel",
            "--server",
            "192.0.2.1",
            "--port",
            "19000",
            "--exclusive-pool",
            "--output",
            "/tmp/result.json",
        ]
    )
    assert args.exclusive_pool and not args.graph_error and args.seeds == [3, 19]
