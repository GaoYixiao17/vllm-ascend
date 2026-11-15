# SPDX-License-Identifier: Apache-2.0
"""CPU data-layout/oracle regression, without importing the NPU runtime."""

import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[3] / "benchmarks/npu_urma_minimal/validate_scattered_io.py"
SPEC = importlib.util.spec_from_file_location("native_scattered_io", PATH)
SCATTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCATTER)


@pytest.mark.parametrize("seed", [3, 19, 41, 83, 101, 127])
def test_two_planes_have_nonoverlapping_sparse_token_routes(seed):
    rows = SCATTER.routes(seed)
    assert len(rows) == 2 * SCATTER.TOKENS
    for plane, width in enumerate(SCATTER.WIDTHS):
        routes = [row for row in rows if row[0] == plane]
        tokens = [row[1] for row in routes]
        slots = [row[2] for row in routes]
        assert sorted(tokens) == list(range(SCATTER.TOKENS))
        assert len(set(slots)) == SCATTER.TOKENS
        assert tokens != sorted(tokens) and slots != sorted(slots)
        assert max(slots) - min(slots) + 1 > len(slots)
        for _, _, slot, offset, remote, size in routes:
            assert size == width
            assert offset == slot * (width + 2 * SCATTER.GUARD) + SCATTER.GUARD
            assert remote + size < SCATTER.REMOTE_BYTES
    local, _ = SCATTER.oracle(seed)
    for plane, token, _, offset, _, width in rows:
        assert local[plane][offset : offset + width] == SCATTER.payload(plane, token, width, seed)
        assert local[plane][offset - SCATTER.GUARD : offset] == bytes([0xA5]) * SCATTER.GUARD
        assert local[plane][offset + width : offset + width + SCATTER.GUARD] == bytes([0xA5]) * SCATTER.GUARD


@pytest.mark.parametrize("plane", [0, 1])
@pytest.mark.parametrize("guard", [False, True])
def test_oracle_detects_payload_and_guard_corruption(plane, guard):
    expected, _ = SCATTER.oracle(3)
    actual = [bytearray(value) for value in expected]
    row = next(row for row in SCATTER.routes(3) if row[0] == plane)
    actual[plane][row[3] - 1 if guard else row[3]] ^= 1
    with pytest.raises(AssertionError, match="payload or guard"):
        SCATTER.verify_local(actual, expected)


def test_reuse_changes_payload_slot_mapping_and_remote_crc():
    first, first_crc = SCATTER.oracle(3)
    second, second_crc = SCATTER.oracle(19)
    assert SCATTER.routes(3) != SCATTER.routes(19)
    assert first_crc != second_crc
    with pytest.raises(AssertionError):
        SCATTER.verify_local(first, second)
    SCATTER.verify_local(second, second)
