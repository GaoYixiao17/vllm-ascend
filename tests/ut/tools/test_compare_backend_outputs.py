# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload/compare_backend_outputs.py"


@pytest.fixture
def comparator():
    spec = importlib.util.spec_from_file_location("compare_backend_outputs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_run(path, local_bs=1, reverse=False):
    path.mkdir()
    (path / "summary.json").write_text(json.dumps({"status": "passed"}))
    for number in (1, 2, 3):
        for rank in range(16):
            for ordinal in range(local_bs):
                item = local_bs - 1 - ordinal if reverse else ordinal
                folder = path / f"bs{local_bs}-r{number}/item{rank * local_bs + item}"
                folder.mkdir(parents=True)
                record = {"rank": rank, "response": {"choices": [{"token_ids": [rank, ordinal, *range(510)]}]}}
                (folder / "result.json").write_text(json.dumps(record))
    return path


@pytest.mark.parametrize("local_bs", [1, 2])
def test_complete_sequence_multisets_match_independently_of_item_order(comparator, tmp_path, local_bs):
    baseline = make_run(tmp_path / "baseline", local_bs)
    candidate = make_run(tmp_path / "candidate", local_bs, reverse=True)
    result = comparator.compare(baseline, candidate, local_bs)
    assert result["status"] == "passed"
    assert result["complete_sequences_per_backend"] == 48 * local_bs
    assert result["baseline_signatures"] == result["candidate_signatures"]
    assert not result["first_differences_per_round_per_rank"]


def test_reports_exact_rank_round_and_first_token_difference(comparator, tmp_path):
    baseline = make_run(tmp_path / "baseline")
    candidate = make_run(tmp_path / "candidate")
    path = candidate / "bs1-r2/item7/result.json"
    record = json.loads(path.read_text())
    record["response"]["choices"][0]["token_ids"][15] = 999
    path.write_text(json.dumps(record))
    result = comparator.compare(baseline, candidate)
    assert result["status"] == "different" and not result["all_outputs_match"]
    assert result["first_differences_per_round_per_rank"] == {
        "2": {"7": [{"token_index": 15, "baseline_token": 13, "candidate_token": 999}]}
    }
    assert result["baseline_rounds_repeatable"] and not result["candidate_rounds_repeatable"]


@pytest.mark.parametrize(
    "failure", ["missing_rank", "duplicate_rank", "short_output", "invalid_token", "incomplete_run"]
)
def test_incomplete_or_invalid_evidence_never_passes(comparator, tmp_path, failure):
    baseline = make_run(tmp_path / "baseline")
    candidate = make_run(tmp_path / "candidate")
    path = candidate / "bs1-r3/item15/result.json"
    if failure == "missing_rank":
        path.unlink()
    elif failure == "incomplete_run":
        (candidate / "summary.json").write_text(json.dumps({"status": "started"}))
    else:
        record = json.loads(path.read_text())
        if failure == "duplicate_rank":
            record["rank"] = 0
        elif failure == "short_output":
            record["response"]["choices"][0]["token_ids"].pop()
        else:
            record["response"]["choices"][0]["token_ids"][0] = True
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        comparator.compare(baseline, candidate)


def test_cli_saves_machine_readable_failure(comparator, tmp_path, monkeypatch):
    output = tmp_path / "report/comparison.json"
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(tmp_path / "missing"), str(tmp_path), "--output", str(output)])
    assert comparator.main() == 1
    result = json.loads(output.read_text())
    assert result["status"] == "invalid" and result["error"]
