# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Explicit acceptance-only readiness barrier for HTTP completion batches.

The ordinary online service never installs this observer. It holds completed
KV receives until all children are ready, allowing functional tests to exercise
an actual device batch independently of producer/decode throughput. It does
not fabricate completion or alter model inputs, computation or sampling.
"""

import json
import math
import time
from functools import wraps
from pathlib import Path

import regex as re
from online_pd_audit import install_runner_observer
from online_pd_batch import request_groups


class BatchAdmissionBarrier:
    def __init__(self, batch_size, timeout, *, clock=time.monotonic):
        if type(batch_size) is not int or batch_size not in (2, 4):
            raise ValueError("Admission barrier requires explicit batch size 2 or 4")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Admission timeout must be finite and positive")
        self.batch_size = batch_size
        self.timeout = timeout
        self.clock = clock
        self.pending = {}
        self.released = set()

    def poll(self, received, finished):
        if not isinstance(received, set) or not isinstance(finished, set):
            raise ValueError("Admission requires actual connector completion sets")
        if received.intersection(finished):
            raise RuntimeError("A newly received batch request was already finished or cancelled")
        now = self.clock()
        if any(finished.intersection(group["ids"].values()) for group in self.pending.values()):
            raise RuntimeError("A held batch request finished or was cancelled before admission")
        for identifier in sorted(received):
            if not isinstance(identifier, str) or len(identifier) <= 9:
                raise ValueError("Admission requires an internal completion child ID")
            external = identifier[:-9]  # Same EngineCore suffix contract as the connector.
            match = re.fullmatch(r"(cmpl-.+)-(0|[1-9][0-9]*)", external)
            if match is None or not 0 <= int(match[2]) < self.batch_size:
                raise ValueError("Completion child does not match the explicit admission batch size")
            parent, child = match[1], int(match[2])
            if parent in self.released:
                raise RuntimeError("Connector repeated a previously released completion")
            group = self.pending.setdefault(parent, {"since": now, "ids": {}})
            previous = group["ids"].get(child)
            if previous is not None and previous != identifier:
                raise RuntimeError("Conflicting internal identities for one completion child")
            group["ids"][child] = identifier
        released, groups = set(), []
        for parent, group in list(self.pending.items()):
            if now - group["since"] > self.timeout:
                raise TimeoutError("Timed out waiting for every actual KV-ready completion child")
            if set(group["ids"]) == set(range(self.batch_size)):
                ids = [group["ids"][child] for child in range(self.batch_size)]
                released.update(ids)
                groups.append({"response_id": parent, "internal_request_ids": ids})
                self.released.add(parent)
                del self.pending[parent]
        return released, groups


def observe_connector(cls, destination, batch_size, timeout):
    original = cls.get_finished

    @wraps(original)
    def get_finished(self, finished_req_ids):
        sent, received = original(self, finished_req_ids)
        if not self.is_consumer:
            return sent, received
        barrier = getattr(self, "_benchmark_batch_admission", None)
        if barrier is None:
            barrier = BatchAdmissionBarrier(batch_size, timeout)
            self._benchmark_batch_admission = barrier
        released, groups = barrier.poll(received, finished_req_ids)
        if received or released:
            parallel = self.connector_worker.vllm_config.parallel_config
            dp, tp = parallel.data_parallel_rank, self.connector_worker.tp_rank
            record = {
                "observer": "connector_kv_ready_batch_admission",
                "acceptance_only": True,
                "batch_size": batch_size,
                "data_parallel_rank": dp,
                "tensor_parallel_rank": tp,
                "data_parallel_size": parallel.data_parallel_size,
                "tensor_parallel_size": parallel.tensor_parallel_size,
                "received_internal_ids": sorted(received),
                "released_internal_ids": sorted(released),
                "released_groups": groups,
            }
            with (destination / f"batch-admission-dp{dp}-tp{tp}.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        return sent, released

    cls.get_finished = get_finished


def install_batch_admission(directory, batch_size, timeout=600):
    """Opt in before runner construction, on both MemFabric and KVIO targets."""
    BatchAdmissionBarrier(batch_size, timeout)  # Reject invalid options before imports.
    destination = Path(directory)

    def observe(_runner):
        # Lazy import: the benchmark bootstrap executes before vLLM is loaded.
        from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.connector import SfaRemoteD2HConnector

        observe_connector(SfaRemoteD2HConnector, destination, batch_size, timeout)

    install_runner_observer(observe)


def admission_enabled(options):
    enabled = getattr(options, "batch_admission_barrier", False)
    if type(enabled) is not bool:
        raise ValueError("batch-admission-barrier must be an explicit boolean")
    return enabled


def validate_admission_scope(options, plan, topology):
    """Limit the artificial readiness rendezvous to complete local test batches."""
    if not admission_enabled(options):
        return
    if getattr(options, "cancel_probe", False):
        raise ValueError("Batch admission does not support the single-request cancel probe")
    size = plan["max_num_seqs"]
    if (
        size not in (2, 4)
        or plan["client_concurrency"] != 1
        or any(len(group) != size for group in request_groups(plan))
        or any(topology[f"{role}_data_parallel_size"] != 1 for role in ("prefill", "decode"))
    ):
        raise ValueError("Batch admission requires complete capacity-sized BS2/BS4 groups and DP1 per role")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _expected_groups(rounds, batch_size):
    expected = {}
    for record in rounds:
        parent, child = record.get("response_id"), record.get("choice_index")
        _require(
            isinstance(parent, str) and parent.startswith("cmpl-") and type(child) is int and 0 <= child < batch_size,
            "Admission evidence requires actual completion parents and exact child choices",
        )
        children = expected.setdefault(parent, set())
        _require(child not in children, "Repeated admission completion child")
        children.add(child)
    _require(
        expected and all(children == set(range(batch_size)) for children in expected.values()),
        "Admission evidence requires every exact child of every full batch",
    )
    return expected


def _validate_polls(rows, expected, topology, rank, batch_size):
    received, released, parents = set(), set(), set()
    _require(isinstance(rows, list) and rows, "Every rank requires actual admission polls")
    identity = {
        "data_parallel_rank": 0,
        "tensor_parallel_rank": rank,
        "data_parallel_size": 1,
        "tensor_parallel_size": topology["tensor_parallel_size"],
        "batch_size": batch_size,
    }
    for row in rows:
        _require(isinstance(row, dict), "Malformed admission poll")
        _require(
            row.get("acceptance_only") is True and row.get("observer") == "connector_kv_ready_batch_admission",
            "Wrong admission observer",
        )
        _require(
            all(type(row.get(key)) is int and row[key] == value for key, value in identity.items()),
            "Admission poll rank/topology/batch mismatch",
        )
        new, out = row.get("received_internal_ids"), row.get("released_internal_ids")
        _require(
            isinstance(new, list)
            and isinstance(out, list)
            and all(isinstance(identifier, str) and len(identifier) > 9 for identifier in new + out),
            "Malformed admission completion IDs",
        )
        _require(len(set(new)) == len(new) and len(set(out)) == len(out), "Duplicate admission completion IDs")
        _require(not received.intersection(new), "Repeated actual connector completion")
        received.update(new)
        groups = row.get("released_groups")
        _require(isinstance(groups, list), "Missing actual admission groups")
        group_ids = []
        for group in groups:
            _require(isinstance(group, dict), "Malformed admission group")
            parent, ids = group.get("response_id"), group.get("internal_request_ids")
            _require(
                isinstance(parent, str) and parent in expected and parent not in parents,
                "Unknown or repeated admission parent",
            )
            _require(
                isinstance(ids, list) and len(ids) == batch_size and all(isinstance(value, str) for value in ids),
                "Incomplete admission group",
            )
            _require(
                [value[:-9] for value in ids] == [f"{parent}-{child}" for child in range(batch_size)],
                "Wrong admission child identity or order",
            )
            group_ids.extend(ids)
            parents.add(parent)
        _require(len(group_ids) == len(set(group_ids)) and set(group_ids) == set(out), "Partial or extra child release")
        _require(
            set(out).issubset(received) and not released.intersection(out), "Unready or repeated admission release"
        )
        released.update(out)
    _require(
        parents == set(expected) and received == released and len(released) == len(expected) * batch_size,
        "Incomplete actual admission evidence",
    )


def validate_admission_evidence(evidence, rounds, topology, batch_size):
    """Revalidate every rank's true-ready/release history, including a baseline."""
    _require(
        isinstance(evidence, dict)
        and evidence.get("acceptance_only") is True
        and evidence.get("ordinary_service_scheduling") is False
        and type(evidence.get("batch_size")) is int
        and evidence["batch_size"] == batch_size,
        "Missing explicit acceptance-only batch admission evidence",
    )
    _require(
        batch_size in (2, 4) and all(topology[f"{role}_data_parallel_size"] == 1 for role in ("prefill", "decode")),
        "Admission evidence requires complete BS2/BS4 DP1 scope",
    )
    expected = _expected_groups(rounds, batch_size)
    _require(evidence.get("response_ids") == sorted(expected), "Admission response identity mismatch")
    ranks = evidence.get("decode")
    _require(
        isinstance(ranks, list) and len(ranks) == topology["tensor_parallel_size"],
        "Every Decode TP rank needs admission evidence",
    )
    seen = set()
    for record in ranks:
        _require(isinstance(record, dict), "Malformed admission rank evidence")
        rank = record.get("tensor_parallel_rank")
        _require(
            type(rank) is int
            and 0 <= rank < topology["tensor_parallel_size"]
            and rank not in seen
            and type(record.get("data_parallel_rank")) is int
            and record["data_parallel_rank"] == 0,
            "Duplicate or wrong admission rank",
        )
        seen.add(rank)
        _validate_polls(record.get("polls"), expected, topology, rank, batch_size)
    return evidence


def collect_batch_admission(options, directory, rounds, *, topology, plan):
    """Read only dedicated D audit logs; the existing device batch gate remains."""
    if not admission_enabled(options):
        return None
    validate_admission_scope(options, plan, topology)
    directory = Path(directory) / "decode"
    expected_paths = {
        directory / f"batch-admission-dp0-tp{rank}.jsonl" for rank in range(topology["tensor_parallel_size"])
    }
    _require(
        set(directory.glob("batch-admission-*.jsonl")) == expected_paths, "Missing or extra admission rank audit files"
    )
    evidence = {
        "acceptance_only": True,
        "ordinary_service_scheduling": False,
        "batch_size": plan["max_num_seqs"],
        "response_ids": sorted(_expected_groups(rounds, plan["max_num_seqs"])),
        "decode": [
            {
                "data_parallel_rank": 0,
                "tensor_parallel_rank": rank,
                "polls": [
                    json.loads(line)
                    for line in (directory / f"batch-admission-dp0-tp{rank}.jsonl").read_text().splitlines()
                    if line
                ],
            }
            for rank in range(topology["tensor_parallel_size"])
        ],
    }
    return validate_admission_evidence(evidence, rounds, topology, plan["max_num_seqs"])
