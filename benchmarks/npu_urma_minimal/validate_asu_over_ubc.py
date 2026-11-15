#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Validate the independent ASU backend over real UBC, using a dedicated Host pool.

TCP only clears/checks the pool; payload PUT/GET uses the NPU native transport.
This checks Eager and actual Graph correctness, not ASU object-service support.
Never point this script at a model's active pool: CLEAR overwrites the whole pool.
Unexpected unknown-inflight failures quarantine the process and all resources;
the script deliberately waits for an independently proved operator drain.
"""

import argparse
import hashlib
import json
import random
import time
import zlib
from pathlib import Path

WIDTHS = (576, 64)
BLOCK_SIZE = 4
LOCAL_BLOCKS = 8
CAPACITY_SLOTS = 32
REMOTE_STRIDE = 4096
REMOTE_BASE = 4096
REMOTE_BYTES = 32 << 20
GUARD = 64
SENTINEL = 0xA5
LAYER = 17
SOURCE_BLOCKS = (1, 3, 4, 6)
DECODE_BLOCKS = (5, 1, 7, 2)
MODEL_ID = 41
NAMESPACE = 17
GENERATION = 7


def geometry(role):
    if role not in ("producer", "decoder"):
        raise ValueError("Unknown validation role")
    regions = (1, 0) if role == "producer" else (0, 1)
    bases = (64, 128) if role == "producer" else (128, 64)
    views = (32, 96) if role == "producer" else (64, 32)
    return tuple(
        dict(
            plane=plane,
            region_id=regions[plane],
            base_offset=bases[plane],
            view_offset=views[plane],
            token_bytes=width,
            region_bytes=bases[plane] + LOCAL_BLOCKS * BLOCK_SIZE * width + GUARD,
        )
        for plane, width in enumerate(WIDTHS)
    )


def slot_map():
    return {
        f"{LAYER}:{plane}:{block}": 2 + index * 5 + plane
        for plane in range(2)
        for index, block in enumerate(SOURCE_BLOCKS)
    }


def payload(plane, block, token, seed):
    return bytes(
        (index * 17 + plane * 71 + block * 23 + token * 29 + seed * 31) % 251 for index in range(WIDTHS[plane])
    )


def blank_buffers(role):
    result = [None, None]
    for plane in geometry(role):
        result[plane["region_id"]] = bytearray([SENTINEL]) * (plane["view_offset"] + plane["region_bytes"] + GUARD)
    return result


def source_oracle(seed):
    local = blank_buffers("producer")
    remote = bytearray([SENTINEL]) * REMOTE_BYTES
    slots = slot_map()
    for spec in geometry("producer"):
        plane, width = spec["plane"], spec["token_bytes"]
        for block in SOURCE_BLOCKS:
            slot = slots[f"{LAYER}:{plane}:{block}"]
            for token in range(BLOCK_SIZE):
                value = payload(plane, block, token, seed)
                offset = spec["view_offset"] + spec["base_offset"] + (block * BLOCK_SIZE + token) * width
                local[spec["region_id"]][offset : offset + width] = value
                address = REMOTE_BASE + slot * REMOTE_STRIDE + token * width
                remote[address : address + width] = value
    return local, zlib.crc32(remote)


def token_routes(seed):
    """Two tokens from each source block, scattered into distinct local tokens."""
    rng = random.Random(seed)
    tokens = [(block, token) for block in SOURCE_BLOCKS for token in rng.sample(range(BLOCK_SIZE), 2)]
    rng.shuffle(tokens)
    destinations = [0, LOCAL_BLOCKS * BLOCK_SIZE - 1, *rng.sample(range(1, LOCAL_BLOCKS * BLOCK_SIZE - 1), 6)]
    rng.shuffle(destinations)
    return tuple((block, token, local) for (block, token), local in zip(tokens, destinations))


def destination_oracle(seed, count=None, *, route_seed=None):
    local = blank_buffers("decoder")
    routes = token_routes(seed if route_seed is None else route_seed)
    if count is not None:
        if type(count) is not int or not 0 <= count <= len(routes):
            raise ValueError("Invalid active route count")
        routes = routes[:count]
    for spec in geometry("decoder"):
        for block, token, destination in routes:
            value = payload(spec["plane"], block, token, seed)
            offset = spec["view_offset"] + spec["base_offset"] + destination * spec["token_bytes"]
            local[spec["region_id"]][offset : offset + len(value)] = value
    return local


def verify_buffers(actual, expected):
    if len(actual) != len(expected) or any(bytes(a) != bytes(b) for a, b in zip(actual, expected)):
        raise AssertionError("ASU-over-UBC payload, untouched token, or guard mismatch")


def requires_quarantine(completion):
    return completion is not None and completion.state in ("failed_unknown_inflight", "pending_device")


def artifact_fingerprints(args):
    result = {}
    for name in ("library", "kernel", "endpoint"):
        data = Path(getattr(args, name)).read_bytes()
        if not data:
            raise ValueError(f"Empty {name}; publish complete artifacts before starting validation")
        result[name] = hashlib.sha256(data).hexdigest()
    return result


def run(args):
    fingerprints = artifact_fingerprints(args)
    import torch
    import torch_npu  # noqa: F401
    from native_validation import Peer, config

    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.asu_layout import KVLayout, PlaneLayout, StorageSnapshot
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.asu_runtime import AsuDescriptors, CompletionState
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.ubc_runtime import UbcRuntimeAdapter
    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.urma_backend import UrmaKVBackend

    torch.npu.set_device(args.device)
    evidence = dict(
        status="RUNNING",
        transport="ASU_backend_over_UBC",
        graph_execution_required=True,
        urma_device=args.urma_device,
        logical_device=args.device,
        asu_object_service=False,
        seeds=args.seeds,
        records=[],
        artifact_sha256=fingerprints,
        pending=["real_ASU_object_service", "network_disconnect_and_unknown_late_DMA"],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    peer, backend, retained = None, None, []

    def outstanding():
        return any(
            requires_quarantine(item[0].last_completion) or item[0]._submission_error is not None for item in retained
        )

    def save():
        args.output.write_text(json.dumps(evidence, indent=2) + "\n")

    def initialize(role, contents):
        backing = [torch.tensor(list(value), dtype=torch.uint8, device="npu") for value in contents]
        regions = [None, None]
        for spec in geometry(role):
            index = spec["region_id"]
            regions[index] = backing[index].narrow(0, spec["view_offset"], spec["region_bytes"])
        layout = KVLayout(
            1,
            BLOCK_SIZE,
            CAPACITY_SLOTS,
            REMOTE_STRIDE,
            tuple(
                PlaneLayout(LAYER, spec["plane"], spec["token_bytes"], spec["region_id"], spec["base_offset"])
                for spec in geometry(role)
            ),
        )
        result = UrmaKVBackend(UbcRuntimeAdapter(MODEL_ID, NAMESPACE))
        result.initialize(
            layout,
            tuple(regions),
            dict(native_config=config(args), max_io=32, remote_base_offset=REMOTE_BASE, num_blocks=LOCAL_BLOCKS),
        )
        retained.append((result, backing, regions))
        return result, backing, layout

    def close_context():
        nonlocal backend
        backend.close()
        retained[:] = [item for item in retained if item[0] is not backend]
        backend = None

    def descriptors(plane, rows, *, zero=False):
        bound = next(p for p in backend.binding.planes if (p.layer_id, p.plane) == (LAYER, plane))
        return AsuDescriptors(
            *[
                torch.tensor(values, dtype=torch.int64, device=backend.binding.device)
                for values in (
                    [0 if zero else len(rows), 0],
                    [bound.mr_id] * len(rows),
                    [r[0] for r in rows],
                    [bound.base_offset + r[1] for r in rows],
                    [r[2] for r in rows],
                    [r[3] for r in rows],
                )
            ]
        )

    def complete(completion):
        if completion.state == CompletionState.PENDING_DEVICE:
            completion = backend.check_completion(completion)
        if requires_quarantine(completion):
            evidence["completion_error"] = repr(completion.error)
            raise RuntimeError(f"Unknown in-flight transport ownership: {completion.error}") from completion.error
        completion.wait_on()
        if completion.state not in (CompletionState.SUCCESS, CompletionState.NO_WORK):
            raise RuntimeError("Unexpected completion state")
        return completion

    def replay(lease):
        results = backend.replay(lease)
        assert results and all(c.state == CompletionState.PENDING_DEVICE for c in results)
        return [complete(c) for c in results]

    def readback(backing):
        return [target.cpu().numpy().tobytes() for target in backing]

    def verify_crc(crc):
        assert peer.command("CRC") == f"CRC {crc:08x}", "Whole Host pool payload or guard mismatch"

    def record(seed, operation, **fields):
        evidence["records"].append(dict(seed=seed, operation=operation, status="PASS", **fields))
        save()

    save()
    try:
        peer = Peer(args)
        for seed in args.seeds:
            peer.command("CLEAR 1 0")
            expected_source, crc = source_oracle(seed)
            backend, backing, layout = initialize("producer", expected_source)
            snapshot = StorageSnapshot(1, NAMESPACE, MODEL_ID, GENERATION, layout, slot_map())
            backend.import_snapshot(snapshot, namespace=NAMESPACE, model_id=MODEL_ID, generation=GENERATION)
            backend.bind_blocks(LAYER, SOURCE_BLOCKS, SOURCE_BLOCKS)
            puts = []
            for plane, width in enumerate(WIDTHS):
                rows = [
                    (slot_map()[f"{LAYER}:{plane}:{block}"], block * BLOCK_SIZE * width, 0, BLOCK_SIZE * width)
                    for block in SOURCE_BLOCKS
                ]
                prepared = backend.prepare_batch(LAYER, plane, SOURCE_BLOCKS, descriptors(plane, rows), direction="put")
                puts.append(prepared)
                # Explicit same-path warmup, not evidence of Graph execution.
                evidence["phase"] = f"put_warmup_seed_{seed}_plane_{plane}"
                complete(backend.submit_batch(prepared, "put"))
            verify_buffers(readback(backing), expected_source)
            verify_crc(crc)
            evidence["phase"] = f"put_capture_seed_{seed}"
            put_graph = backend.capture_graph(puts)
            peer.command("CLEAR 1 0")
            evidence["phase"] = f"put_replay_seed_{seed}"
            replay(put_graph)
            verify_buffers(readback(backing), expected_source)
            verify_crc(crc)
            record(seed, "actual_graph_two_plane_full_block_put")
            # Matching Eager run uses the same descriptors and native device staging.
            peer.command("CLEAR 1 0")
            for prepared in puts:
                complete(backend.submit_batch(prepared, "put"))
            verify_buffers(readback(backing), expected_source)
            verify_crc(crc)
            record(seed, "same_buffer_eager_two_plane_put")
            manifest = snapshot.to_manifest()
            put_graph.close()
            close_context()

            backend, backing, layout = initialize("decoder", blank_buffers("decoder"))
            snapshot = StorageSnapshot.from_manifest(manifest, layout=layout)
            backend.import_snapshot(snapshot, namespace=NAMESPACE, model_id=MODEL_ID, generation=GENERATION)
            backend.bind_blocks(LAYER, SOURCE_BLOCKS, DECODE_BLOCKS)
            gets = []
            for plane, width in enumerate(WIDTHS):
                rows = [
                    (slot_map()[f"{LAYER}:{plane}:{block}"], local * width, token * width, width)
                    for block, token, local in token_routes(seed)
                ]
                prepared = backend.prepare_batch(LAYER, plane, DECODE_BLOCKS, descriptors(plane, rows))
                gets.append(prepared)
                complete(backend.gather_tokens(prepared))
            verify_buffers(readback(backing), destination_oracle(seed))
            get_graph = backend.capture_graph(gets)
            for route_seed, count in ((seed, 0), (seed + 13, 1), (seed + 29, 8), (seed + 41, 0)):
                for target in backing:
                    target.fill_(SENTINEL)
                routes = token_routes(route_seed)
                for plane, width in enumerate(WIDTHS):
                    batch = gets[plane].descriptors
                    bound = next(p for p in backend.binding.planes if (p.layer_id, p.plane) == (LAYER, plane))
                    for target, values in (
                        (batch.storage_ids, [slot_map()[f"{LAYER}:{plane}:{block}"] for block, _, _ in routes]),
                        (batch.cache_offsets, [bound.base_offset + local * width for _, _, local in routes]),
                        (batch.storage_offsets, [token * width for _, token, _ in routes]),
                    ):
                        target.copy_(torch.tensor(values, dtype=torch.int64, device=target.device))
                    batch.io_nums[0] = count
                resolved = replay(get_graph)
                assert all(
                    c.state == (CompletionState.NO_WORK if count == 0 else CompletionState.SUCCESS) for c in resolved
                )
                expected_destination = destination_oracle(seed, count, route_seed=route_seed)
                verify_buffers(readback(backing), expected_destination)
                verify_crc(crc)
                record(
                    seed, "actual_graph_dynamic_count_and_routes_get", active_io_per_plane=count, route_seed=route_seed
                )
            for target in backing:
                target.fill_(SENTINEL)
            for prepared in gets:
                prepared.descriptors.io_nums[0] = 8
                complete(backend.gather_tokens(prepared))
            expected_destination = destination_oracle(seed, 8, route_seed=seed + 41)
            verify_buffers(readback(backing), expected_destination)
            verify_crc(crc)
            record(seed, "same_buffer_eager_scattered_get")
            zero = descriptors(0, [(2, 0, 0, WIDTHS[0])], zero=True)
            resolved = complete(backend.gather_tokens(backend.prepare_batch(LAYER, 0, [], zero)))
            assert resolved.state == CompletionState.NO_WORK
            verify_buffers(readback(backing), expected_destination)
            invalid = descriptors(0, [(2, LOCAL_BLOCKS * BLOCK_SIZE * WIDTHS[0], 0, WIDTHS[0])])
            try:
                backend.prepare_batch(LAYER, 0, DECODE_BLOCKS, invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid local bounds were not rejected before submission")
            verify_buffers(readback(backing), expected_destination)
            verify_crc(crc)
            record(seed, "zero_and_bounds_rejected_before_submission")
            get_graph.close()
            close_context()
        if args.graph_error:
            # Separate final context. A failed context must never reenter healthy tests.
            backend, backing, layout = initialize("decoder", blank_buffers("decoder"))
            snapshot = StorageSnapshot(1, NAMESPACE, MODEL_ID, GENERATION, layout, slot_map())
            backend.import_snapshot(snapshot, namespace=NAMESPACE, model_id=MODEL_ID, generation=GENERATION)
            backend.bind_blocks(LAYER, SOURCE_BLOCKS, DECODE_BLOCKS)
            batch = descriptors(0, [(2, 0, 0, WIDTHS[0])])
            prepared = backend.prepare_batch(LAYER, 0, DECODE_BLOCKS, batch)
            complete(backend.gather_tokens(prepared))
            lease = backend.capture_graph((prepared,))
            batch.storage_ids[0] = CAPACITY_SLOTS - 1  # In arena, outside this request's bitmap.
            before = readback(backing)
            resolved = backend.check_completion(backend.replay(lease)[0])
            assert requires_quarantine(resolved), "Invalid dynamic slot did not fail device validation"
            verify_buffers(readback(backing), before)
            verify_crc(crc)
            record(None, "isolated_graph_invalid_slot_rejected_without_payload_dma")
            raise RuntimeError("Expected failed Graph context quarantine; no speculative drain or reuse")
        if artifact_fingerprints(args) != fingerprints:
            raise RuntimeError("Validation artifacts changed during the run")
        evidence["status"] = "PASS_EAGER_AND_GRAPH_ASU_BACKEND_OVER_UBC"
        save()
        print(json.dumps(evidence), flush=True)
    except BaseException as error:
        evidence.update(status="FAILED", error=str(error))
        unknown = outstanding()
        if unknown:
            evidence["status"] = "QUARANTINED_UNKNOWN_INFLIGHT"
            save()
            print(json.dumps(evidence), flush=True)
            # No fake failure, network kill, reset, or optimistic resource release.
            while True:
                time.sleep(30)
        save()
        raise
    finally:
        if not outstanding():
            if backend is not None:
                backend.close()
            if peer is not None:
                peer.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "library", "kernel", "server"):
        result.add_argument("--" + name, required=True)
    result.add_argument("--port", type=int, required=True)
    result.add_argument("--device", type=int, default=0)
    result.add_argument("--urma-device", default="udmac0d1e2")
    result.add_argument("--aivs", type=int, default=2)
    result.add_argument("--window", type=int, default=16)
    result.add_argument("--seeds", nargs="+", type=int, default=[3, 19])
    result.add_argument(
        "--exclusive-pool", action="store_true", help="The Host pool is reserved for this destructive test"
    )
    result.add_argument(
        "--graph-error",
        action="store_true",
        help="Finally test an invalid Graph slot and retain its failed context in quarantine",
    )
    result.add_argument("--output", type=Path, required=True)
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    if not arguments.exclusive_pool:
        parser().error("--exclusive-pool is required: this test clears the whole dedicated Host pool")
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(arguments.device)
    # Registration, warmup, capture and replay must share this non-default
    # stream. torch_npu rejects capture on the default stream.
    with torch.npu.stream(torch.npu.Stream(device=arguments.device)):
        run(arguments)
