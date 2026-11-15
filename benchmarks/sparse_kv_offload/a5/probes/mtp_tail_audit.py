# SPDX-License-Identifier: Apache-2.0
"""Opt-in diagnostic hook; install before model Graph capture.

This changes execution timing and is NOT for performance measurement. Captured
operations sample device metadata into bounded device buffers. No CPU reads
are performed during writeback. Explicit dump_all() reads records only after
the diagnostic request finishes; normal worker exit is a fallback.
No extra device/CPU fence is inserted between tail production and block PUT.

Usage from the experiment's worker bootstrap (before importing model workers):
    import mtp_tail_audit
    mtp_tail_audit.install('/experiment/mtp-tail-audit')

Use a dedicated 160-token, BS=1 diagnostic round on every DP. Keep the baseline
run untouched. Each process writes its own JSONL file, identified by DP and PID.
"""

import atexit
import json
import os
import weakref
from pathlib import Path

_FIELDS = (
    ("layer", 1),
    ("phase", 1),
    ("seq_lens", 4),
    ("cumulative", 4),
    ("positions", 4),
    ("request_ids", 4),
    ("prolog_slots", 4),
    ("tags", 4),
    ("dirty", 4),
    ("valid_count", 4),
    ("errors", 1),
    ("origin", 1),
    ("confirmed", 1),
    ("host_blocks", 2),
)
_WORDS = sum(size for _, size in _FIELDS)
_CAPACITY = 64
_STEPS = 512
_DUMPS = []


def dump_all():
    """Call in each worker after the diagnostic request, never during capture."""
    for dump in _DUMPS:
        dump()


atexit.register(dump_all)


def install(directory):
    import torch

    from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
        SparseKVOffloadManager,
    )

    cls = SparseKVOffloadManager
    if getattr(cls, "_mtp_tail_audit_installed", False):
        return
    cls._mtp_tail_audit_installed = True
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    initialize, prepare, writeback = (
        cls._initialize_tail_pages,
        cls.prepare_npu_tail_pages,
        cls.writeback_completed_blocks,
    )

    def init(self, device):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Tail audit buffers must be initialized before Graph capture")
        initialize(self, device)
        self._tail_audit_events = torch.full((_CAPACITY, _WORDS), -1, dtype=torch.int64, device=device)
        self._tail_audit_cursor = torch.zeros(1, dtype=torch.int64, device=device)
        self._tail_audit_steps = 0
        self._tail_audit_selected = (0, self.mtp_layer_id)
        self._tail_audit_layer_ids = torch.arange(self.num_layers, dtype=torch.int64, device=device)
        self._tail_audit_phases = torch.tensor([0, 1], dtype=torch.int64, device=device)
        self._tail_audit_pad = torch.full((4,), -1, dtype=torch.int64, device=device)
        self._tail_audit_before_words = 3 * self.tail_tags.numel() + self.tail_errors.numel()
        self._tail_audit_after_words = self.tail_dirty.numel() + self.tail_errors.numel()
        words = 1 + _CAPACITY * _WORDS + self._tail_audit_before_words + self._tail_audit_after_words + 4
        self._tail_audit_history = torch.empty((_STEPS, words), dtype=torch.int64, device=device)
        self._tail_audit_dumped = 0
        manager_ref = weakref.ref(self)
        _DUMPS.append(lambda: dump(manager_ref()) if manager_ref() is not None else None)

    def vec(self, tensor, size):
        if tensor is None:
            return self._tail_audit_pad[:size]
        if tensor.device != self._tail_audit_events.device:
            raise ValueError("Tail audit metadata must already reside on the manager device")
        flat = tensor.reshape(-1)[:size].to(torch.int64)
        return torch.cat((flat, self._tail_audit_pad[: size - flat.numel()])) if flat.numel() < size else flat

    def pack(self, layer, metadata, phase):
        # Observe pool zero, matching the dedicated BS=1 request. Preserve actual
        # request IDs/slots so an unexpected pool route is visible in the trace.
        fields = (
            self._tail_audit_layer_ids[layer : layer + 1],
            self._tail_audit_phases[phase : phase + 1],
            vec(self, metadata.seq_lens, 4),
            vec(self, metadata.cum_query_lens, 4),
            vec(self, getattr(metadata, "positions", None), 4),
            vec(self, metadata.req_ids_tensor, 4),
            vec(self, getattr(metadata, "prolog_slot_mapping", None), 4),
            self.tail_tags[:, layer, 0].reshape(-1),
            self.tail_dirty[:, layer, 0].reshape(-1),
            self.tail_valid[:, layer, 0].sum(dim=-1).reshape(-1),
            self.tail_errors[layer, :1],
            self.tail_origin[:1],
            self.tail_confirmed[:1],
            self.tail_host_blocks[0],
        )
        return torch.cat([field.to(torch.int64) for field in fields]).reshape(1, _WORDS)

    def record(self, layer, metadata, phase):
        row = pack(self, layer, metadata, phase)
        index = self._tail_audit_cursor.clamp(max=_CAPACITY - 1)
        self._tail_audit_events.index_copy_(0, index, row)
        self._tail_audit_cursor.add_(1)

    def prepared(self, layer_name, metadata):
        result = prepare(self, layer_name, metadata)
        layer = self._get_offload_layer_id(layer_name)
        if layer in self._tail_audit_selected:
            record(self, layer, metadata, 0)
        return result

    def decode_row(values):
        result, offset = {}, 0
        for name, size in _FIELDS:
            result[name] = values[offset : offset + size]
            offset += size
        return result

    def completed(self, common, sampled):
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Tail audit step publication must remain outside model Graph capture")
        # Keep both state snapshots on device until the original implementation
        # has completed. Reading the before-state on CPU would change visibility.
        before = torch.cat(
            (
                self.tail_tags.flatten().to(torch.int64),
                self.tail_dirty.flatten().to(torch.int64),
                self.tail_valid.sum(dim=-1).flatten().to(torch.int64),
                self.tail_errors.flatten().to(torch.int64),
            )
        )
        if sampled.numel() > 4:
            raise ValueError("Tail audit is restricted to BS=1, MTP<=3 diagnostic requests")
        sampled_copy = vec(self, sampled, 4).clone()
        result = writeback(self, common, sampled)
        after = torch.cat((self.tail_dirty.flatten().to(torch.int64), self.tail_errors.flatten().to(torch.int64)))
        device_record = torch.cat(
            (
                self._tail_audit_cursor,
                self._tail_audit_events.flatten(),
                before,
                after,
                sampled_copy.flatten().to(torch.int64),
            )
        )
        if self._tail_audit_steps < _STEPS:
            self._tail_audit_history[self._tail_audit_steps].copy_(device_record)
        self._tail_audit_cursor.zero_()
        self._tail_audit_steps += 1
        return result

    def dump(self):
        end = min(self._tail_audit_steps, _STEPS)
        begin = self._tail_audit_dumped
        if begin >= end:
            return
        if torch.npu.is_current_stream_capturing():
            raise RuntimeError("Tail audit must be dumped after the diagnostic request")
        # One batched device-to-host transfer; no per-step observation barrier.
        history = self._tail_audit_history[begin:end].cpu().tolist()
        parallel = self.vllm_config.parallel_config
        output = root / f"tail-dp{parallel.data_parallel_rank}-pid{os.getpid()}.jsonl"
        with output.open("a") as stream:
            for step, values in enumerate(history, begin):
                count = values[0]
                events = [
                    decode_row(values[1 + row * _WORDS : 1 + (row + 1) * _WORDS])
                    for row in range(min(count, _CAPACITY))
                ]
                offset = 1 + _CAPACITY * _WORDS
                before = values[offset : offset + self._tail_audit_before_words]
                offset += self._tail_audit_before_words
                after = values[offset : offset + self._tail_audit_after_words]
                offset += self._tail_audit_after_words
                data = dict(
                    step=step,
                    dp=parallel.data_parallel_rank,
                    pid=os.getpid(),
                    event_count=count,
                    event_overflow=count > _CAPACITY,
                    step_overflow=self._tail_audit_steps > _STEPS,
                    total_steps=self._tail_audit_steps,
                    events=events,
                    before=before,
                    after=after,
                    state_shape=list(self.tail_tags.shape),
                    sampled=values[offset:],
                    layer_names=self.offload_layer_names,
                    stride=self.npu_cache_stride,
                    page=self.block_size,
                    warning="diagnostic device work perturbs timing; no performance claim",
                )
                stream.write(json.dumps(data) + "\n")
        self._tail_audit_dumped = end

    cls._initialize_tail_pages, cls.prepare_npu_tail_pages, cls.writeback_completed_blocks = init, prepared, completed
