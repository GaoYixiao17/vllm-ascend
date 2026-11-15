# SPDX-License-Identifier: Apache-2.0
"""ASU backend descriptor contract over native UBC access to remote Host DRAM.

This validates the backend on a native segment, not an ASU object service.
Model/namespace identify framework metadata only: UBC does not enforce them.
Use a dedicated segment or explicitly disjoint remote_base_offset arenas. This
adapter cannot prove that different callers' arenas are disjoint.
"""

from dataclasses import replace
from types import SimpleNamespace

import torch

from .asu_runtime import AsuCompletion, CompletionState, RuntimeAdapter


def _native_primitive(local_regions, remote_bytes, native_config, *, max_io):
    # UMC is never imported or impersonated. The default is the actual native
    # UBC implementation; CPU contract tests may inject their own primitive.
    from .kvio_urma import KVIOPrimitiveURMA

    if native_config is None:
        raise ValueError("UBC runtime requires native_config")
    return KVIOPrimitiveURMA(local_regions, remote_bytes, native_config, max_io=max_io)


class StreamDependency:
    """Device FIFO dependency; cross-stream handoff is explicitly unsupported."""

    def __init__(self, device, owner):
        self.device, self.owner = device, owner

    def wait_on(self, stream=None):
        current = stream
        if current is None and self.device.type == "npu":
            current = torch.npu.current_stream(self.device)
        if current != self.owner:
            raise RuntimeError("UBC completion requires its owner stream; explicit cross-stream dependency unavailable")


class UbcRuntimeAdapter(RuntimeAdapter):
    """Reuse pure ASU validation, replacing all UMC initialization and IO."""

    supports_graph = True

    def __init__(self, model_id, namespace=1, *, primitive_factory=None, capture_checker=None):
        super().__init__(model_id, namespace, capture_checker=capture_checker)
        self._primitive_factory = primitive_factory or _native_primitive
        self._primitive = None
        self._backing_views = ()
        self._remote_base_offset = 0

    def _validate_config(self, config):
        base = config.get("remote_base_offset", 0)
        if type(base) is not int or not 0 <= base < 1 << 63:
            raise ValueError("UBC remote_base_offset must be a nonnegative int64")

    def _initialize_transport(self, layout, tensors, regions, device, max_io, config):
        base = config.get("remote_base_offset", 0)
        compact = config.get("compact_planes")
        required_bytes = base + layout.capacity_slots * layout.remote_block_stride
        self._slot_offsets = None
        self._slot_sizes = None
        if compact is not None:
            expected, slots, offsets, sizes = 0, 0, [], []
            for start, end, first, block in compact:
                if (
                    any(type(v) is not int for v in (start, end, first, block))
                    or start != expected
                    or first != slots
                    or block <= 0
                    or block > layout.remote_block_stride
                    or end <= start
                    or end >= 1 << 63
                    or (end - start) % block
                ):
                    raise ValueError("Invalid compact UBC plane layout")
                count = (end - start) // block
                offsets.append(torch.arange(count, dtype=torch.int64, device=device) * block + start)
                sizes.append(torch.full((count,), block, dtype=torch.int64, device=device))
                expected, slots = end, slots + count
            if slots != layout.capacity_slots:
                raise ValueError("Compact UBC pool differs from the dense slot capacity")
            self._slot_offsets = torch.cat(offsets)
            self._slot_sizes = torch.cat(sizes)
            required_bytes = base + expected
        if required_bytes >= 1 << 63:
            raise ValueError("UBC remote arena exceeds signed addressing")
        native_config = config.get("native_config")
        if isinstance(native_config, dict):
            native_config = SimpleNamespace(**native_config)
        views, seen = [], set()
        for tensor in tensors:
            storage = tensor.untyped_storage()
            key = (storage.data_ptr(), storage.nbytes())
            if key in seen:
                continue
            seen.add(key)
            view = torch.empty(0, dtype=torch.uint8, device=device)
            view.set_(storage, 0, (storage.nbytes(),), (1,))
            views.append(view)
        self._backing_views = tuple(views)
        primitive = self._primitive_factory(
            self._backing_views, required_bytes, native_config, max_io=1 << (max_io - 1).bit_length()
        )
        self._primitive = primitive
        if type(primitive.remote_bytes) is not int or primitive.remote_bytes < required_bytes:
            raise RuntimeError("UBC remote segment is smaller than the configured arena")
        actual = tuple((t.data_ptr(), t.numel() * t.element_size()) for t in primitive.local_regions)
        if actual != tuple((r.address, r.bytes) for r in regions):
            raise RuntimeError("UBC native logical MR layout differs from binding")
        self._remote_base_offset = base
        return primitive.workspace.error_code

    def _validate_submission(self, code, direction):
        # The native operator gates DMA using the sticky device status, in both
        # eager execution and Graph replay. No host count/status read is needed.
        pass

    def _stage_device(self, descriptors, capacity, vectors, code):
        """Fixed-shape graph nodes; all count/routing decisions stay on device."""
        ws = self._primitive.workspace
        ids, slots, offsets, remote_offsets, lengths = vectors
        count = descriptors.io_nums[:1]
        latch = self._primitive.error_latch
        if self._slot_sizes is not None:
            sizes = self._slot_sizes.gather(0, slots.clamp(0, self._capacity_slots - 1))
            active = self._indices[:capacity] < count
            invalid = ((lengths > sizes) | (remote_offsets > sizes - lengths)) & active
            code = torch.where(code != 0, code, torch.where(invalid.any().reshape(1), -53, 0)).to(torch.int32)
        latch.copy_(torch.where(latch != 0, latch, code))
        ws.error_code.copy_(latch)
        ws.io_nums[:1].copy_(count)
        ws.io_nums[1:].zero_()
        ws.mr_ids[:capacity].copy_(ids)
        ws.mr_offsets[:capacity].copy_(offsets)
        ws.block_lengths[:capacity].copy_(lengths)
        addresses = slots * self.binding.remote_stride
        if self._slot_offsets is not None:
            addresses = self._slot_offsets.gather(0, slots.clamp(0, self._capacity_slots - 1))
        ws.remote_offsets[:capacity].copy_(addresses + remote_offsets + self._remote_base_offset)

    def _submit_device(self, descriptors, direction, capacity, vectors, code):
        primitive = self._primitive
        with primitive.transaction():
            self._stage_device(descriptors, capacity, vectors, code)
            status = primitive.transfer(0x46 if direction == "get" else 0x45)
            # These clone nodes refresh per-batch count snapshots on
            # every replay; a later transfer may reuse the workspace.
            completion = AsuCompletion(
                CompletionState.PENDING_DEVICE,
                transfer_error=status.clone(),
                wait_error=primitive.workspace.wait_out.clone(),
                _capture_checker=self.is_capturing,
                device_status=primitive.error_latch,
                dependency=StreamDependency(self.binding.device, self._stream),
                _expected_io=descriptors.io_nums[:1].clone(),
                device_task_id=self._task.clone(),
            )
            # Device nodes advance on every replay, not just capture.
            # Empty/failed batches do not consume a successful task ID.
            self._task.add_(((completion._expected_io > 0) & (status == 0)).to(torch.int64))
        return completion

    def _wait_device(self, submission):
        # Native transfer already enqueues SQ submission and CQ draining in one
        # kernel. The captured per-batch status/count snapshots and owner-stream
        # dependency are its completion fence; no second CQ consumer is needed.
        return submission.completion

    def _device_scope(self):
        return self._primitive.transaction()

    def _device_capture_scope(self):
        return self._primitive.capture_scope()

    @property
    def registration_stats(self):
        return self._primitive.registration_stats

    def _device_completion_error(self, completion):
        error = completion.transfer_error.to(torch.int32)
        return torch.where(error != 0, error, torch.where(completion.wait_error == completion._expected_io, 0, -55)).to(
            torch.int32
        )

    def _read_completion(self, completion):
        """Provider-specific status/count interpretation at a host boundary."""
        self._check_error(completion.device_status, "UBC sticky status")
        self._check_error(completion.transfer_error, "UBC transfer")
        actual, expected = completion.wait_error, completion._expected_io
        if (
            actual.dtype != torch.int64
            or actual.numel() != 1
            or expected.numel() != 1
            or int(actual.item()) != int(expected.item())
        ):
            raise RuntimeError("UBC native completion count does not match submitted IO")
        state = CompletionState.NO_WORK if int(expected.item()) == 0 else CompletionState.SUCCESS
        task_id = int(completion.device_task_id.item()) if state == CompletionState.SUCCESS else None
        return replace(completion, state=state, task_id=task_id)

    def _close_transport(self):
        if self._primitive is not None:
            self._primitive.close()
