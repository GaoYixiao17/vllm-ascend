# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import contextlib
import importlib
from dataclasses import dataclass
from typing import Any

import torch

_KVIO_NAMESPACE = 1
# Opcode values are defined by the UB kernel (get_put_batch_common.h).
_KVIO_PUT_OPCODE = 0x45
_KVIO_GET_OPCODE = 0x46
_KVIO_DEFAULT_OPS_MODULE = "ub_kv_ops"
_KVIO_TENSOR_EXTENSION = "ub_kvio_ext"
_KVIO_OPERATOR_NAMES = ("npu_get_put_batch", "npu_send_wait")
# The UB kernel keeps at most this many registered memory regions; anything
# beyond is silently dropped, so the engine must refuse to over-register.
_KVIO_MAX_MR_COUNT = 16
# The kernel launches one AI core per entry of its phase-1 grid and each core
# posts on its own queue pair (qpIdx = coreId % qpNum). Fewer queue pairs than
# cores would put several cores on one send queue.
_KVIO_MIN_QP_COUNT = 8
# Remote addressing is ``block_id * block_size + storage_offset`` in uint64, so
# block IDs must be dense: a 63-bit storage hash would overflow the product.
_KVIO_MAX_BLOCK_ID = (1 << 64) - 1
# The runtime is a process-wide singleton, so main K/V and the indexer cache must
# share one engine and one aiv_init. Their layer IDs would otherwise collide (the
# indexer belongs to the same model layer), so indexer caches are registered under
# this offset.
KVIO_INDEXER_LAYER_OFFSET = 1_000_000


@dataclass(frozen=True)
class _CacheRegistration:
    block_size: int
    cache_planes: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class _KVIORegion:
    cache_id: int
    cache: torch.Tensor
    token_bytes: int
    block_bytes: int
    plane_index: int
    base_offset: int


class KVIOTransferEngine:
    """Block-key PUT and GET through the optional UB KVIO runtime.

    One worker owns one engine and registers its cache planes before capture.
    Descriptors are contiguous int64 vectors in bytes; storage IDs are supplied
    by the caller and must be stable across PUT and GET. All submissions use
    one NPU stream so task counters and completion waits remain ordered during
    Graph replay. Use a dedicated stream consistently when overlap is needed.

    Remote addressing on the single-sided path is
    ``block_id * block_size + storage_offset``, evaluated in uint64. The caller's
    storage IDs are 63-bit hashes, so this engine never passes them as block IDs:
    it allocates one dense slot per ``(layer, plane, storage ID)`` and only puts
    the token displacement in ``storage_offset``. The PUT path ignores
    ``storage_offset``, so layer and plane separation has to live in the block
    ID; keeping it there also makes sparse token reads pure offset arithmetic.

    Network configuration (local_ip, remote_ip, port, qp_num, device_id,
    block_size) is read from ``ub_kv.cfg`` — discovered via the ``UB_KV_CONFIG``
    environment variable or ``./ub_kv.cfg`` in the working directory. Each NPU
    rank must point ``UB_KV_CONFIG`` at its own cfg file because every card has
    a different physical NIC IP.

    This adapter does not provide MemFabric Host addresses or allocate KV pools.
    Release graphs that reference the engine before closing it. Registered cache
    references are retained until the engine is destroyed because the runtime
    registration API does not expose an unregister operation.
    """

    def __init__(
        self,
        kvio_model_id: int,
        *,
        ops_module: Any | None = None,
        ops_module_name: str = _KVIO_DEFAULT_OPS_MODULE,
        tensor_ops: Any | None = None,
        submission_stream: Any | None = None,
    ) -> None:
        if not isinstance(kvio_model_id, int) or kvio_model_id < 0 or kvio_model_id >= 1 << 63:
            raise ValueError("KVIO model ID must be a non-negative int64")
        self._model_id = kvio_model_id
        self._ops = ops_module
        self._ops_module_name = ops_module_name
        self._tensor_ops = tensor_ops
        self._pending_put: dict[int, _CacheRegistration] = {}
        self._pending_get: dict[int, _CacheRegistration] = {}
        self._put_regions: dict[int, tuple[_KVIORegion, ...]] = {}
        self._get_regions: dict[int, tuple[_KVIORegion, ...]] = {}
        self._task_id: torch.Tensor | None = None
        self._model_id_tensor: torch.Tensor | None = None
        self._namespace: torch.Tensor | None = None
        self._put_opcode: torch.Tensor | None = None
        self._get_opcode: torch.Tensor | None = None
        self._submission_stream = submission_stream
        self._io_counts: dict[int, torch.Tensor] = {}
        # Dense remote slot per (layer, plane, storage ID): remote addressing
        # multiplies the block ID by the block size, so the caller's 63-bit
        # hashes cannot be used. Layer and plane are part of the key because every
        # layer passes the same vLLM block IDs and K/V share them too; keying by
        # storage ID alone would make them share one remote slot and overwrite
        # each other.
        self._block_slots: dict[tuple[int, int, int], int] = {}
        self._next_block_slot = 0
        self._empty_hash_table: torch.Tensor | None = None
        self._closed = False

    def register_put_cache(
        self,
        *,
        layer_id: int,
        block_size: int,
        cache_planes: tuple[torch.Tensor, ...],
    ) -> None:
        self._register(self._pending_put, layer_id, block_size, cache_planes, "PUT")

    def register_get_cache(
        self,
        *,
        layer_id: int,
        block_size: int,
        cache_planes: tuple[torch.Tensor, ...],
    ) -> None:
        self._register(self._pending_get, layer_id, block_size, cache_planes, "GET")

    def _register(
        self,
        registrations: dict[int, _CacheRegistration],
        layer_id: int,
        block_size: int,
        cache_planes: tuple[torch.Tensor, ...],
        direction: str,
    ) -> None:
        self._check_open()
        if self._task_id is not None:
            raise RuntimeError("KVIO cache registration is finalized")
        if layer_id < 0:
            raise ValueError("KVIO layer_id must be non-negative")
        if layer_id in registrations:
            raise ValueError(f"KVIO {direction} cache is already registered for layer {layer_id}")
        if block_size <= 0:
            raise ValueError("KVIO block_size must be positive")
        if not cache_planes:
            raise ValueError("KVIO cache_planes must not be empty")
        for plane in cache_planes:
            if plane.ndim < 2 or plane.numel() == 0:
                raise ValueError("KVIO cache planes must not be empty")
            if plane.shape[1] != block_size:
                raise ValueError("KVIO cache plane block dimension must match block_size")
            if not plane.is_contiguous():
                raise ValueError("KVIO cache planes must be contiguous")
            block_bytes = plane[0].numel() * plane.element_size()
            if block_bytes % block_size:
                raise ValueError("KVIO block bytes must divide evenly by block_size")
        registrations[layer_id] = _CacheRegistration(block_size, cache_planes)

    def finalize_registration(self) -> None:
        self._check_open()
        if self._task_id is not None:
            return
        if not self._pending_put and not self._pending_get:
            raise RuntimeError("KVIO requires at least one registered cache")

        self._validate_shared_layers()
        addresses: list[int] = []
        lengths: list[int] = []
        # The UB kernel keeps one entry per registered memory region and silently
        # drops anything past _KVIO_MAX_MR_COUNT, so regions are keyed by their
        # backing storage: K and V views of one packed buffer share a single MR.
        cache_ids: dict[tuple[int, int], int] = {}
        device: torch.device | None = None
        # The kernel addresses remote bytes as block_id * stride + storage_offset,
        # so the stride must span a whole block. The runtime takes one stride for
        # the whole link, so it is the largest layer's block; a narrower layer
        # (for example the indexer cache) simply leaves the tail of its remote
        # block unused instead of needing a second engine and a second aiv_init.
        remote_stride: int | None = None

        for pending, regions_by_layer in (
            (self._pending_put, self._put_regions),
            (self._pending_get, self._get_regions),
        ):
            for layer_id in sorted(pending):
                registration = pending[layer_id]
                regions = []
                plane_offset = 0
                for plane_index, plane in enumerate(registration.cache_planes):
                    if device is None:
                        device = plane.device
                    elif plane.device != device:
                        raise ValueError("KVIO cache planes must share one device")
                    storage = plane.untyped_storage()
                    storage_key = (storage.data_ptr(), storage.nbytes())
                    cache_id = cache_ids.get(storage_key)
                    if cache_id is None:
                        cache_id = len(addresses)
                        cache_ids[storage_key] = cache_id
                        addresses.append(storage.data_ptr())
                        lengths.append(storage.nbytes())
                    base_offset = plane.data_ptr() - storage.data_ptr()
                    plane_bytes = plane.numel() * plane.element_size()
                    if base_offset < 0 or base_offset + plane_bytes > storage.nbytes():
                        raise ValueError("KVIO cache plane is not contained in its storage")
                    block_bytes = plane[0].numel() * plane.element_size()
                    regions.append(
                        _KVIORegion(
                            cache_id=cache_id,
                            cache=plane,
                            token_bytes=block_bytes // registration.block_size,
                            block_bytes=block_bytes,
                            plane_index=plane_index,
                            base_offset=base_offset,
                        )
                    )
                    plane_offset += block_bytes
                layer_stride = plane_offset
                remote_stride = layer_stride if remote_stride is None else max(remote_stride, layer_stride)
                regions_by_layer[layer_id] = tuple(regions)

        assert device is not None and remote_stride is not None
        if len(addresses) > _KVIO_MAX_MR_COUNT:
            raise RuntimeError(
                f"KVIO registered {len(addresses)} memory regions but the runtime supports at most "
                f"{_KVIO_MAX_MR_COUNT}; share one backing buffer between cache planes"
            )
        if any(len(regions) > 2 for regions in (*self._put_regions.values(), *self._get_regions.values())):
            raise ValueError("KVIO supports at most two cache planes per layer (K and V)")

        if self._ops is None:
            if device.type != "npu":
                raise ValueError("KVIO runtime registration requires NPU cache planes")
            try:
                self._ops = importlib.import_module(self._ops_module_name)
            except ImportError as exc:
                raise ImportError(
                    f"KVIO requires the {self._ops_module_name} runtime; install it before registering caches"
                ) from exc
        if not callable(getattr(self._ops, "aiv_init", None)):
            raise RuntimeError("KVIO runtime requires aiv_init")
        if self._tensor_ops is None:
            self._tensor_ops = torch.ops._C_ascend
            if not all(callable(getattr(self._tensor_ops, name, None)) for name in _KVIO_OPERATOR_NAMES):
                # The UB operators live in a separate torch extension which must be
                # imported before any KVIO call registers them on _C_ascend.
                with contextlib.suppress(ImportError):
                    importlib.import_module(_KVIO_TENSOR_EXTENSION)
        for name in _KVIO_OPERATOR_NAMES:
            if not callable(getattr(self._tensor_ops, name, None)):
                raise RuntimeError(
                    f"KVIO requires the {name} operator binding; import {_KVIO_TENSOR_EXTENSION} "
                    "or rebuild vllm_ascend_C with the UB KVIO operators"
                )

        self._initialize_runtime(addresses, lengths, remote_stride)

        tensor_options = {"dtype": torch.int64, "device": device}
        self._task_id = torch.ones(1, **tensor_options)
        self._model_id_tensor = torch.full((1,), self._model_id, **tensor_options)
        self._namespace = torch.full((1,), _KVIO_NAMESPACE, **tensor_options)
        self._put_opcode = torch.full((1,), _KVIO_PUT_OPCODE, **tensor_options)
        self._get_opcode = torch.full((1,), _KVIO_GET_OPCODE, **tensor_options)
        # Addressing is pure offset arithmetic, so the kernel never needs a table.
        self._empty_hash_table = torch.empty(0, **tensor_options)

    def _initialize_runtime(self, addresses: list[int], lengths: list[int], remote_stride: int) -> None:
        """Bring up the UB link via aiv_init (reads ub_kv.cfg) and validate the snapshot.

        aiv_init reads network configuration (local_ip, remote_ip, port, qp_num,
        device_id, block_size) from ``ub_kv.cfg`` — discovered via ``UB_KV_CONFIG``
        or ``./ub_kv.cfg``. Each NPU rank must set ``UB_KV_CONFIG`` to its own cfg
        file because every card has a different physical NIC IP.

        The runtime is a process-wide singleton: a second ``aiv_init`` fails with
        "called twice". A worker that already brought it up is therefore reused,
        and only its snapshot is validated.
        """
        assert self._ops is not None
        if self._runtime_is_ready():
            self._validate_runtime_snapshot(remote_stride)
            return

        aiv_init = getattr(self._ops, "aiv_init", None)
        if not callable(aiv_init):
            raise RuntimeError("KVIO runtime requires aiv_init")
        error_code = int(aiv_init(addresses, lengths))
        if error_code:
            raise RuntimeError(
                f"KVIO aiv_init failed with error code {error_code}; aiv_init reads block_size "
                "and qp_num from ub_kv.cfg, so check UB_KV_CONFIG points at this rank's file"
            )
        self._validate_runtime_snapshot(remote_stride)

    def _runtime_is_ready(self) -> bool:
        is_ready = getattr(self._ops, "ub_is_ready", None)
        return bool(is_ready()) if callable(is_ready) else False

    def _validate_runtime_snapshot(self, remote_stride: int) -> None:
        """Reject a link whose addressing contract differs from this engine's caches."""
        snapshot_getter = getattr(self._ops, "ub_get_resource_snapshot", None)
        if not callable(snapshot_getter):
            return
        snapshot = snapshot_getter() or {}
        if not snapshot:
            return
        for key in ("rdma_read_block_size", "rdma_write_block_size"):
            actual = int(snapshot.get(key, 0))
            if actual != remote_stride:
                raise RuntimeError(
                    f"KVIO runtime {key} is {actual} but one remote block spans {remote_stride} bytes; "
                    "the kernel would address remote blocks at the wrong stride. Set block_size in "
                    "ub_kv.cfg to match the caches"
                )

    def _validate_shared_layers(self) -> None:
        for layer_id in self._pending_put.keys() & self._pending_get.keys():
            put_registration = self._pending_put[layer_id]
            get_registration = self._pending_get[layer_id]
            put_layout = (
                put_registration.block_size,
                tuple(
                    plane[0].numel() * plane.element_size() // put_registration.block_size
                    for plane in put_registration.cache_planes
                ),
            )
            get_layout = (
                get_registration.block_size,
                tuple(
                    plane[0].numel() * plane.element_size() // get_registration.block_size
                    for plane in get_registration.cache_planes
                ),
            )
            if put_layout != get_layout:
                raise ValueError(f"KVIO PUT and GET layouts differ for layer {layer_id}")

    def put_blocks(
        self,
        *,
        layer_id: int,
        storage_ids: torch.Tensor,
        source_block_ids: torch.Tensor,
    ) -> None:
        regions = self._regions_for(self._put_regions, layer_id, "PUT")
        device = regions[0].cache.device
        self._validate_descriptor(storage_ids, device, "storage_ids")
        self._validate_descriptor(source_block_ids, device, "source_block_ids")
        if storage_ids.numel() != source_block_ids.numel():
            raise ValueError("KVIO PUT descriptor tensors must have equal size")
        if storage_ids.numel() == 0:
            return

        block_ids = self._dense_block_ids(layer_id, storage_ids, len(regions))
        cache_ids = self._stack_planes(tuple(torch.full_like(storage_ids, region.cache_id) for region in regions))
        cache_offsets = self._stack_planes(
            tuple(source_block_ids * region.block_bytes + region.base_offset for region in regions)
        )
        # The PUT path derives the remote address from the block ID alone and
        # ignores storage_offset, so every plane needs its own block ID. The
        # plane separation therefore lives in the slot map, not in this offset.
        storage_offsets = self._stack_planes(tuple(torch.zeros_like(storage_ids) for _ in regions))
        lengths = self._stack_planes(tuple(torch.full_like(storage_ids, region.block_bytes) for region in regions))
        assert self._put_opcode is not None
        self.submit_batch(
            direction="put",
            cache_ids=cache_ids,
            storage_ids=block_ids,
            cache_offsets=cache_offsets,
            storage_offsets=storage_offsets,
            lengths=lengths,
        )

    def _dense_block_ids(self, layer_id: int, storage_ids: torch.Tensor, planes: int) -> torch.Tensor:
        """Map ``(layer, plane, storage ID)`` to dense remote block slots.

        The kernel addresses remote bytes as ``block_id * block_size`` in uint64
        and, on the PUT path, ignores ``storage_offset``. Storage IDs are 63-bit
        hashes, so they cannot be used directly; a dense slot per key keeps the
        product in range. The layer and plane are part of the key because every
        layer passes the same vLLM block IDs and K/V share them too — keying by
        storage ID alone would make all layers and both planes share one remote
        slot and overwrite each other.

        Slots are allocated in call order, so a decoder that replays the same
        ``(layer, plane, storage ID)`` sequence rebuilds the identical map. Use
        :meth:`export_block_slots`/:meth:`import_block_slots` when the two
        processes are not guaranteed to replay the same sequence.
        """
        # Element-major order matches ``_stack_planes``, which interleaves the
        # planes of one storage ID before moving to the next.
        slots = []
        for storage_id in storage_ids.tolist():
            for plane_index in range(planes):
                key = (layer_id, plane_index, storage_id)
                slot = self._block_slots.get(key)
                if slot is None:
                    slot = self._next_block_slot
                    if slot > _KVIO_MAX_BLOCK_ID:
                        raise RuntimeError("KVIO ran out of remote block slots")
                    self._block_slots[key] = slot
                    self._next_block_slot += 1
                slots.append(slot)
        return torch.tensor(slots, dtype=torch.int64, device=storage_ids.device)

    def export_block_slots(self) -> dict[str, int]:
        """Return the ``(layer, plane, storage ID) -> slot`` map for persistence.

        Remote slots are process-local state, so a decoder in another process
        must restore the producer's map instead of re-deriving it.
        """
        return {f"{layer}:{plane}:{storage_id}": slot for (layer, plane, storage_id), slot in self._block_slots.items()}

    def import_block_slots(self, slots: dict[str, int]) -> None:
        """Restore a map produced by :meth:`export_block_slots`."""
        if self._block_slots:
            raise RuntimeError("KVIO block slots can only be imported into a fresh engine")
        restored: dict[tuple[int, int, int], int] = {}
        for key, slot in slots.items():
            layer, plane, storage_id = (int(part) for part in key.split(":"))
            restored[(layer, plane, storage_id)] = int(slot)
        if len(set(restored.values())) != len(restored):
            raise ValueError("KVIO slot map assigns one remote slot to several keys")
        self._block_slots = restored
        self._next_block_slot = max(restored.values(), default=-1) + 1

    def get_tokens(
        self,
        *,
        layer_id: int,
        storage_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        destination_slots: torch.Tensor,
    ) -> None:
        """Fetch sparse tokens of stored blocks.

        Each token lands at ``block_id * remote_stride + token_offset *
        token_bytes``: the block ID selects the remote slot (which already
        encodes layer and plane) and ``token_offsets`` selects the token inside
        it.
        """
        regions = self._regions_for(self._get_regions, layer_id, "GET")
        device = regions[0].cache.device
        self._validate_descriptor(storage_ids, device, "storage_ids")
        self._validate_descriptor(token_offsets, device, "token_offsets")
        self._validate_descriptor(destination_slots, device, "destination_slots")
        if storage_ids.numel() != token_offsets.numel() or storage_ids.numel() != destination_slots.numel():
            raise ValueError("KVIO GET descriptor tensors must have equal size")
        if storage_ids.numel() == 0:
            return

        block_ids = self._dense_block_ids(layer_id, storage_ids, len(regions))
        cache_ids = self._stack_planes(tuple(torch.full_like(storage_ids, region.cache_id) for region in regions))
        cache_offsets = self._stack_planes(
            tuple(destination_slots * region.token_bytes + region.base_offset for region in regions)
        )
        storage_offsets = self._stack_planes(tuple(token_offsets * region.token_bytes for region in regions))
        lengths = self._stack_planes(tuple(torch.full_like(storage_ids, region.token_bytes) for region in regions))
        assert self._get_opcode is not None
        self.submit_batch(
            direction="get",
            cache_ids=cache_ids,
            storage_ids=block_ids,
            cache_offsets=cache_offsets,
            storage_offsets=storage_offsets,
            lengths=lengths,
        )

    def get_blocks(
        self,
        *,
        layer_id: int,
        storage_ids: torch.Tensor,
        destination_block_ids: torch.Tensor,
    ) -> None:
        """Fetch whole blocks from remote storage into local cache planes.

        Symmetric to :meth:`put_blocks`: reads ``block_bytes`` per entry
        (not per token), so the caller gets an entire block back in one shot.
        ``destination_block_ids`` are block ordinals in the local registered
        cache plane; ``storage_ids`` are the same keys passed to ``put_blocks``.
        """
        regions = self._regions_for(self._get_regions, layer_id, "GET")
        device = regions[0].cache.device
        self._validate_descriptor(storage_ids, device, "storage_ids")
        self._validate_descriptor(destination_block_ids, device, "destination_block_ids")
        if storage_ids.numel() != destination_block_ids.numel():
            raise ValueError("KVIO GET descriptor tensors must have equal size")
        if storage_ids.numel() == 0:
            return

        block_ids = self._dense_block_ids(layer_id, storage_ids, len(regions))
        cache_ids = self._stack_planes(tuple(torch.full_like(storage_ids, region.cache_id) for region in regions))
        cache_offsets = self._stack_planes(
            tuple(destination_block_ids * region.block_bytes + region.base_offset for region in regions)
        )
        storage_offsets = self._stack_planes(tuple(torch.zeros_like(storage_ids) for _ in regions))
        lengths = self._stack_planes(tuple(torch.full_like(storage_ids, region.block_bytes) for region in regions))
        assert self._get_opcode is not None
        self.submit_batch(
            direction="get",
            cache_ids=cache_ids,
            storage_ids=block_ids,
            cache_offsets=cache_offsets,
            storage_offsets=storage_offsets,
            lengths=lengths,
        )

    def _regions_for(
        self,
        regions_by_layer: dict[int, tuple[_KVIORegion, ...]],
        layer_id: int,
        direction: str,
    ) -> tuple[_KVIORegion, ...]:
        self._check_ready()
        if layer_id not in regions_by_layer:
            raise ValueError(f"KVIO {direction} cache is not registered for layer {layer_id}")
        return regions_by_layer[layer_id]

    @staticmethod
    def _validate_descriptor(tensor: torch.Tensor, device: torch.device, name: str) -> None:
        if tensor.ndim != 1 or tensor.dtype != torch.int64 or tensor.device != device or not tensor.is_contiguous():
            raise ValueError(f"KVIO {name} must be a contiguous int64 vector on the cache device")

    @staticmethod
    def _stack_planes(values: tuple[torch.Tensor, ...]) -> torch.Tensor:
        return values[0] if len(values) == 1 else torch.stack(values, dim=1).reshape(-1)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("KVIO transfer engine is closed")

    def _check_ready(self) -> None:
        self._check_open()
        if self._task_id is None:
            raise RuntimeError("KVIO cache registration is not finalized")

    def _bind_submission_stream(self) -> None:
        if self._task_id.device.type != "npu":
            return
        current = torch.npu.current_stream(self._task_id.device)
        if self._submission_stream is None:
            self._submission_stream = current
        elif current != self._submission_stream:
            raise RuntimeError("KVIO submissions must use one stream; join transfers before consuming KV")

    def submit_batch(
        self,
        *,
        direction: str,
        cache_ids: torch.Tensor,
        storage_ids: torch.Tensor,
        cache_offsets: torch.Tensor,
        storage_offsets: torch.Tensor,
        lengths: torch.Tensor,
    ) -> None:
        """Submit prebuilt descriptors, then wait for completion on the device.

        This entry point avoids rebuilding descriptors already produced by a
        device plan. Offsets and lengths use bytes; all descriptor values must
        address valid registered caches and storage blocks. The caller validates
        value bounds when creating the plan. The kernel reports failures through
        its error tensor rather than raising, so both results are read back and
        turned into exceptions; that read happens after the wait and is skipped
        while a graph is being captured.
        """
        self._check_ready()
        if direction not in ("put", "get"):
            raise ValueError("KVIO direction must be put or get")
        count = cache_ids.numel()
        for name, tensor in (
            ("cache_ids", cache_ids),
            ("storage_ids", storage_ids),
            ("cache_offsets", cache_offsets),
            ("storage_offsets", storage_offsets),
            ("lengths", lengths),
        ):
            self._validate_descriptor(tensor, self._task_id.device, name)
            if tensor.numel() != count:
                raise ValueError("KVIO batch descriptor tensors must have equal size")
        if count == 0:
            return
        self._bind_submission_stream()
        if count not in self._io_counts:
            self._io_counts[count] = self._task_id.new_full((1,), count)
        io_nums = self._io_counts[count]
        opcode = self._put_opcode if direction == "put" else self._get_opcode
        assert self._empty_hash_table is not None
        # Addressing is pure offset arithmetic, so the kernel gets an empty table
        # and takes the ``storage_offset >= 0`` branch.
        transfer_error = self._tensor_ops.npu_get_put_batch(
            self._task_id,
            self._model_id_tensor,
            self._namespace,
            io_nums,
            opcode,
            cache_ids,
            storage_ids,
            cache_offsets,
            storage_offsets,
            lengths,
            self._empty_hash_table,
        )
        # The kernel reports per-element failures through the error tensor instead
        # of raising, and the wait op reports drain failures the same way. Both
        # are read back only after the wait so the device syncs at most once.
        wait_error = self._tensor_ops.npu_send_wait(self._task_id, io_nums)
        self._check_error(wait_error, direction, "npu_send_wait")
        self._check_error(transfer_error, direction, "npu_get_put_batch")
        self._task_id.add_(1)

    def _check_error(self, error: Any, direction: str, op_name: str) -> None:
        if error is None:
            return
        if not isinstance(error, torch.Tensor):
            raise RuntimeError(f"KVIO {op_name} returned an unexpected result: {error!r}")
        if error.numel() == 0:
            return
        # Reading the code syncs the device, which is illegal while a graph is
        # being captured; the replay path reports failures on the next eager call.
        if error.device.type == "npu" and torch.npu.is_current_stream_capturing():
            return
        code = int(error.reshape(-1)[0].item())
        if code:
            raise RuntimeError(f"KVIO {direction} failed in {op_name} with error code {code}")

    def close(self) -> None:
        """Drain the submission stream and reject further work.

        Keep registered tensor references alive; KVIO has no unregister API.
        Graphs using this engine must be released before this call.
        """
        if self._closed:
            return
        if self._submission_stream is not None:
            self._submission_stream.synchronize()
        self._closed = True
