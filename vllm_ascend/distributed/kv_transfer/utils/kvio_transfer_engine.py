# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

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
_KVIO_HASH_TABLE_MIN_CAPACITY = 4
# Every plane of a layer shares the caller's storage ID, but the kernel maps one
# key to one remote offset. XOR-ing a fixed bit keeps the keys distinct (XOR is
# a bijection on the int63 key space) so K and V land in separate remote slots.
_KVIO_PLANE_KEY_TAG = 1 << 62
# The kernel launches one AI core per entry of its phase-1 grid and each core
# posts on its own queue pair (qpIdx = coreId % qpNum). Fewer queue pairs than
# cores would put several cores on one send queue.
_KVIO_MIN_QP_COUNT = 8


@dataclass(frozen=True)
class _CacheRegistration:
    block_size: int
    cache_planes: tuple[torch.Tensor, ...]


class _HashTableMirror:
    """Host mirror of the kernel's key -> remote offset table.

    The kernel only inserts on AI core 0; every other core falls back to a
    linear ``block_id * block_size`` mapping when it misses. A partially filled
    table therefore sends the same block to two different remote offsets, so the
    host fills the table before submitting and the kernel only ever looks up.

    Layout matches ``hash_table_ops.h``: ``[capacity, 2]`` int64 rows of
    ``(key, remote_offset)``, the last row reserved for the offset allocator
    (``[0]`` = next free offset, ``[1]`` = allocated count), and
    ``slot = (key & (capacity - 2) + probe) % capacity`` with linear probing.
    """

    def __init__(self, capacity: int, block_bytes: int) -> None:
        self.capacity = capacity
        self.block_bytes = block_bytes
        self.rows = [[0, 0] for _ in range(capacity)]
        self.rows[capacity - 1][0] = block_bytes
        self.offsets: dict[int, int] = {}

    def _start(self, key: int) -> int:
        return key & (self.capacity - 2)

    def insert(self, key: int) -> tuple[int, int, int] | None:
        """Reserve a remote slot for ``key``; return ``(slot, key, offset)``."""
        if key == 0:
            raise ValueError("KVIO storage ID must be non-zero: the kernel reads 0 as an empty slot")
        if key in self.offsets:
            return None
        last = self.capacity - 1
        start = self._start(key)
        # The reserved metadata row is skipped rather than terminating the scan,
        # so the walk has to cover every slot, not just capacity - 1 of them.
        for probe in range(self.capacity):
            slot = (start + probe) % self.capacity
            if slot == last:
                continue
            if self.rows[slot][0] == 0:
                next_offset = self.rows[last][0] or self.block_bytes
                self.rows[slot] = [key, next_offset]
                self.rows[last][0] = next_offset + self.block_bytes
                self.rows[last][1] += 1
                self.offsets[key] = next_offset
                return slot, key, next_offset
        raise RuntimeError(
            f"KVIO hash table is full ({self.capacity} slots); raise hash_table_capacity"
        )

    def meta_row(self) -> list[int]:
        return list(self.rows[self.capacity - 1])


@dataclass(frozen=True)
class _KVIORegion:
    cache_id: int
    cache: torch.Tensor
    token_bytes: int
    block_bytes: int
    storage_offset: int
    base_offset: int


class KVIOTransferEngine:
    """Block-key PUT and GET through the optional UB KVIO runtime.

    One worker owns one engine and registers its cache planes before capture.
    Descriptors are contiguous int64 vectors in bytes; storage IDs are supplied
    by the caller and must be stable across PUT and GET. All submissions use
    one NPU stream so task counters and completion waits remain ordered during
    Graph replay. Use a dedicated stream consistently when overlap is needed.

    The runtime's single-sided path resolves a remote address from the block key
    alone and ignores ``storage_offsets``, so ``get_tokens`` only reads from the
    start of a stored block. Pass ``hash_table_capacity`` when a layer registers
    both K and V: the table is what keeps their remote slots apart. The host
    fills it before each PUT because only AI core 0 may insert.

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
        hash_table_capacity: int | None = None,
        ub_init_kwargs: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(kvio_model_id, int) or kvio_model_id < 0 or kvio_model_id >= 1 << 63:
            raise ValueError("KVIO model ID must be a non-negative int64")
        if hash_table_capacity is not None:
            if (
                hash_table_capacity < _KVIO_HASH_TABLE_MIN_CAPACITY
                or hash_table_capacity & (hash_table_capacity - 1)
            ):
                raise ValueError(
                    "KVIO hash table capacity must be a power of two >= "
                    f"{_KVIO_HASH_TABLE_MIN_CAPACITY}, got {hash_table_capacity}"
                )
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
        self._hash_table_capacity = hash_table_capacity
        self._hash_table: torch.Tensor | None = None
        self._hash_mirror: _HashTableMirror | None = None
        self._empty_hash_table: torch.Tensor | None = None
        self._ub_init_kwargs = dict(ub_init_kwargs or {})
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
        block_bytes_seen: int | None = None

        for pending, regions_by_layer in (
            (self._pending_put, self._put_regions),
            (self._pending_get, self._get_regions),
        ):
            for layer_id in sorted(pending):
                registration = pending[layer_id]
                # Still reported to the runtime for the DHT fallback path, which
                # honours storage_offsets; the single-sided path ignores them.
                storage_offset = 0
                regions = []
                for plane in registration.cache_planes:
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
                    # The runtime takes one block granularity for the whole engine,
                    # so it has to cover the largest plane; the hash table allocator
                    # spaces remote slots by it.
                    block_bytes_seen = block_bytes if block_bytes_seen is None else max(block_bytes_seen, block_bytes)
                    regions.append(
                        _KVIORegion(
                            cache_id=cache_id,
                            cache=plane,
                            token_bytes=block_bytes // registration.block_size,
                            block_bytes=block_bytes,
                            storage_offset=storage_offset,
                            base_offset=base_offset,
                        )
                    )
                    storage_offset += block_bytes
                regions_by_layer[layer_id] = tuple(regions)

        assert device is not None and block_bytes_seen is not None
        if len(addresses) > _KVIO_MAX_MR_COUNT:
            raise RuntimeError(
                f"KVIO registered {len(addresses)} memory regions but the runtime supports at most "
                f"{_KVIO_MAX_MR_COUNT}; share one backing buffer between cache planes"
            )
        multi_plane = any(
            len(regions) > 1 for regions in (*self._put_regions.values(), *self._get_regions.values())
        )
        if multi_plane and self._hash_table_capacity is None:
            raise RuntimeError(
                "KVIO needs hash_table_capacity when a layer registers several cache planes: the "
                "single-sided path ignores storage_offsets and would otherwise write K and V to the "
                "same remote offset"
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
        if self._tensor_ops is None:
            self._tensor_ops = torch.ops._C_ascend
            if not all(callable(getattr(self._tensor_ops, name, None)) for name in _KVIO_OPERATOR_NAMES):
                # The UB operators live in a separate torch extension which must be
                # loaded before any KVIO call registers them on _C_ascend. It is a
                # plain TORCH_LIBRARY_FRAGMENT library with no PyInit, so importing
                # it as a Python module fails; load it through torch instead.
                try:
                    importlib.import_module(_KVIO_TENSOR_EXTENSION)
                except ImportError:
                    try:
                        torch.ops.load_library(_KVIO_TENSOR_EXTENSION)
                    except (OSError, RuntimeError):
                        pass
        for name in _KVIO_OPERATOR_NAMES:
            if not callable(getattr(self._tensor_ops, name, None)):
                raise RuntimeError(
                    f"KVIO requires the {name} operator binding; import {_KVIO_TENSOR_EXTENSION} "
                    "or rebuild vllm_ascend_C with the UB KVIO operators"
                )

        self._initialize_runtime(addresses, lengths, block_bytes_seen)

        tensor_options = {"dtype": torch.int64, "device": device}
        self._task_id = torch.ones(1, **tensor_options)
        self._model_id_tensor = torch.full((1,), self._model_id, **tensor_options)
        self._namespace = torch.full((1,), _KVIO_NAMESPACE, **tensor_options)
        self._put_opcode = torch.full((1,), _KVIO_PUT_OPCODE, **tensor_options)
        self._get_opcode = torch.full((1,), _KVIO_GET_OPCODE, **tensor_options)
        self._empty_hash_table = torch.empty(0, **tensor_options)
        if self._hash_table_capacity is not None:
            self._hash_mirror = _HashTableMirror(self._hash_table_capacity, block_bytes_seen)
            self._hash_table = torch.zeros((self._hash_table_capacity, 2), **tensor_options)
            # slot[N-1] is the kernel's offset allocator: slot[N-1][0] holds the
            # next free remote offset and must start at one block.
            self._hash_table[self._hash_table_capacity - 1, 0] = block_bytes_seen

    def _initialize_runtime(self, addresses: list[int], lengths: list[int], block_bytes: int) -> None:
        """Bring up the UB link and prove the kernel will address blocks correctly.

        The runtime is a process-wide singleton: a second ``aiv_init``/``ub_init``
        fails with "called twice" and the link cannot be reconfigured. A worker
        that already brought it up (another engine, or a previous run in the same
        process) is therefore reused, and only its snapshot is validated.

        ``ub_init`` takes the block granularity and queue count explicitly and is
        preferred. ``aiv_init`` reads them from ``ub_kv.cfg`` instead: ``block_size``
        and ``qp_num`` there must already match this engine, which the snapshot
        check below enforces.
        """
        assert self._ops is not None
        if self._runtime_is_ready():
            self._validate_runtime_snapshot(block_bytes)
            return

        ub_init = getattr(self._ops, "ub_init", None)
        if callable(ub_init) and self._ub_init_kwargs:
            kwargs = dict(self._ub_init_kwargs)
            kwargs.setdefault("cache_addrs", addresses)
            kwargs.setdefault("cache_lens", lengths)
            kwargs.setdefault("rdma_read_block_size", block_bytes)
            kwargs.setdefault("rdma_write_block_size", block_bytes)
            kwargs.setdefault("qp_num", _KVIO_MIN_QP_COUNT)
            if int(kwargs["qp_num"]) < _KVIO_MIN_QP_COUNT:
                raise ValueError(
                    f"KVIO needs qp_num >= {_KVIO_MIN_QP_COUNT}: the kernel runs one AI core per "
                    "grid entry and each core posts on qpIdx = coreId % qp_num, so fewer queue "
                    f"pairs would make several cores share one send queue (got {kwargs['qp_num']})"
                )
            if not ub_init(**kwargs):
                raise RuntimeError("KVIO ub_init failed")
        else:
            aiv_init = getattr(self._ops, "aiv_init", None)
            if not callable(aiv_init):
                raise RuntimeError("KVIO runtime requires ub_init or aiv_init")
            error_code = int(aiv_init(addresses, lengths))
            if error_code:
                raise RuntimeError(
                    f"KVIO aiv_init failed with error code {error_code}; aiv_init reads block_size "
                    "and qp_num from ub_kv.cfg, so check UB_KV_CONFIG points at this rank's file"
                )
        self._validate_runtime_snapshot(block_bytes)

    def _runtime_is_ready(self) -> bool:
        is_ready = getattr(self._ops, "ub_is_ready", None)
        return bool(is_ready()) if callable(is_ready) else False

    def _validate_runtime_snapshot(self, block_bytes: int) -> None:
        """Reject a link whose addressing contract differs from this engine's caches."""
        snapshot_getter = getattr(self._ops, "ub_get_resource_snapshot", None)
        if not callable(snapshot_getter):
            return
        snapshot = snapshot_getter() or {}
        if not snapshot:
            return
        for key in ("rdma_read_block_size", "rdma_write_block_size"):
            actual = int(snapshot.get(key, 0))
            if actual != block_bytes:
                raise RuntimeError(
                    f"KVIO runtime {key} is {actual} but the cache block is {block_bytes} bytes; "
                    "the kernel would address remote blocks at the wrong stride. Set block_size in "
                    "ub_kv.cfg (aiv_init) or pass ub_init_kwargs (ub_init) to match the caches"
                )
        if self._hash_table_capacity is not None and not int(snapshot.get("single_sided_enabled", 0)):
            raise RuntimeError(
                "KVIO hash-table addressing needs the single-sided path, but the runtime reports "
                "single_sided_enabled=0; the DHT fallback would use storage_offsets and ignore the "
                "table. Re-run ub_init/ub_kv.cfg on a build that enables it"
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

        cache_ids = self._stack_planes(tuple(torch.full_like(storage_ids, region.cache_id) for region in regions))
        cache_offsets = self._stack_planes(
            tuple(source_block_ids * region.block_bytes + region.base_offset for region in regions)
        )
        storage_offsets = self._stack_planes(
            tuple(torch.full_like(storage_ids, region.storage_offset) for region in regions)
        )
        lengths = self._stack_planes(tuple(torch.full_like(storage_ids, region.block_bytes) for region in regions))
        request_ids = self._plane_keys(storage_ids, len(regions))
        self._prefill_hash_table(request_ids)
        assert self._put_opcode is not None
        self.submit_batch(
            direction="put",
            cache_ids=cache_ids,
            storage_ids=request_ids,
            cache_offsets=cache_offsets,
            storage_offsets=storage_offsets,
            lengths=lengths,
        )

    def _prefill_hash_table(self, keys: torch.Tensor) -> None:
        """Reserve a remote slot for every key before the kernel runs.

        Only AI core 0 inserts, so a key the host leaves out would be looked up
        on the other cores, miss, and fall back to a linear mapping — writing
        the block to a second remote offset. Keys are reserved here instead and
        the kernel never has to allocate.
        """
        if self._hash_mirror is None or self._hash_table is None:
            return
        changed = [row for row in map(self._hash_mirror.insert, keys.tolist()) if row is not None]
        if not changed:
            return
        device = self._hash_table.device
        rows = torch.tensor(changed, dtype=torch.int64, device=device)
        self._hash_table[rows[:, 0]] = rows[:, 1:]
        self._hash_table[self._hash_table_capacity - 1] = torch.tensor(
            self._hash_mirror.meta_row(), dtype=torch.int64, device=device
        )

    def get_tokens(
        self,
        *,
        layer_id: int,
        storage_ids: torch.Tensor,
        token_offsets: torch.Tensor,
        destination_slots: torch.Tensor,
    ) -> None:
        """Fetch sparse tokens of stored blocks.

        Warning: ``token_offsets`` is only honoured by the DHT fallback path.
        The single-sided kernel derives the remote address from ``storage_ids``
        alone and ignores ``storage_offsets``, so it always reads from the start
        of the block a key maps to. Sparse token fetches therefore need a
        device-side plan that maps each token to its own remote address; until
        that exists, only whole-block reads are correct on this path.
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

        cache_ids = self._stack_planes(tuple(torch.full_like(storage_ids, region.cache_id) for region in regions))
        cache_offsets = self._stack_planes(
            tuple(destination_slots * region.token_bytes + region.base_offset for region in regions)
        )
        storage_offsets = self._stack_planes(
            tuple(token_offsets * region.token_bytes + region.storage_offset for region in regions)
        )
        lengths = self._stack_planes(tuple(torch.full_like(storage_ids, region.token_bytes) for region in regions))
        request_ids = self._plane_keys(storage_ids, len(regions))
        assert self._get_opcode is not None
        self.submit_batch(
            direction="get",
            cache_ids=cache_ids,
            storage_ids=request_ids,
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

    @staticmethod
    def _plane_keys(values: torch.Tensor, planes: int) -> torch.Tensor:
        """Give every plane its own remote key.

        The single-sided kernel resolves a remote offset from the block key and
        ignores ``storage_offsets``, so planes sharing one key would land on the
        same remote bytes. XOR with a fixed tag is a bijection on the int63 key
        space, so distinct storage IDs never collide after tagging.
        """
        if planes == 1:
            return values
        keys = tuple(values ^ (_KVIO_PLANE_KEY_TAG * plane) for plane in range(planes))
        return torch.stack(keys, dim=1).reshape(-1)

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
        hash_table = self._hash_table if self._hash_table is not None else self._empty_hash_table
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
            hash_table,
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
