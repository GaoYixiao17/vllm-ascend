# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Device descriptor ABI mock; this module does not emulate URMA performance.

The remote segment is a contiguous device byte tensor or registered shared
CPU mapping. Calls use one stream and retain their workspace and registration
until completion. CPU resident tensors select a reference implementation.
"""

from dataclasses import dataclass

import torch

GET_OPCODE = 0x46
# Mock convention only: the real runtime's PUT opcode has not been verified.
MOCK_PUT_OPCODE = 0x45
DEFAULT_MAX_IO = 131072
TOPK = 2048
PRIVATE_PLAN = 0x5A52
ERROR_INVALID = -53
ERROR_OVERFLOW = -54


@dataclass
class KVIOWorkspace:
    io_nums: torch.Tensor
    mr_ids: torch.Tensor
    block_ids: torch.Tensor
    mr_offsets: torch.Tensor
    storage_offsets: torch.Tensor
    block_lengths: torch.Tensor
    hash_table: torch.Tensor
    error_code: torch.Tensor
    wait_out: torch.Tensor


def create_workspace(device: torch.device | str, max_io: int = DEFAULT_MAX_IO) -> KVIOWorkspace:
    """Allocate stable descriptor storage before capture, never during replay."""
    if max_io <= 0 or max_io & (max_io - 1):
        raise ValueError("KVIO max_io must be a positive power of two")
    options = {"dtype": torch.int64, "device": device}
    return KVIOWorkspace(
        io_nums=torch.zeros(2, **options),
        mr_ids=torch.empty(max_io, **options),
        block_ids=torch.empty(max_io, **options),
        mr_offsets=torch.empty(max_io, **options),
        storage_offsets=torch.zeros(max_io, **options),
        block_lengths=torch.empty(max_io, **options),
        hash_table=torch.zeros((4 * max_io, 2), **options),
        error_code=torch.zeros(1, dtype=torch.int32, device=device),
        wait_out=torch.zeros(1, **options),
    )


def _byte_view(tensor: torch.Tensor) -> torch.Tensor:
    if not tensor.is_contiguous():
        raise ValueError("KVIO regions must be contiguous")
    return tensor.reshape(-1).view(torch.uint8)


class KVIOPrimitiveMock:
    """Plan and copy real payloads using the documented three-stage ABI.

    This instance owns a single in-flight workspace, not a process global MR
    registry. GET/PUT complete their copies on the submitting stream, so Wait
    is a same-stream completion marker. Call ``check_error`` at eager request
    boundaries before consuming results; it intentionally synchronizes.
    """

    def __init__(
        self,
        local_regions: tuple[torch.Tensor, ...],
        remote_pool: torch.Tensor,
        *,
        max_io: int = DEFAULT_MAX_IO,
        remote_address: int | None = None,
    ) -> None:
        if not local_regions or remote_pool.dtype != torch.uint8 or remote_pool.ndim != 1:
            raise ValueError("KVIO requires local MRs and a flat uint8 remote pool")
        self.remote_pool = _byte_view(remote_pool)
        self.local_regions = tuple(_byte_view(region) for region in local_regions)
        self.device = self.local_regions[0].device
        if any(region.device != self.device for region in self.local_regions):
            raise ValueError("KVIO mock regions must share one device")
        if remote_address is None and remote_pool.device != self.device:
            raise ValueError("KVIO CPU remote pools require a registered device address")
        if remote_address is not None and (not isinstance(remote_address, int) or remote_address <= 0):
            raise ValueError("KVIO mapped remote address must be a positive integer")
        self.workspace = create_workspace(self.device, max_io)
        self.max_io = max_io
        self._closed = False
        self._region_table = torch.tensor(
            [(region.data_ptr(), region.numel()) for region in self.local_regions],
            dtype=torch.int64,
            device=self.device,
        )
        options = {"dtype": torch.int64, "device": self.device}
        self._remote_address = torch.tensor([remote_address], **options) if remote_address is not None else None
        self._task_id = torch.ones(1, **options)
        self._model_id = torch.zeros(1, **options)
        self._pd_flag = torch.zeros(1, **options)
        self._get_opcode = torch.full((1,), GET_OPCODE, **options)
        self._put_opcode = torch.full((1,), MOCK_PUT_OPCODE, **options)

    def close(self, *, synchronize: bool = True) -> None:
        """Release descriptor registration references after their stream drained."""
        if self._closed:
            return
        if synchronize and self.device.type == "npu":
            torch.npu.synchronize(self.device)
        self._closed = True
        self.remote_pool = None
        self.local_regions = ()
        self._remote_address = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("KVIO primitive is closed")

    def _validate_plan(
        self,
        query: torch.Tensor,
        membership: torch.Tensor,
        prefix: torch.Tensor,
        table: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        host_key: torch.Tensor,
        host_value: torch.Tensor,
        ready: torch.Tensor,
        page_size: int,
        control: int,
        cores: int,
        key_mr_id: int,
        value_mr_id: int,
    ) -> tuple[int, int, int, int, int]:
        self._require_open()
        if query.ndim != 2 or query.shape[1] != TOPK or query.dtype != torch.int32 or query.shape[0] <= 0:
            raise ValueError("KVIO query must be nonempty int32 [rows, 2048]")
        rows = query.shape[0]
        width = control + 16
        if control not in (2080, 16384) or page_size <= 0 or cores <= 0:
            raise ValueError("KVIO requires valid control, page_size and cores")
        if (
            membership.ndim < 2
            or membership.dtype != torch.int16
            or membership.shape[0] != rows
            or membership.shape[-1] != width
            or membership.numel() != rows * width
            or ready.shape != membership.shape
            or ready.dtype != torch.int16
        ):
            raise ValueError("KVIO requires matching int16 membership and private ready plans")
        if torch._C._is_alias_of(ready, membership):
            raise ValueError("KVIO ready must not alias membership")
        if prefix.dtype != torch.int32 or prefix.numel() != rows:
            raise ValueError("KVIO prefix must be int32 with one entry per row")
        if table.dtype != torch.int32 or table.ndim != 2 or table.shape[0] != rows or table.shape[1] <= 0:
            raise ValueError("KVIO requires an int32 page table per row")
        for tensor in (query, membership, prefix, table, key, value, ready):
            if tensor.device != self.device or not tensor.is_contiguous():
                raise ValueError("KVIO plan tensors must be contiguous on the registered device")
        for tensor in (host_key, host_value):
            if (
                tensor.device.type != "cpu"
                or tensor.dtype != torch.int64
                or tensor.numel() != 2
                or not tensor.is_contiguous()
            ):
                raise ValueError("KVIO host metadata must be contiguous CPU int64 [offset, pages]")
        if key.ndim < 2 or (value.numel() and value.ndim < 2):
            raise ValueError("KVIO K/V must have row dimensions")
        k_bytes = key.shape[-1] * key.element_size()
        v_bytes = value.shape[-1] * value.element_size() if value.numel() else 0
        host_k, host_pages = host_key.reshape(-1).tolist()
        host_v = int(host_value.reshape(-1)[0])
        if host_k < 0 or host_v < 0 or host_pages <= 0 or not 0 < k_bytes <= 4096 or not 0 <= v_bytes <= 4096:
            raise ValueError("KVIO metadata and KV byte widths are invalid")
        planes = [(key, key_mr_id)]
        if v_bytes:
            planes.append((value, value_mr_id))
        for tensor, mr_id in planes:
            if not 0 <= mr_id < len(self.local_regions):
                raise ValueError("KVIO plane uses an unregistered MR")
            region = self.local_regions[mr_id]
            if tensor.data_ptr() != region.data_ptr() or tensor.numel() * tensor.element_size() != region.numel():
                raise ValueError("KVIO plane must match its registered MR")
        if v_bytes and key_mr_id == value_mr_id:
            raise ValueError("KVIO K/V must use different MRs")
        return host_k, host_v, host_pages, k_bytes, v_bytes

    def plan(
        self,
        query: torch.Tensor,
        membership: torch.Tensor,
        prefix: torch.Tensor,
        table: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        hostKey: torch.Tensor,
        hostValue: torch.Tensor,
        ready: torch.Tensor,
        pageSize: int,
        control: int,
        cores: int,
        *,
        key_mr_id: int = 0,
        value_mr_id: int = 1,
    ) -> torch.Tensor:
        """Produce a dense descriptor prefix; no payload is copied here."""
        geometry = self._validate_plan(
            query,
            membership,
            prefix,
            table,
            key,
            value,
            hostKey,
            hostValue,
            ready,
            pageSize,
            control,
            cores,
            key_mr_id,
            value_mr_id,
        )
        self.workspace.io_nums.zero_()
        self.workspace.error_code.zero_()
        ready.copy_(membership)
        arguments = (query, membership, prefix, table, key, ready, pageSize, control, key_mr_id, value_mr_id, *geometry)
        if self.device.type == "cpu":
            self._plan_cpu(*arguments)
        else:
            from vllm_ascend.ops.triton.kvio_mock import plan

            plan(self.workspace, *arguments)
        return ready

    def _plan_cpu(
        self,
        query: torch.Tensor,
        membership: torch.Tensor,
        prefix: torch.Tensor,
        table: torch.Tensor,
        key: torch.Tensor,
        ready: torch.Tensor,
        page_size: int,
        control: int,
        key_mr_id: int,
        value_mr_id: int,
        host_k: int,
        host_v: int,
        host_pages: int,
        k_bytes: int,
        v_bytes: int,
    ) -> None:
        ws = self.workspace
        source_plan = membership.reshape(query.shape[0], -1)
        consumer = ready.reshape_as(source_plan)
        count = dropped = 0
        for row in range(query.shape[0]):
            consumer[row, control + 7] = PRIVATE_PLAN
            pool, stride = int(source_plan[row, control + 4]), int(source_plan[row, control + 6])
            for rank in range(TOPK):
                position = control - TOPK + rank
                code, token = int(source_plan[row, position]), int(query[row, rank])
                if code >= 0 or token < 0 or token >= int(prefix.reshape(-1)[row]):
                    continue
                column = token // page_size
                page = int(table[row, column]) if column < table.shape[1] else -1
                slot = pool * stride - code - 1
                if (
                    pool < 0
                    or stride <= 0
                    or code == -32768
                    or not 0 <= page < host_pages
                    or not 0 <= slot < key.numel() * key.element_size() // k_bytes
                ):
                    ws.error_code.fill_(ERROR_INVALID)
                    continue
                planes = [(key_mr_id, host_k, k_bytes)]
                if v_bytes:
                    planes.append((value_mr_id, host_v, v_bytes))
                if count + len(planes) > self.max_io:
                    dropped += len(planes)
                    continue
                source = page * page_size + token % page_size
                for mr_id, remote_base, length in planes:
                    block_id = 2 * (count + 1)
                    ws.mr_ids[count] = mr_id
                    ws.block_ids[count] = block_id
                    ws.mr_offsets[count] = slot * length
                    ws.block_lengths[count] = length
                    slot_hash = block_id & (4 * self.max_io - 2)
                    ws.hash_table.reshape(-1)[2 * slot_hash : 2 * slot_hash + 4] = torch.tensor(
                        [block_id, remote_base + source * length, 0, 0],
                        dtype=torch.int64,
                    )
                    count += 1
                consumer[row, position] = -code
        ws.io_nums[0], ws.io_nums[1] = count, dropped
        if dropped:
            ws.error_code.fill_(ERROR_OVERFLOW)

    def get_put_batch(
        self,
        task_id: torch.Tensor,
        model_id: torch.Tensor,
        pd_flag: torch.Tensor,
        io_nums: torch.Tensor,
        opcode: torch.Tensor,
        mr_ids: torch.Tensor,
        block_ids: torch.Tensor,
        mr_offsets: torch.Tensor,
        storage_offsets: torch.Tensor,
        block_lengths: torch.Tensor,
        hash_table: torch.Tensor,
        error_code: torch.Tensor,
    ) -> torch.Tensor:
        """Copy only the device-selected dense prefix; storage_offsets is unused."""
        self._require_open()
        del task_id, model_id, pd_flag
        capacity = mr_ids.numel()
        descriptors = (mr_ids, block_ids, mr_offsets, storage_offsets, block_lengths)
        if capacity <= 0 or capacity & (capacity - 1):
            raise ValueError("KVIO descriptor capacity must be a positive power of two")
        if any(t.ndim != 1 or t.numel() != capacity or t.dtype != torch.int64 for t in descriptors):
            raise ValueError("KVIO descriptor planes must be equally sized one-dimensional int64 tensors")
        if hash_table.numel() != 8 * capacity or hash_table.dtype != torch.int64:
            raise ValueError("KVIO hash table must contain 8 * descriptor capacity int64 values")
        if io_nums.ndim != 1 or io_nums.dtype != torch.int64 or io_nums.numel() not in (1, 2):
            raise ValueError("KVIO io_nums must contain one or two int64 values")
        if error_code.dtype != torch.int32 or error_code.numel() != 1:
            raise ValueError("KVIO error_code must contain one int32 value")
        for tensor in (*descriptors, hash_table, io_nums, error_code, opcode):
            if tensor.device != self.device or not tensor.is_contiguous():
                raise ValueError("KVIO descriptor tensors must be contiguous on the registered device")
        if opcode.dtype != torch.int64 or opcode.numel() != 1:
            raise ValueError("KVIO opcode must contain one int64 value")
        if self.device.type == "cpu":
            self._copy_cpu(io_nums, opcode, mr_ids, block_ids, mr_offsets, block_lengths, hash_table, error_code)
        else:
            from vllm_ascend.ops.triton.kvio_mock import get_put_batch

            get_put_batch(
                self._region_table,
                self.remote_pool,
                io_nums,
                opcode,
                mr_ids,
                block_ids,
                mr_offsets,
                block_lengths,
                hash_table,
                error_code,
                remote_address=self._remote_address,
            )
        return error_code

    def _copy_cpu(
        self,
        io_nums: torch.Tensor,
        opcode: torch.Tensor,
        mr_ids: torch.Tensor,
        block_ids: torch.Tensor,
        mr_offsets: torch.Tensor,
        lengths: torch.Tensor,
        hash_table: torch.Tensor,
        error_code: torch.Tensor,
    ) -> None:
        if int(error_code.reshape(-1)[0]):
            return
        count, operation = int(io_nums.reshape(-1)[0]), int(opcode.reshape(-1)[0])
        if io_nums.numel() == 2 and int(io_nums.reshape(-1)[1]):
            error_code.fill_(ERROR_OVERFLOW)
            return
        if not 0 <= count <= mr_ids.numel() or operation not in (GET_OPCODE, MOCK_PUT_OPCODE):
            error_code.fill_(ERROR_INVALID)
            return
        copies: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index in range(count):
            mr_id, block_id = int(mr_ids[index]), int(block_ids[index])
            local_offset, length = int(mr_offsets[index]), int(lengths[index])
            slot = block_id & (hash_table.numel() // 2 - 2)
            hashed = hash_table.reshape(-1)[2 * slot : 2 * slot + 2]
            remote_offset = int(hashed[1])
            if (
                not 0 <= mr_id < len(self.local_regions)
                or block_id <= 0
                or block_id % 2
                or int(hashed[0]) != block_id
                or local_offset < 0
                or remote_offset < 0
                or length <= 0
            ):
                error_code.fill_(ERROR_INVALID)
                return
            local = self.local_regions[mr_id]
            if local_offset > local.numel() - length or remote_offset > self.remote_pool.numel() - length:
                error_code.fill_(ERROR_INVALID)
                return
            copies.append(
                (local[local_offset : local_offset + length], self.remote_pool[remote_offset : remote_offset + length])
            )
        for local, remote in copies:
            if operation == GET_OPCODE:
                local.copy_(remote)
            else:
                remote.copy_(local)

    def send_wait(self, task_id: torch.Tensor, io_nums: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Mark completion after this mock's same-stream copies, not a URMA quiet."""
        self._require_open()
        del task_id
        if (
            out.device != self.device
            or out.dtype != torch.int64
            or out.numel() != 1
            or not out.is_contiguous()
            or io_nums.device != self.device
            or io_nums.dtype != torch.int64
            or io_nums.ndim != 1
            or io_nums.numel() not in (1, 2)
            or not io_nums.is_contiguous()
        ):
            raise ValueError("KVIO Wait output must contain one device int64 value")
        out.copy_(io_nums.reshape(-1)[:1])
        return out

    def gather(
        self,
        query: torch.Tensor,
        membership: torch.Tensor,
        prefix: torch.Tensor,
        table: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        hostKey: torch.Tensor,
        hostValue: torch.Tensor,
        ready: torch.Tensor,
        pageSize: int,
        control: int,
        cores: int,
        *,
        key_mr_id: int = 0,
        value_mr_id: int = 1,
    ) -> torch.Tensor:
        self.plan(
            query,
            membership,
            prefix,
            table,
            key,
            value,
            hostKey,
            hostValue,
            ready,
            pageSize,
            control,
            cores,
            key_mr_id=key_mr_id,
            value_mr_id=value_mr_id,
        )
        self.transfer()
        return ready

    def transfer(self, opcode: int = GET_OPCODE) -> torch.Tensor:
        """Submit the existing plan and wait, preserving descriptor/error state."""
        if opcode not in (GET_OPCODE, MOCK_PUT_OPCODE):
            raise ValueError("KVIO mock transfer supports only GET and mock PUT")
        ws = self.workspace
        self.get_put_batch(
            self._task_id,
            self._model_id,
            self._pd_flag,
            ws.io_nums,
            self._get_opcode if opcode == GET_OPCODE else self._put_opcode,
            ws.mr_ids,
            ws.block_ids,
            ws.mr_offsets,
            ws.storage_offsets,
            ws.block_lengths,
            ws.hash_table,
            ws.error_code,
        )
        self.send_wait(self._task_id, ws.io_nums, ws.wait_out)
        return ws.error_code

    def check_error(self) -> None:
        """Synchronizing eager boundary check; do not call inside capture."""
        code = int(self.workspace.error_code.cpu().reshape(-1)[0])
        if code:
            raise RuntimeError(f"KVIO mock batch failed with error code {code}")
