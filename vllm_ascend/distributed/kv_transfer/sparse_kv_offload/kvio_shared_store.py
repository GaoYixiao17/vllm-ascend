# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""One file-backed cold segment shared by TP workers, without MemFabric.

Each NPU registers its own virtual mapping of the same physical CPU pages.
Callers must drain device work and release borrowed tensor views before close.
While the file is linked, peers detach before the owner. After all workers
attach and the owner unlinks it, mappings may detach in any order.
"""

import ctypes
import fcntl
import mmap
import os
import struct
from contextlib import nullcontext
from pathlib import Path
from typing import Protocol

import torch

_MAGIC = b"KVIOv1\0\0"
_HEADER = struct.Struct("<8sQQQ")
_HEADER_BYTES = mmap.PAGESIZE
_HOST_REG_MAPPED = 2


class HostMapping(Protocol):
    def register(self, address: int, size: int) -> int: ...

    def unregister(self, address: int) -> None: ...


class _ACLHostMapping:
    """Lazy ACL binding; initialization runs only after the worker sets device."""

    def register(self, address: int, size: int) -> int:
        import acl

        code = acl.rt.host_register_v2(address, size, _HOST_REG_MAPPED)
        if code:
            raise RuntimeError(f"KVIO shared host registration failed: {code}")
        try:
            device_address, code = acl.rt.host_get_device_pointer(address, 0)
            if code or not device_address:
                raise RuntimeError(f"KVIO shared device mapping failed: {code}")
            return int(device_address)
        except BaseException:
            acl.rt.host_unregister(address)
            raise

    def unregister(self, address: int) -> None:
        import acl

        code = acl.rt.host_unregister(address)
        if code:
            raise RuntimeError(f"KVIO shared host unregister failed: {code}")


class KVIOSharedStore:
    """Owned mmap, CPU byte view and process-local NPU mapping registration."""

    def __init__(self) -> None:
        raise TypeError("Use KVIOSharedStore.create or KVIOSharedStore.attach")

    @classmethod
    def create(cls, path, nbytes: int, device="cpu", *, mapping: HostMapping | None = None):
        return cls._open(path, nbytes, torch.device(device), True, mapping)

    @classmethod
    def attach(cls, path, nbytes: int, device="cpu", *, mapping: HostMapping | None = None):
        return cls._open(path, nbytes, torch.device(device), False, mapping)

    @classmethod
    def _open(cls, path, nbytes, device, owner, mapping):
        if not isinstance(nbytes, int) or nbytes <= 0:
            raise ValueError("KVIO shared segment size must be positive")
        if device.type not in ("cpu", "npu"):
            raise ValueError("KVIO shared store supports only CPU and NPU devices")
        path = Path(path)
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if owner else 0)
        fd = os.open(path, flags, 0o600)
        aligned = (nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE
        region, buffer, address, registered = None, None, 0, False
        mapper = mapping if mapping is not None else (_ACLHostMapping() if device.type == "npu" else None)
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            if owner:
                os.ftruncate(fd, _HEADER_BYTES + aligned)
                leases = 0
            else:
                raw = os.pread(fd, _HEADER.size, 0)
                if len(raw) != _HEADER.size:
                    raise ValueError("KVIO shared segment header is incomplete")
                magic, stored_size, stored_aligned, leases = _HEADER.unpack(raw)
                if magic != _MAGIC or stored_size != nbytes or stored_aligned != aligned or not leases:
                    raise ValueError("KVIO shared segment header/size does not match the attachment")
                if os.fstat(fd).st_size != _HEADER_BYTES + aligned:
                    raise ValueError("KVIO shared segment file size does not match the header")
            region = mmap.mmap(
                fd, aligned, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE, offset=_HEADER_BYTES
            )
            buffer = torch.frombuffer(region, dtype=torch.uint8, count=nbytes)
            address = ctypes.addressof(ctypes.c_ubyte.from_buffer(region))
            with torch.npu.device(device) if device.type == "npu" else nullcontext():
                device_address = mapper.register(address, aligned) if mapper is not None else address
            registered = mapper is not None
            os.pwrite(fd, _HEADER.pack(_MAGIC, nbytes, aligned, leases + 1), 0)
            result = object.__new__(cls)
            result.path, result.nbytes, result.device = path, nbytes, device
            result.cpu_buffer, result.device_address = buffer, device_address
            result._fd, result._region, result._owner = fd, region, owner
            result._mapping, result._host_address = mapper, address
            result._aligned_bytes, result._closed = aligned, False
            return result
        except BaseException:
            if registered:
                mapper.unregister(address)
            buffer = None
            if region is not None:
                region.close()
            os.close(fd)
            if owner:
                path.unlink(missing_ok=True)
            raise
        finally:
            # Closing an fd also releases its flock after an initialization error.
            if "result" in locals():
                fcntl.flock(fd, fcntl.LOCK_UN)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def tensor(self) -> torch.Tensor:
        if self._closed:
            raise RuntimeError("KVIO shared store is closed")
        return self.cpu_buffer

    @property
    def is_owner(self) -> bool:
        return self._owner

    @property
    def audit_identity(self) -> dict[str, int]:
        """Identify physical backing even after the shared path was unlinked."""
        stat = os.fstat(self._fd)
        return {
            "st_dev": stat.st_dev,
            "st_ino": stat.st_ino,
            "size": stat.st_size,
            "payload_bytes": self.nbytes,
            "device_address": self.device_address,
            "host_address": self._host_address,
        }

    def close(self, *, unlink: bool = True) -> None:
        """Drain and detach; a linked file requires peers to detach before owner."""
        if self._closed:
            return
        fd = self._fd
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            magic, size, aligned, leases = _HEADER.unpack(os.pread(fd, _HEADER.size, 0))
            if self._owner and leases != 1 and self.path.exists():
                raise RuntimeError("KVIO shared owner cannot close before all peers detach")
            with torch.npu.device(self.device) if self.device.type == "npu" else nullcontext():
                if self.device.type == "npu":
                    torch.npu.synchronize(self.device)
                if self._mapping is not None:
                    self._mapping.unregister(self._host_address)
            os.pwrite(fd, _HEADER.pack(magic, size, aligned, leases - 1), 0)
            self.cpu_buffer = None
            self._region.close()
            self._closed = True
            if self._owner and unlink:
                self.path.unlink(missing_ok=True)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
        if self._closed:
            os.close(fd)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
