# SPDX-License-Identifier: Apache-2.0
"""One immutable snapshot and bounded private Decode tails per exporter."""

import fcntl
import hashlib
import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

import torch
import yaml
from vllm.triton_utils import tl, triton


@triton.jit
def _map_pages(
    TABLE,
    IDS,
    RESULT,
    STRIDE: tl.constexpr,
    COLUMNS: tl.constexpr,
    PREFIX: tl.constexpr,
    TAIL: tl.constexpr,
    FIRST: tl.constexpr,
    POOLS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pool = tl.load(IDS + req).to(tl.int32) - 1
    scheduler = tl.load(TABLE + req * STRIDE + col, col < COLUMNS, -1)
    valid = (pool >= 0) & (pool < POOLS) & (scheduler > 0) & (col < PREFIX + TAIL)
    page = tl.where(col < PREFIX, 1 + col, FIRST + pool * TAIL + col - PREFIX)
    tl.store(RESULT + req * COLUMNS + col, tl.where(valid, page, -1), col < COLUMNS)


class SharedPrefixLayout:
    def __init__(self, manager, endpoint, dp_rank, pool_rank, pool_ranks):
        self.digest = os.environ["KVIO_SHARED_PREFIX_DIGEST"]
        run = os.environ["KVIO_SHARED_RUN_ID"]
        if not re.fullmatch(r"[0-9a-f]{64}", self.digest) or not re.fullmatch(r"[a-zA-Z0-9._-]{1,120}", run):
            raise ValueError("Shared Decode needs a SHA256 prompt digest and a unique run ID")
        self.page = manager.block_size
        self.tokens = int(os.environ["KVIO_SHARED_PREFIX_TOKENS"])
        self.tail = int(os.environ["KVIO_SHARED_TAIL_PAGES"])
        self.pools = manager.npu_pool_capacity
        if self.tokens <= 0 or self.tokens % self.page or self.tail <= 0:
            raise ValueError("Shared prefix must contain whole pages and each request needs private tail capacity")
        self.prefix = self.tokens // self.page
        if manager.max_model_len > self.tokens + self.page * self.tail:
            raise ValueError("Maximum model length exceeds the private tail allocation")
        if manager.tp_size != 1 or manager.sparse_kv_offload_config.keep_device_kv_cache:
            raise ValueError("Shared snapshot layout requires TP1 and snapshot-only Decode")
        self.first = 1 + self.prefix + pool_rank * self.pools * self.tail
        self.limit = self.first + self.pools * self.tail
        self.pages = 1 + self.prefix + pool_ranks * self.pools * self.tail
        endpoint = Path(endpoint)
        descriptor = endpoint.read_bytes()
        segments = yaml.safe_load(descriptor)["peers"][0]["jetties"][0]["segs"]
        if len(segments) != 1:
            raise ValueError("Shared prefix expects one exported memory segment")
        self.capacity = int(segments[0]["remote_size"])
        self.ready = endpoint.parent / f"prefix-{run}-{hashlib.sha256(descriptor).hexdigest()[:16]}.ready"
        self.lock = self.ready.with_suffix(".lock")
        self.written = None
        self.expected = {}
        self.rank = dp_rank

    def register(self, manager, geometry, arena_bytes):
        if arena_bytes > self.capacity:
            raise ValueError(f"Compact KV arena requires {arena_bytes} bytes, exporter has {self.capacity}")
        for plane in range(2):
            for layer in range(len(manager.offload_layer_names)):
                host = (manager.k_caches_cpu, manager.v_caches_cpu)[plane][layer]
                if host.numel():
                    self.expected[layer, plane] = host[0].numel() * host.element_size()
        self.signature = {
            "digest": self.digest,
            "tokens": self.tokens,
            "pages": self.pages,
            "tail_pages": self.tail,
            "pools": self.pools,
            "model": str(manager.vllm_config.model_config.model),
            "layers": list(manager.offload_layer_names),
            "planes": [[a[1], a[3]] for a in geometry],
            "arena_bytes": arena_bytes,
        }

    @contextmanager
    def snapshot(self, digest, tokens):
        if digest != self.digest or tokens != self.tokens:
            raise ValueError("Request snapshot differs from immutable shared prefix")
        # Workers using the same exporter share its lock and ready record.
        with self.lock.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self.ready.exists():
                record = json.loads(self.ready.read_text())
                if record["layout"] != self.signature:
                    raise RuntimeError("Previously published shared prefix has a different layout")
            else:
                self.written = set()
                try:
                    yield True
                    if self.written != self.expected.keys():
                        raise RuntimeError("Incomplete shared KV snapshot")
                    temporary = self.ready.with_suffix(f".{os.getpid()}.tmp")
                    temporary.write_text(json.dumps({"layout": self.signature, "owner_rank": self.rank}))
                    temporary.replace(self.ready)
                finally:
                    self.written = None
                return
        yield False

    def snapshot_ids(self, layer, plane, ids, payload):
        key = (layer, plane)
        if (
            self.written is None
            or key in self.written
            or key not in self.expected
            or len(ids) != self.prefix
            or payload.numel() * payload.element_size() != self.prefix * self.expected[key]
        ):
            raise ValueError("Invalid or unowned shared-prefix PUT")
        return list(range(1, self.prefix + 1))

    def table(self, table, ids):
        from vllm.forward_context import get_forward_context, is_forward_context_available

        rows = min(table.shape[0], ids.numel())
        cols = table.shape[1]
        key = (table.data_ptr(), ids.data_ptr(), rows, cols, table.stride(0))
        cache = None
        if is_forward_context_available():
            ctx = get_forward_context()
            cache = getattr(ctx, "_kvio_shared_pages", None)
            if cache is None:
                cache = ctx._kvio_shared_pages = {}
            if key in cache:
                return cache[key]
        result = torch.empty((rows, cols), dtype=torch.int32, device=table.device)
        if rows and cols:
            _map_pages[(rows, triton.cdiv(cols, 256))](
                table, ids, result, table.stride(0), cols, self.prefix, self.tail, self.first, self.pools, 256
            )
        if cache is not None:
            cache[key] = result
        return result
