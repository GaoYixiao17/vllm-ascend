# Fused Gather over a remote URMA pool

Branch `dsa-offload-develop-kvio-ubc-fuse` starts at the local DRAM branch
`3af8c14f7`. It does not import the old UBC model/runtime adapter chain.

The mapped ACLNN `dsa_kv_gather` and native URMA kernel instantiate the same
`dsa_kv_gather_impl.h`. Miss compaction, page-table lookup and destination slots
remain inside Gather. URMA generates WQEs directly into bounded per-AIV SQ
windows and drains each published window before publishing its ready routes.
There are no intermediate GM descriptor arrays or separate device miss planner
in this path. Zero misses issue no WQEs. A second stream-ordered kernel joins
per-AIV status, latches failures, and invalidates the whole ready plan on failure.
No cross-AIV spin barrier is used. READs exceeding 576 bytes are split; queues
retain their sequence/owner generation across calls and Graph replays.

The RA/HCCP registration, queue ownership, endpoint parsing and standalone
GET/PUT support are selectively reused from `65ba1fa7e:csrc/kvio_urma`. They do
not use NIDS handles or HCOMM endpoint handshakes. The old logical Gather entry
is retained for standalone transport consumers; the new fused entry does not
call it. `UrmaGatherPool` owns persistent regions, fixed queues, stream events,
and a constant-size workspace. The Torch extension retains their storage.

## Build and call

Build against the deployed CANN, PyTorch and torch_npu versions:

```bash
bash csrc/kvio_urma/build.sh "$ASCEND_HOME_PATH" /private/run/native
MAX_JOBS=2 python csrc/kvio_urma/torch_extension/setup.py build_ext \
  --build-lib /private/run/python --build-temp /private/run/binding
```

Place `/private/run/python` on `PYTHONPATH`. Initialize once outside capture:

```python
from vllm_ascend.ops.urma_gather import RemotePlane, UrmaGatherPool

pool = UrmaGatherPool(
    [key, value], library=library, kernel=kernel, endpoint=endpoint,
    device_name=device_name, remote_bytes=remote_bytes, aivs=8, window=16,
)
remote_key = RemotePlane(key_offset, remote_pages)
remote_value = RemotePlane(value_offset, remote_pages)
pool(query, membership, prefix, table, key, value,
     remote_key, remote_value, ready, page_size, control, cores)
```

For packed KV, register only `key`, pass the existing empty NPU value tensor,
and use `remote_value=None`. Remote planes are explicit byte offsets/page counts,
not Host pointers or shape-based backend detection. `cores` must be positive;
queue count is fixed by `aivs` at initialization. Region views must exactly
match the registered logical regions. Mapped Host callers keep using the
existing `torch.ops._C_ascend.dsa_kv_gather` interface.

Warm up on the capture stream, capture the same call with `torch.npu.graph`,
then use `pool.replay(graph)` for event-ordered queue/workspace ownership.
Call `pool.check()` at a host boundary. Reset/retire all captured graphs before
`pool.close()`. Keep the pool, endpoint exporter and registrations alive for all
submitted work. A timeout does not cancel NIC DMA: a failed pool must remain
quarantined pending a documented provider recovery procedure.

## Reproduce operator validation

Use a **new dedicated** 32 MiB exporter; this test overwrites its entire pool.
Never use a model's live endpoint. Exporter source is `host_server.c` here and
comes from the previously validated node05 experiment.

```bash
gcc -O2 -Wall -Wextra -Werror -I/usr/include/ub/umdk/urma \
  benchmarks/ubc_fuse/host_server.c -lurma -o /private/run/host_server
/private/run/host_server HOST_UDMA HOST_IP PORT /private/run/endpoint.yaml 33554432
python benchmarks/ubc_fuse/validate.py \
  --server HOST_IP --port PORT --endpoint /private/run/endpoint.yaml \
  --library /private/run/native/libkvio_urma.so \
  --kernel /private/run/native/kernel.o --urma-device NPU_UDMA \
  --output /private/run/validation.json
```

The exporter exits after QUIT or client disconnect. Restart it and use a fresh
endpoint before a new run. Host and NPU UDMA names are different namespaces:
node05 physical card 7 used NPU `udmac0d0e2`, Host `udmac0d1e2`.

The test uploads patterned KV through real native PUT, then compares fused
Gather to a CPU byte oracle, including untouched local allocations, ready
routes and CRC of the complete remote pool. Cases cover 655/656B packed KV,
576/64B and 1024/128B planes, 1/3 query rows, scattered pages, 0/1/17/255/2048
misses, Eager, dynamic Graph replay and 40 consecutive replays crossing SQ/CQ
ring boundaries. Pre-existing sticky-error injection checks no new DMA and
whole-plan invalidation. It does not inject link failure or outstanding DMA.

These are operator and lifecycle-contract tests. Automatic model-manager
configuration, snapshot ingress/tail writeback integration, complete model
Decode, matching HBM/MemFabric timing and prefetch overlap remain separate work.
Both existing prefetch options and the local DRAM model path are preserved.
