# UBC fused Gather validation — 2026-11-17

## Source and implementation

- Branch: `dsa-offload-develop-kvio-ubc-fuse`, based directly on
  `origin/dsa-offload-develop-kvio` at `3af8c14f76499739abd1f93f83bb8f3bd5b3814d`.
- Worktree: `/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/source`.
- Mapped and URMA Gather share `dsa_kv_gather_impl.h`. URMA compacts misses,
  resolves pages/slots, emits bounded SQ windows and drains CQ inside Gather.
  A second completion kernel joins per-AIV error cells and sanitizes failed
  ready plans. No global spin barrier, NIDS handles, intermediate GM descriptor
  pipeline, or HCOMM handshake is required by this entry.
- Native RA/HCCP lifecycle, standalone GET/PUT and companion infrastructure are
  selectively reused from `65ba1fa7e`; no old UBC model/runtime adapter chain is
  imported. Existing local DRAM and prefetch configuration is preserved.
- Public entry: `UrmaGatherPool` / `RemotePlane` in
  `vllm_ascend/ops/urma_gather.py`; explicit persistent pool ownership and remote
  byte addressing, with event-ordered eager/Graph queue ownership.
- Reproduction: `benchmarks/ubc_fuse/README.md` and `validate.py`.

## Hardware and artifacts

Final hardware validation ran in the original **node05 `kvio-test`** container,
CANN 9.1.0, Python 3.12, torch 2.10.0+cpu, torch_npu 2.10.0.post4. Physical card
7 was logical card 0. Its NPU UDMA was `udmac0d0e2`; the dedicated 32 MiB Host
exporter used `udmac0d1e2`, port 29989. Existing model services were not stopped.
The exporter was terminated normally by the validation client's QUIT command.
The first build used the isolated CPU builder; final mapped ACLNN build and all
reported final hardware/CPU checks used `kvio-test`. No global wheel or OPP
installation was replaced.

All following evidence paths are relative to
`/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117`:

| Check | Result | Evidence |
| --- | --- | --- |
| Native library/kernel and four C++ contracts | Passed | `build-native.log`, `native/` |
| Explicit-context Torch companion | Build passed | `build-binding.log`, `python/` |
| Original mapped ACLNN Gather fresh build | Passed, exit 0 | `build-mapped.log`, `build-mapped.exit` |
| Public interface CPU contracts | 8 passed | `cpu-tests.log` |
| Fused URMA operator / public pool | 78 passed, exit 0 | `validation-final.json`, `validation-final.log`, `validation-final.exit` |
| Changed Python Ruff 0.14.0 | Check and format passed | Executed in `kvio-test` |
| Complete `format.sh ci` | Unavailable: pre-commit missing | `format-ci.log`, `format-ci.exit` |

Hardware fixtures cover packed 655/656B, 576/64B and 1024/128B planes, 1/3 query
rows, reverse/scattered page mapping, 0/1/17/255/2048 misses, full local-buffer
payload/guard comparison, immutable membership, private ready routes, real
initialization PUT and CRC of the whole remote pool. Graph tests change active
miss count at stable addresses; 40 additional replays exercise queue ring
wraparound. Pre-existing sticky-error injection verifies no new local writes,
whole-plan invalidation and failure retention after per-batch error reset.
It does not induce outstanding DMA, link loss or cancellation.

Earlier test setup failures were resolved: card7 needed the physical-NPU UDMA
mapping above; NPU test inputs use INT32 arange/neg before conversion to INT16.
Only final successful files above constitute the reported acceptance.

Artifact SHA-256 values are in `artifact-manifest.json` outside Git. Endpoint
exports, registration keys, binaries and model data are not committed.

## Remaining integration and acceptance

This is the synchronous fused **operator/pool** implementation, not a completed
model backend switch. The local-DRAM model manager does not automatically create
or bind the remote pool. Model snapshot ingress, historical tail GET / accepted
PUT integration, step-boundary failure checks and captured-graph retirement must
be connected before a full model run can use this operator. Full Decode,
HBM/MemFabric matched performance, kernel trace, prefetch overlap, real link-loss
recovery and provider guarantees for outstanding-DMA teardown remain pending.
Do not interpret these operator tests as full-model or performance acceptance.
