# sfa_offload

`torch.ops._C_ascend.sfa_offload` is the common decode consumer for the
`turbo_lookup` and `fused_lookup_update` backends. It supports packed INT8 KV
(C8), packed FP8 E4M3FN KV on A5, FP16 KV and BF16 KV (C16).

The operator reads resident KV from HBM, overlaps historical misses with sparse
attention, installs KV into safe cache slots and writes the current KV to Host
storage. Tokens without a safe slot are read from Host into a private attention
tile. They must never be read from a shared fallback slot.

## Inputs

| Input | Layout / purpose |
| --- | --- |
| `query` | TND query; combined 576-wide query for C8, 512-wide query for C16 |
| `kv_cache` | Contiguous `[blocks, page_size, width]` hot cache |
| `host_kv_cache` | Contiguous MemFabric mapped Host KV in the same dtype and page layout |
| `topk_indices` | INT32 `[query_rows, 2048]` logical tokens |
| `membership` | INT16 external Lookup plan, including its control descriptors |
| `block_table`, `block_status` | Hot cache route and state from Lookup |
| `host_block_table` | INT32 per-query Host page table |
| `actual_seq_lengths_query` | INT32 cumulative query lengths |
| `actual_seq_lengths_kv` | INT32 visible logical KV lengths |
| `stable_prefix_lens` | INT32 historical prefix boundary |
| `scale_value` | Attention scaling factor |
| `query_rope`, `kv_cache_rope`, `host_kv_cache_rope` | Separate 64-wide C16 RoPE tensors |
| `resident_indices`, `resident_seq_lengths` | C8 resident physical indices and lengths |
| `membership_control_offset` | Shared plan control offset: compact 2080 or legacy 16384 |
| `output_tokens` | Output row count including Graph padding; zero means query row count |

C8 KV rows use the existing packed 656-byte layout: 512 INT8 or FP8 E4M3FN values,
64 query-dtype RoPE values (BF16 in the validated model) and four FP32
dequantization scales. C16 stores the
512-wide KV and 64-wide RoPE separately. Ordinary CPU allocation is insufficient:
Host storage must be mapped for device access and remain alive during replay.

FP8 E4M3FN retains its dtype through the wrapper and ACL dispatch; it is not
reinterpreted as quantized INT8. The A5/arch35 specialization accepts FP16 or
BF16 queries, per-tile key/value quantization mode 2, combined scale mode 1,
128-element tiles, 64-wide RoPE and TopK 2048. These layout and quantization
checks remain unchanged. E5M2 and other FP8 variants are not exposed by this
wrapper. A3 remains subject to the tiling implementation's INT8-only C8 check.
Wrapper/meta contract tests do not establish numerical or Graph correctness;
those require an A5 run with mapped Host memory and the matching OPP artifact.

The standalone A5 check uses a real Prefill snapshot and the same bundled
full-HBM attention binding as the model (including its LSE-output ABI):

```bash
python benchmarks/sparse_kv_offload/a5/probes/validate_standard_fp8_attention.py \
  --snapshot /path/to/capture/rank0/layer000.pt --result /tmp/sfa-fp8.json
```

It checks compact and legacy plans, resident hits, Host misses, resident install
and current-token commit in Eager and Graph replay. `--library` optionally loads
an isolated rebuilt binding. Preserve the existing vendor search path when
adding its matching C8 OPP. This checks the operator, not model-output parity.

On 2026-11-15, this probe passed all 24 checks in node05's `test` container,
using MemFabric 1.3 built for CANN 9.1 and an isolated C8 OPP built from this
source. Both plan layouts had zero maximum absolute difference from the model's
full-HBM attention operator; installed and committed bytes also matched. The
artifact set is `node5-hbm-memfabric-20261115`. These operator results do not
replace the separate full-model Decode comparison.
The subsequent GLM-5.3 DP8 Graph test matched the HBM reference's 512 target
tokens, but MTP acceptance fell to about 7.1 percent on DP 1/4/6 versus 75.8
percent for HBM. A 160-token check retained the same 90 accepted drafts on those
ranks, making the first completed tail block a priority for further auditing.
The cause is not established; model MTP and performance acceptance remain open.

## Output and mutations

Returns one attention tensor `[output_rows, query_heads, 512]` in the query dtype.
The output padding is initialized by the compute kernel.

Hot KV, Host KV, membership, block table, block status and both KV RoPE tensors
are declared mutable in the Torch schema. Host writeback ownership and current
token positions come from the existing plan descriptors. Query tensors are read
only. The caller must wait for any prior Gather before consumption and preserve
the existing Maintain ordering.

## Implementation

Dispatch uses the cache dtype, without reading tensor values or synchronizing
the device. C8 and C16 have independent native compute specializations under
this directory. Each call launches one operator, profiled as `SfaOffloadC8`
or `SfaOffloadC16`. The original `KvQuantSparseFlashAttention` and
`FusedSparseAttentionOverlap` sources and interfaces retain the official
implementation from commit `8a4f795e92c21401b8ab8dea29830deb272af719`.

For selective native builds, use `ASCEND_OP_NAME=sfa_offload` to include both
cache dtype specializations.

This interface unification alone does not imply a kernel speedup. Native kernel
changes require separate numerical, persistent-state and performance validation.
The CPU lookup backend retains its original interface and graph path.
