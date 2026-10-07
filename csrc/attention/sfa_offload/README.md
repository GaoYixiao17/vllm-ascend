# sfa_offload

`torch.ops._C_ascend.sfa_offload` is the common decode consumer for the
`turbo_lookup` and `fused_lookup_update` backends. It supports packed INT8 KV
(C8), FP16 KV and BF16 KV (C16).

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
| `membership_control_offset` | Shared external plan control offset; must be 16384 |
| `output_tokens` | Output row count including Graph padding; zero means query row count |

C8 KV rows use the existing packed 656-byte layout: 512 INT8 values,
64 BF16 RoPE values and four FP32 dequantization scales. C16 stores the
512-wide KV and 64-wide RoPE separately. Ordinary CPU allocation is insufficient:
Host storage must be mapped for device access and remain alive during replay.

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
