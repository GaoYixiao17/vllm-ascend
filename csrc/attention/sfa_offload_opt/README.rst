SfaOffloadOpt integration
========================

Imported from ``itanfeng/vllm-ascend-csrc`` commit
``540c632ac0489b06be435ae871c90872e216a00a``. The source keeps separate
arch22 (A3) and arch35 (A5) kernels. This branch enables the new consumer
on A3 only; A5 engine integration remains pending.

A3 configuration
----------------

Use the existing sparse offload configuration with::

    "sparse_kv_offload_config": {
        "enabled": true,
        "lookup_backend": "fused_lookup_update",
        "attention_backend": "sfa_offload_opt"
    }

The default attention backend remains ``sfa_offload``. The optimized consumer
requires packed INT8 C8 KV, FP16/BF16 query, TopK 2048, and the existing
16384-control-offset fused Lookup plan. All other PD/offload prerequisites
continue to apply. The standard A3 build includes Lookup, both SFA consumers,
and their dependencies. No additional runtime environment variable is needed.

A3 changes relative to the imported implementation
-------------------------------------------------

* Device and mapped Host KV retain the existing 656-byte record. The kernel
  pads individual device reads into its internal 672-byte staging rows;
  Prolog, cache accounting, and snapshot layouts stay compatible.
* Pool ID and physical pool stride come from each token row's membership
  control area. Extra tail pages, reordered requests, and unequal MTP query
  counts do not depend on a compiled MTP factor.
* The tiling reserved field ``offDstPad1`` carries A3 storage bounds and row
  bytes (upper/lower 32 bits); it stays zero for A5. The tiling ABI stays 256B.
* Current KV is committed to the mapped Host pool when the Lookup descriptor
  requests it. Only the owning split/subblock writes each row.
* Empty TopK output and graph output padding are zeroed by the Torch wrapper.
  Padding is applied after the kernel, so the kernel cannot overrun its output.
* Compile-time A3 diagnostic environment overrides are excluded from the
  production CMake options. A3 uses non-relocatable loading like SfaOffloadC8;
  the existing A5 relocation option stays scoped to ascend950.

The arch35 compute path is retained, but its fixed geometry and 672-byte hot
pool still require a separate A5 adaptation before enabling it in the engine.
Do not replace its packed INT8 tensors with FP8 views on A3.

Validation
----------

Unit coverage lives in ``tests/ut/attention/test_sfa_kv_offload.py``,
``tests/ut/test_ascend_config.py``, and the DSA plan backend unit tests.
NPU regression coverage is in::

    tests/e2e/nightly/single_node/ops/singlecard_ops/test_sfa_offload_opt.py

It generates plans with the actual fused Lookup operator, compares both
attention consumers and their hot/Host side effects, checks dynamic pool
ordering, cold/warm/mixed misses, uneven MTP rows, empty TopK, FP16/BF16,
eager/Graph replay, and Meta shape/error behavior. It requires a working
MemFabric mapped Host allocator in the test environment.

Build and run::

    pip install -e . --no-deps --no-build-isolation
    pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/test_sfa_offload_opt.py

The operator comparison tolerance is numerical, not bitwise. End-to-end
output repeatability and performance need separate real-model validation.

P34 update (2026-11-03)
-----------------------

The imported tag is ``sfa-opt-p34-final``. The A3 path retains the upstream
three-stage KVQ pipeline, batched dequantization/writeback, route windows,
phase-C merge and reduced synchronization. Physical framework rows remain
656B; stage rows remain 672B. Pair-copy byte strides and hot writeback lengths
respect that distinction. A Host load at the last mapped row uses an exact
656B copy with padding instead of reading 16 bytes past the allocation.

Current-KV commit has one owner per query row, split and head group. The
existing ``offDstPad1`` storage-geometry contract is preserved; upstream
phase-C skip diagnostics and runtime tiling environment overrides are not
enabled in production. A5 engine integration remains pending.

The framework already expands MTP queries into independent token rows.
``ASU_MTP_LEVEL=0`` therefore describes the standalone tiler's row format,
not the engine's speculative decoding setting (which may still be MTP3).
Importing the upstream default of 3 unchanged would divide the per-row
TopK of 2048 by four and silently omit three quarters of the selected KV.

KVQ hot-cache writeback uses an explicit MTE2-to-MTE3 dependency: waiting
on the vector dependency alone does not order the independent MTE3 consumer.
The unsplit path keeps conservative UB reuse and metadata fences. Entirely
invalid query rows commit current KV and produce zeros without entering the
repeated all-masked online-softmax update path; unused cross-core credits
are drained as well.
