# Layerwise and Sparse KV Cache Offloading Guide

This guide explains how to configure:

- Layerwise KV cache offloading during the Prefill phase
- Sparse KV cache offloading during the Decode phase
- Combining both features in a disaggregated Prefill/Decode deployment

For the underlying architecture and implementation details, see
[Layerwise and Sparse KV Cache Offloading Design](../../developer_guide/Design_Documents/layerwise_and_sparse_kv_cache_offloading.md).

## Supported Models

The combined deployment currently supports the following sparse-attention
model families:

- [GLM-5.1](../../tutorials/models/GLM5.md)
- [GLM-5.2](../../tutorials/models/GLM5.2.md)
- [DeepSeek-V3.2](../../tutorials/models/DeepSeek-V3.2.md)

Other sparse-attention models have not been validated.

## 1. Install Dependencies

The installation steps are grouped by hardware. A3 and 950PR&950DT Products are supported.
On 950PR&950DT Products nodes, set the MemFabric transfer protocol to `device_urma` as described
in sections 2 and 3.

### Prefill Build Dependencies

=== "A3 series"

    Prefill requires MemFabric Hybrid and Memcache Hybrid. Install them in this
    order.

    #### MemFabric Hybrid

    Install MemFabric Hybrid release 1.2 on every Prefill node. This release
    requires NPU driver `25.5.1` or later.

    ```bash
    pip uninstall -y memfabric_hybrid
    git clone -b release/1.2 https://gitcode.com/Ascend/memfabric_hybrid.git
    cd memfabric_hybrid
    bash script/build_and_pack_run.sh
    bash output/memfabric_hybrid-1.2.0_linux_aarch64.run
    ```

    #### Memcache Hybrid

    Install Memcache Hybrid after MemFabric Hybrid:

    ```bash
    git clone https://gitcode.com/Ascend/memcache.git
    cd memcache
    git submodule update --recursive --init
    git -c submodule.3rdparty/memfabric_hybrid.branch=release/1.2 \
        submodule update --remote --recursive 3rdparty/memfabric_hybrid
    bash script/build_and_pack_run.sh --build_mode RELEASE
    bash output/memcache_hybrid-*_linux_aarch64.run
    ```

    Configure `mmc-meta.conf`:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_HOST>:5000
    ock.mmc.meta_service.config_store_url = tcp://<CONFIG_STORE_HOST>:6000
    ock.mmc.meta.lease_ttl_ms = 30000
    ock.mmc.log_level = error
    ```

    Configure `mmc-local.conf` on every Prefill node:

    ```ini
    ock.mmc.meta_service_url = tcp://<META_HOST>:5000
    ock.mmc.local_service.config_store_url = tcp://<CONFIG_STORE_HOST>:6000
    ock.mmc.log_level = error
    ock.mmc.local_service.world_size = 256
    ock.mmc.local_service.protocol = device_sdma
    ock.mmc.local_service.dram.size = 10GB
    ```

    The two files must use the same MetaService endpoint. The LocalService
    Config Store endpoint must match the MetaService Config Store endpoint.

    - Set `world_size` to the maximum supported LocalService rank count.
    - Use `device_sdma` with HCCS.
    - Set `dram.size` to at least the total KV cache size required by the target
      sequence length and concurrency divided by the number of Prefill ranks.
      Round the result up to a whole GiB.

    > **Note:** The configuration paths below assume Python 3.11.10. If you use
    > another Python version, replace the Python installation and
    > `site-packages` directories with those of the active environment. Locate
    > its `site-packages` directory with:
    >
    > `python -c "import site; print(site.getsitepackages())"`

    Start MetaService in a separate process:

    ```bash
    source /usr/local/memcache_hybrid/set_env.sh
    source /usr/local/memfabric_hybrid/set_env.sh
    export MMC_META_CONFIG_PATH=/usr/local/python3.11.10/lib/python3.11/site-packages/memcache_hybrid/latest/config/mmc-meta.conf
    python -c "from memcache_hybrid import MetaService; MetaService.main()"
    ```

    Prepare every Prefill node before starting vLLM:

    ```bash
    source /usr/local/memcache_hybrid/set_env.sh
    source /usr/local/memfabric_hybrid/set_env.sh
    export MMC_LOCAL_CONFIG_PATH=/usr/local/python3.11.10/lib/python3.11/site-packages/memcache_hybrid/latest/config/mmc-local.conf
    export MEMFABRIC_HYBRID_EXTEND_LIB_PATH=/usr/local/memfabric_hybrid/1.2.0/aarch64-linux/lib64
    export PYTHONHASHSEED=0
    ```

### Decode Build Dependencies

=== "A3 series"

    > **Important:** MemFabric Hybrid release 1.2 must be installed on both
    > Prefill and Decode nodes. Memcache Hybrid is required only on Prefill.

    Use the same MemFabric Hybrid build and installation commands shown above.
    Decode also requires Clang and OpenMP. Prepare every Decode node:

    ```bash
    source /usr/local/memfabric_hybrid/set_env.sh
    export MEMFABRIC_HYBRID_EXTEND_LIB_PATH=/usr/local/memfabric_hybrid/1.2.0/aarch64-linux/lib64
    clang --version
    ls "$(clang --print-resource-dir)/include/omp.h"
    ```

    If Clang or OpenMP is missing:

    ```bash
    apt-get update
    apt-get install -y clang libomp-dev
    ```

    If the image provides a specific Clang version, install the matching OpenMP
    package, for example `libomp-17-dev` for Clang 17.

## 2. Layerwise KV Cache Offload on Prefill

Use this mode on a dedicated Prefill node with:

- `kv_role: "kv_producer"`;
- the Memcache backend;
- an MLA, SFA, or DSA attention backend; and
- eager execution.

For a combined deployment, Prefill TP must be greater than or equal to Decode
TP and divisible by it.

Add the following options to the Prefill launch command. `MultiConnector` lets
`AscendStoreConnector` offload layer buffers to Memcache while
`SfaRemoteD2HConnector` exposes the same buffers to Decode:

```bash
--enforce-eager \
--kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
        "connectors": [
            {
                "kv_connector": "SfaRemoteD2HConnector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {
                    "transfer_backend": "memfabric"
                }
            },
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": "kv_producer",
                "kv_connector_extra_config": {
                    "backend": "memcache",
                    "use_layerwise": true,
                    "layerwise_num_shared_buffers": 3,
                    "layerwise_independent_layers": [0]
                }
            }
        ]
    }
}'
```

Do not set `sparse_kv_offload_config` on Prefill. The
`AscendStoreConnector` entry uses the following buffer options:

| Parameter | Description |
| :--- | :--- |
| `layerwise_num_shared_buffers` | Number of reusable NPU buffers. Start with two to four and tune for memory and transfer bandwidth. |
| `layerwise_independent_layers` | Layers that keep dedicated buffers. The default is `[0]`; `"all"` disables cross-layer reuse. |

The `SfaRemoteD2HConnector` entry accepts the following options:

| Parameter | Description |
| :--- | :--- |
| `transfer_backend` | Transfer backend. `memfabric` is the only supported value. |
| `memfabric_transfer_protocol` | MemFabric data-path protocol: `sdma` (default) and `device_rdma` for A3 series, `device_urma` for 950PR&950DT Products. Must be set to the same value on Prefill and Decode. Invalid values abort startup. |

The following log confirms that buffer reuse is enabled:

```text
Layerwise KV cache reuse merged ... descriptors into ... descriptors using ... buffer assignments.
```

## 3. Sparse KV Cache Offload on Decode

Requirements:

- use disaggregated Prefill/Decode deployment;
- enable the feature only on Decode; and
- use Model Runner V1.

Add the following options to the Decode launch command:

```bash
--additional-config '{
    "sparse_kv_offload_config": {
        "enabled": true,
        "topk_buffer_size": 4096,
        "dram_size_per_dp_GB": 128
    }
}' \
--kv-transfer-config '{
    "kv_connector": "SfaRemoteD2HConnector",
    "kv_role": "kv_consumer",
    "kv_port": 20050,
    "kv_connector_extra_config": {
        "transfer_backend": "memfabric",
        "use_layerwise": true
    }
}'
```

On Decode, reserve
`decode_data_parallel_size * decode_tensor_parallel_size` consecutive ports
starting from `kv_port`.

On 950PR&950DT Products nodes, add `"memfabric_transfer_protocol": "device_urma"` to
`kv_connector_extra_config` on both Prefill and Decode.

| Parameter | Description |
| :--- | :--- |
| `topk_buffer_size` | Device hot-buffer size. It must be at least `index_topk` and divisible by `block_size`. Twice `index_topk` is a practical starting point. |
| `dram_size_per_dp_GB` | Host memory reserved per DP rank. It must hold the full KV cache. TP ranks share this pool. |
| `keep_device_kv_cache` | Debug-only option that retains the full device KV cache. Keep it `false` in production. |
| `lookup_backend` | `"turbo_lookup"` (default; up to 16K persistent slots per request, separate Maintain), `"cpu"` (explicit opt-in), or `"fused_lookup_update"` (10K persistent slots, metadata updates inside Lookup). The NPU backends share offload SFA consumption and select their A3/A5 kernels by SoC. |
| `async_maintain` | `turbo_lookup` only; defaults to `false`. Overlap metadata maintenance with fused attention, joining at the end of each IndexShare group before slots can be reused. |
| `prefetch_indexshare_kv` | NPU Lookup only; defaults to `false`. Prefetch each IndexShare follower's historical misses on an auxiliary stream and wait for that layer's payload before attention. Each layer gathers its own KV using the owner's unchanged miss plan. |
| `enable_prefetch_with_hidden_states` | `turbo_lookup` only; defaults to `false`. Predict the next IndexShare leader's historical TopK and Gather its KV on auxiliary streams. Currently supports GLM-5.2 W4A8/W8A8 prediction coefficients. When exact follower prefetch is enabled, the predicted leader Gather waits for the previous group’s last follower Gather. |
| `prefetch_top_k` | Predicted TopK candidate budget per prediction query, from 1 to 2048; defaults to 2048. Lookup determines actual misses within this budget. |

Fused KV gathering and sparse attention are enabled automatically for sparse
Decode offload; no separate overlap option is needed. Both NPU Lookup backends
write current KV back to Host inside their offload SFA. C8 copies the complete
packed row (KV, RoPE, and scales); C16 copies KV and RoPE. Only TP0 writes
the shared Host pool. The CPU writeback path is unchanged.

### NPU Turbo Lookup Backend

A3 and A5 select their vector/SIMT kernels by SoC.
To select the Lookup backend, add `"lookup_backend": "turbo_lookup"` to
`sparse_kv_offload_config`. It requires `index_topk=2048`,
`max_model_len <= 131072`, and zero to three speculative tokens. Existing
Decode-only deployment and Model Runner V1 requirements still apply.
Context parallelism and pipeline parallelism are not supported.
Rebuild the custom operators together with the Python implementation; startup
rejects an older Maintain kernel that lacks metadata-only maintenance support.

For this backend, the physical hot-cache size is fixed by the speculative width:
`8192 + (num_speculative_tokens + 1) * 2048` slots per request and layer,
plus block-aligned current-token and padding storage. It is not selected by
`topk_buffer_size`; that field must still satisfy the configuration checks above.
For three speculative tokens, the resident/free layout therefore uses 16384
slots before tail storage. Include these per-layer buffers and the lookup state
when planning device memory.

IndexShare layers reuse a routing plan and lookup state within each group,
while each layer retains its own KV payload. `async_maintain=true` allows
metadata maintenance to overlap those layer reads. Keep the default synchronous
mode as a baseline when measuring the effect on your workload.

### Hidden-state prediction

Enable `enable_prefetch_with_hidden_states=true` to predict only the next
IndexShare group's leader. For MTP it predicts the first query of each request;
formal Lookup still resolves all query rows. Prediction reserves free slots with Lookup and fills
that leader's historical KV using `dsa_kv_gather`; it does not run Maintain.
Formal Lookup waits for those transfers, reuses matching payload and reclaims
incorrect reservations when needed. Formal Maintain handles the final metadata.

The leader consumes a private ready plan. The shared plan retains miss routes
for predicted entries because each follower still needs its own layer's KV.
`prefetch_indexshare_kv=true` queues separate L1–L3 Gathers after the leader SFA,
with independent ready plans and per-layer completion events. With packed C8
`turbo_lookup`, followers consume those ready plans through resident-only SFA;
only each group leader uses `sfa_offload`. Each follower waits for its Gather
completion event before attention. When disabled,
each follower loads its misses through `sfa_offload`. When both options are enabled,
prediction computation starts early, but the next leader's Gather waits for the
previous group's L3 Gather, without waiting for L3 SFA. Both options are opt-in.
Prediction increases Indexer work and Host traffic; measure end-to-end TPOT before
enabling it for a deployment.

Rebuild Lookup, Maintain and the Torch binding together. The optional
`lookup_phase` argument of `dsa_lookup_prepare_plan` defaults to NORMAL (0).
PREDICT (1) and RECONCILE (2) require compact plans. For MTP, PREDICT accepts
one TopK row per request while retaining the original cumulative query lengths.
It reserves only the first MTP row; NORMAL and RECONCILE retain the full input layout. RECONCILE appends a
`[tokens, 2096]` INT16 leader plan after the prepared metadata, starting at the
next 32-byte boundary; the normal three returned tensors and shared signed-slot
plan keep their existing formats. C8 and C16 consume the same plan ABI.

## 4. Start the P/D Proxy

Start Prefill and Decode with the configurations above. After both nodes are
ready, start the proxy:

```bash
python examples/disaggregated_prefill_v1/load_balance_proxy_layerwise_server_example.py \
    --host 127.0.0.1 \
    --port 9000 \
    --prefiller-hosts 127.0.0.1 \
    --prefiller-ports 8100 \
    --decoder-hosts 127.0.0.1 \
    --decoder-ports 8200
```

For multi-node deployment, advertise reachable addresses instead of
`0.0.0.0`. Send inference requests to the proxy port (`9000` in this example).

## 5. Limitations

- Shared-buffer Layerwise Prefill Offload requires Memcache and eager mode.
- Context parallelism has not been validated with Layerwise Prefill Offload.
- Sparse Decode Offload supports DP and TP; CP and PP are not supported.
- MemFabric is the only supported `SfaRemoteD2HConnector` transfer backend.
- The MemFabric data-path protocol is selected by launch configuration instead
  of hardware detection: use `sdma` (default) or `device_rdma` on A3 series and
  `device_urma` on 950PR&950DT Products, identically on Prefill and Decode.
- Layerwise buffer reuse cannot currently be combined with
  `MooncakeLayerwiseConnector` because per-buffer transfer completion gating is
  not yet implemented. Support is planned in a follow-up update.

### Replay a Prefill snapshot on a Decode worker

For offline Decode benchmarks, configure the `SfaRemoteD2HConnector` as
`kv_consumer` and provide `snapshot_dir` in `kv_connector_extra_config`.
Use TP1, disable prefix caching, and set `keep_device_kv_cache=false`.
Submit block-aligned token IDs with `kv_transfer_params.do_remote_prefill=true`.
The worker selects the snapshot using the SHA-256 of the compact JSON token-ID
array. Use a trusted snapshot directory with a `complete` marker per prompt
digest and a `rank0/manifest.json` recording the prompt digest, model, page
layout, component types, and layer file checksums. Each layer file carries the
packed main KV and its indexer and scale tensors where present.

The worker restores each snapshot into the main and indexer blocks allocated by
the scheduler. With `transfer_backend=urma_fused`, the main blocks are written
to the configured remote arena before Decode can consume them. With MemFabric,
the main blocks are written to its mapped host pool. This fixture exercises the
Decode path using real Prefill data. Snapshot preparation and restoration happen
before the steady-state measurement.
