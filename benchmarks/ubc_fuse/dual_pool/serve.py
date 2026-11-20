# SPDX-License-Identifier: Apache-2.0
"""Serve one shared 64K GLM-5.3 snapshot on eight NPUs and one or two 4 GB URMA pools."""

import json
import os
import sys
import uuid
from pathlib import Path

env = os.environ
capture = Path(env["SNAPSHOT_DIR"]).resolve()
digest = env["KVIO_SHARED_PREFIX_DIGEST"]
manifest = json.loads((capture / digest / "rank0/manifest.json").read_text())
if (
    not (capture / digest / "complete").is_file()
    or manifest["prompt_sha256"] != digest
    or manifest["prompt_tokens"] != 65536
):
    raise ValueError("Expected a complete 65536-token snapshot matching KVIO_SHARED_PREFIX_DIGEST")
if manifest["model"] != env["MODEL"]:
    raise ValueError("Model must match snapshot manifest.model")
pool_count = int(env.get("KVIO_POOL_COUNT", "2"))
if pool_count not in (1, 2):
    raise ValueError("KVIO_POOL_COUNT supports one or two exporters")
ranks_per_pool = 8 // pool_count
bs = 8 * pool_count
pools = [str(Path(env[name]).resolve(strict=True)) for name in ("POOL_A", "POOL_B")[:pool_count]]
if len({Path(pool).read_bytes() for pool in pools}) != pool_count:
    raise ValueError("Each pool must have a distinct live exporter")
devices = json.loads(env["NPU_URMA_DEVICES"])
if set(devices) != set(map(str, range(8))):
    raise ValueError("Provide a UDMA device name for physical NPUs 0 through 7")
env.update(
    KVIO_SHARED_PREFIX_TOKENS="65536",
    KVIO_SHARED_TAIL_PAGES="1",
    KVIO_SHARED_RUN_ID=uuid.uuid4().hex,
    KVIO_PREFETCH_LOOKAHEAD_ONE=str(int(pool_count == 2)),
)
urma = dict(
    library=env["URMA_LIBRARY"],
    kernel=env["URMA_KERNEL"],
    endpoint=pools[0],
    endpoints_by_dp_rank=[ep for ep in pools for _ in range(ranks_per_pool)],
    device_names=devices,
    aivs=8,
    window=64,
    completion_interval=16,
    max_inflight=2048,
)
offload = dict(
    enabled=True,
    transfer_backend="urma_fused",
    attention_backend="gather_sfa",
    lookup_backend="turbo_lookup",
    async_maintain=True,
    keep_device_kv_cache=False,
    dram_size_per_dp_GB=56,
    topk_buffer_size=4096,
    prefetch_indexshare_kv=pool_count == 2,
    enable_prefetch_with_hidden_states=False,
    urma_config=urma,
)
config = dict(
    enable_fused_mc2=0,
    enable_cpu_binding=False,
    multistream_overlap_shared_expert=False,
    sparse_kv_offload_config=offload,
)
transfer = dict(
    kv_connector="SfaRemoteD2HConnector",
    kv_role="kv_consumer",
    kv_port=44642,
    engine_id="dual-pool-decode",
    kv_connector_extra_config={"snapshot_dir": str(capture)},
)
args = [
    sys.executable,
    "-m",
    "vllm.entrypoints.cli.main",
    "serve",
    env["MODEL"],
    "--host",
    "127.0.0.1",
    "--port",
    env.get("API_PORT", "29765"),
    "--served-model-name",
    "kvio-glm53-full",
    "--tensor-parallel-size",
    "1",
    "--data-parallel-size",
    "8",
    "--data-parallel-size-local",
    "8",
    "--data-parallel-address",
    env["VLLM_HOST_IP"],
    "--data-parallel-rpc-port",
    env.get("DP_RPC_PORT", "29969"),
    "--enable-expert-parallel",
    "--max-model-len",
    "65664",
    "--max-num-seqs",
    str(bs),
    "--max-num-batched-tokens",
    "128",
    "--block-size",
    "128",
    "--num-gpu-blocks-override",
    "8480",
    "--kv-cache-memory-bytes",
    str(3 << 30),
    "--seed",
    "1024",
    "--quantization",
    "ascend",
    "--trust-remote-code",
    "--safetensors-load-strategy",
    "lazy",
    "--no-enable-prefix-caching",
    "--no-async-scheduling",
    "--kv-cache-dtype",
    "fp8",
    "--attention-config",
    '{"indexer_kv_dtype":"fp8"}',
    "--speculative-config",
    '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}',
    "--compilation-config",
    json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4 * bs]}),
    "--additional-config",
    json.dumps(config),
    "--kv-transfer-config",
    json.dumps(transfer),
    "--api-server-count",
    "1",
]
os.execv(sys.executable, args)
