# experiment_a5_deepseek：GLM-5.3 全量 64K 离线回放实验（Config1 vs Config2）

> 本文件把一次完整跑通的会话步骤沉淀为可复现流程。新会话做**其他实验**时，先按「参数速查」核对路径，再逐节执行。所有命令都假设你在 `offload-full53` 这台机器（7.246.125.26）上操作。

---

## 0. 环境速查（本机 7.246.125.26）

| 项 | 值 |
|---|---|
| 硬件 | 8 × Ascend 950DT，每卡 96GiB HBM（npu-smi 25.6.rc3） |
| Python | `/usr/local/python3.12.13/bin/python3`（3.12.13），torch 2.10.0+cpu，torch_npu 2.10.0.post4 |
| vLLM | 0.29.0，位于 `/vllm-workspace/vllm` |
| vllm_ascend（实验用） | `/data/h00932900/vllm-ascend`，分支 `dsa-offload-develop-kvio-sfa-offload`，commit `516f2fb15` |
| ⚠️ vllm_ascend（旧） | `/vllm-workspace/vllm-ascend` 是 **stale** 的（无 a5 代码）。runner 默认 REPO 指向它，**必须覆盖为实验路径**（见 §4 修改1） |
| 模型 | `/models/GLM-5.3-w4a4c8-mxfp4`（387G，78 层 + 1 MTP，256 routed experts，head_dim=192，index_head_dim=128，index_topk=2048，hidden=6144） |
| 实验工作区 | `/data/h00932900/offload-full53/` |
| runtime env | `/data/h00932900/offload-l10/runtime-env-local.sh`（source a5/runtime-env.sh + 本机 IP 覆盖） |
| 自定义算子 OPP | `/data/h00932900/offload-l10/opp/vendors/custom_transformer`（dsa_lookup、dsa_kv_gather、sfa_offload、kv_quant_sparse_attn_sharedkv） |
| MemFabric | `/workspace/pd-validation/extend` + site-packages/memfabric_hybrid/lib |

**网络/HCCL 变量**（runtime-env-local.sh 已覆盖）：

```bash
export VLLM_HOST_IP=7.246.125.26
export HCCL_IF_IP=7.246.125.26
export HCCL_SOCKET_IFNAME=enp34s0f1
```

---

## 1. 目录结构

```
/data/h00932900/offload-full53/
├── capture/                      # TP8 prefill 抓到的 KV snapshot（8 rank，rank0 为 manifest + payload）
│   ├── rank0/…  rank7/…
├── input/                        # 64K 输入（request.json / tokenize.json / capture_summary.json）
│   ├── request.json
│   ├── tokenize.json
│   └── capture_summary.json
├── capture-scripts/              # TP8 prefill capture 脚本 + bootstrap 钩子
│   ├── prepare-input.py          # ⚠️ 仍是 GLM-5.2 版（见 §2 警告）
│   ├── launch-capture.sh         # TP8 prefill 启动脚本
│   ├── run-capture.py            # 校验 8 rank 一致性并落 capture_summary.json
│   └── capture_bootstrap/sitecustomize.py
├── runners/fused-full78/         # decode runner（TP1/DP8/EP8 离线回放）
│   ├── run_decode.py             # 主驱动
│   ├── client.py                 # SSE 并发客户端 + TPOT 统计
│   ├── stream_response.py        # 严格 SSE 解析
│   ├── worker_bootstrap.py       # hbm/offload 两种 cache 模式的 KV 恢复
│   ├── a5_offload_compat.py      # 注入 A5 RUNTIME_CUSTOM_OPS capability
│   ├── graph_audit.py / check_repeatability.py / analyze_profile.py
│   └── source_overrides/         # 与 l10/fused 逐字节一致的源码覆盖
│       ├── vllm_ascend.attention.sfa_kv_offload.py
│       ├── vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend.py
│       ├── vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager.py
│       └── vllm_ascend.ops.triton.sparse_offload_plan.py
└── runs/                         # 每轮实验结果
    ├── config1-hbm-bs3/          # Config1 完成（summary.json status=passed）
    ├── config1-hbm-bs3-driver.log
    └── config2-offload-bs12-driver.log   # Config2 启动日志（中途被中断）
```

---

## 2. 步骤 ①：准备 64K 输入

```bash
cd /data/h00932900/offload-full53
/usr/local/python3.12.13/bin/python3 capture-scripts/prepare-input.py
```

**⚠️ 警告：`capture-scripts/prepare-input.py` 目前仍是 GLM-5.2 版本**，新会话用它生成输入前必须改三处：

| 行 | GLM-5.2（现状） | GLM-5.3（要改成） |
|---|---|---|
| tokenizer 路径 | `/data/h00932900/GLM-5.2-w4a4c8-mxfp4-l10` | `/models/GLM-5.3-w4a4c8-mxfp4` |
| `body["model"]` | `glm52-mxfp4` | `glm53-mxfp4` |
| `root` | `/data/h00932900/offload-l10/input` | `/data/h00932900/offload-full53/input` |

脚本逻辑：用 tokenizer 的 chat template 构造 65536 token 的确定性合成文本（`intro + record×2500 + ending`，尾部 padding 精确到 65536），写 `request.json`、`tokenize.json`、`input-provenance.json`（含 `request_sha256`，供 decode 端校验）。

**本次已就绪的 input**（GLM-5.3 版本，无需重新生成，除非要换输入内容）：

```
input/
├── capture_summary.json   # status=captured_rank_consistency_passed, prompt_tokens=65536
├── input-provenance.json
├── request.json
├── server-tokenize.json
└── tokenize.json
```

`capture_summary.json` 关键字段：

```json
{
  "status": "captured_rank_consistency_passed",
  "snapshot": "/data/h00932900/offload-full53/capture/rank0",
  "request_sha256": "e58a64d9ee0468b4a2fe16bc37138009e76b6047056ef2c364d56ea1c1c294a0",
  "prompt_tokens": 65536,
  "main_layers": 78,
  "layers_including_mtp": 79,
  "prefill_tp": 8,
  "seconds": 30.64
}
```

---

## 3. 步骤 ②：TP8 prefill capture

### 3.1 启动 TP8 prefill

```bash
cd /data/h00932900/offload-full53
bash capture-scripts/launch-capture.sh
```

关键参数（`launch-capture.sh`）：

- `--data-parallel-size 1 --tensor-parallel-size 8 --enable-expert-parallel`
- `--max-model-len 67584 --max-num-batched-tokens 4096 --max-num-seqs 1`
- `--served-model-name glm53-mxfp4 --gpu-memory-utilization 0.9`
- `--no-enable-prefix-caching --trust-remote-code --enforce-eager --seed 1024 --block-size 128 --num-gpu-blocks-override 540`
- `--quantization ascend --reasoning-parser glm47 --kv-cache-dtype fp8`
- `--attention-config '{"indexer_kv_dtype":"fp8"}'`
- `--additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"enable_dsa_cp":true}'`
- `--speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}'`
- `PYTHONPATH=capture-scripts/capture_bootstrap`（import 钩子抓 KV）
- `unset ASCEND_CUSTOM_OPP_PATH`（capture 用原生算子，不用 custom OPP）

### 3.2 抓 KV

`capture_bootstrap/sitecustomize.py` 拦截 `_reshape_kv_cache_tensors` + `NPUWorker.execute_model/sample_tokens`，把每层 KV 按 `req.block_ids` 前 512 个（65536/128）拼 payload 落盘；断言 `len(layers) == 79`。

```bash
cd /data/h00932900/offload-full53
/usr/local/python3.12.13/bin/python3 capture-scripts/run-capture.py
```

`run-capture.py` 会校验 8 个 rank 逐层 byte-identical（`assert len(reference["layers"]) == 79`，main_layers=78、layers_including_mtp=79），通过后写 `input/capture_summary.json`（`status=captured_rank_consistency_passed`，`snapshot=capture/rank0`）。

**本次实测**：prefill 30.6s，8 rank byte-identical 全部 true。

> ⚠️ 如果只改 decode 参数（BS、cache_mode 等）而输入不变，**capture 不需要重跑**。只有换模型/换输入内容/换 KV dtype 才需要重抓。

---

## 4. 步骤 ③：decode runner 说明（fused-full78）

`runners/fused-full78/run_decode.py` 是离线回放主驱动，拓扑 **TP1/DP8/EP8**。

### 本会话做过的两处修改（新会话核对）

1. **`REPO = Path("/data/h00932900/vllm-ascend")`**（line 23）—— 原默认 `/vllm-workspace/vllm-ascend` 是 stale 的，必须指向含 a5 代码的实验路径。
2. **offload dict**（`build_arguments`）已固定为 Config2 要求：

```python
offload = {
    "enabled": options.cache_mode == "offload",
    "lookup_backend": "fused_lookup_update",
    "async_maintain": False,
    "keep_device_kv_cache": False,
    "dram_size_per_dp_GB": 48,
    "topk_buffer_size": 4096,
    "prefetch_indexshare_kv": False,       # Config2 明确要求关闭
    "enable_prefetch_with_hidden_states": False,
    "prefetch_top_k": REPLAY_TOPK,          # 2048
}
```

### 关键常量（run_decode.py）

```python
REPLAY_MAX_MODEL_LEN = 67584
REPLAY_BLOCK_SIZE = 128
REPLAY_TOPK = 2048
REPLAY_STABLE_WINDOW = (80, 464)
```

### 自动生成的启动参数要点（build_arguments）

- `--tensor-parallel-size 1 --data-parallel-size 8 --data-parallel-size-local 8 --api-server-count 1 --enable-expert-parallel`
- `--quantization ascend --no-enable-prefix-caching --seed 1024`
- `--max-model-len 67584 --max-num-seqs <BS> --max-num-batched-tokens 4×BS`
- `--gpu-memory-utilization 0.95`
- `--kv-cache-dtype fp8 --attention-config {"indexer_kv_dtype":"fp8"}`
- `--speculative-config {"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}`（MTP=3）
- `--additional-config {"enable_fused_mc2":0,"sparse_kv_offload_config":offload}`
- `--kv-transfer-config`：`SfaRemoteD2HConnector / kv_consumer / kv_port 43310 / engine_id "matrix-turbo-no-prefetch-exact" / memfabric / device_urma / use_layerwise`
- `--compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4×BS]}`
- `--num-gpu-blocks-override`：`max(517×BS+8, minimum_blocks)`（64K/128=512 prefix blocks + 5 decode + 预留；Config1 BS3 → 1559，Config2 BS12 → 6212）

### 运行时 env（launch.sh 自动生成，内容来自 prepare()）

```bash
source /data/h00932900/offload-l10/runtime-env-local.sh
export PYTHONPATH=<run>/bootstrap:runners/fused-full78:/data/h00932900/vllm-ascend:${PYTHONPATH:-}
export ASCEND_CUSTOM_OPP_PATH=/data/h00932900/offload-l10/opp/vendors/custom_transformer:${ASCEND_CUSTOM_OPP_PATH:-}
export LD_LIBRARY_PATH=.../op_api/lib:${LD_LIBRARY_PATH:-}
export HCCL_BUFFSIZE=512 VLLM_PORT=55710 VLLM_DP_MASTER_PORT=55810 VLLM_NO_USAGE_STATS=1
cd /data/h00932900/vllm-ascend
exec python3 -m vllm.entrypoints.cli.main serve ...
```

`worker_bootstrap.py` 按 `CACHE_MODE` 分支：

- **`hbm`**：反转 `SfaRemoteD2HConnector.__init__` 断言 + `register_hbm` 从 snapshot 把 KV 恢复到 NPU（不走 offload，原生 KvQuantSparseFlashAttention）
- **`offload`**：走 original `register_kv_caches` + staged restore

`a5_offload_compat.py` 注入 A5 `RUNTIME_CUSTOM_OPS` capability（`capabilities |= {HardwareCapability.RUNTIME_CUSTOM_OPS}`）。

### 校验逻辑（check_inputs）

- `len(tokens) == manifest["prompt_tokens"] == 65536`
- `summary["status"] == "captured_rank_consistency_passed"`
- `request_sha256` 一致
- `len(manifest["layers"]) == 79`（78 main + 1 MTP），每层 payload 文件存在

### 主流程

```
warmup (-r0，只验证输出) → graph_audit（断言 FULL / 4×BS tokens / BS requests）
→ 3 轮计时 r1-r3 → check_repeatability（per-rank 输出 multiset 一致性）
→（非 --no-profile）collect+analyse profile → summary.json（status=passed）
```

---

## 5. TPOT / MTP 口径（重要）

- `client.py` 用 **SSE 每个 chunk 的 `token_ids` 数**累加事件；`stable_tpot = 1000 × Δt / Δ累计token`（client.py:38-40），每轮断言 `sum(count) == 512`。
- 稳定窗口 `STABLE_WINDOW = (80, 464)`：累计 token 80–464 之间（跳过开头 prefetch/恢复段与结尾的排队段），`MIN_STABLE_TOKENS = (464-80)//2`；`measure_full_batch` 再把时间窗口限制在所有请求的 SSE 生命周期交集内（只统计 8 卡满批都活跃的时段）。
- **TPOT 已含 MTP 加速**：512 个下发 token 由 `512/3.52 ≈ 145` 步 decode 产出，TPOT 是把每步墙钟摊薄到每个下发 token 的结果。
- 量纲换算：**每步 decode 时间 ≈ TPOT × tokens_per_step**。Config1：9.0ms × 3.52 ≈ 32ms/步。方向是「步时 → 摊薄到 token」，不是「token → 步」。

Config1 实测指标：

| 指标 | 值 | 含义 |
|---|---|---|
| tpot_ms | 9.000 | 每下发 token 平均墙钟（含 MTP） |
| round_tpot_ms | [8.987, 9.006, 9.007] | 三轮稳定 TPOT |
| aggregate_tps | 2666.67 | 8 卡稳态输出 token 率之和 |
| mtp_acceptance | 0.841 | MTP 接受率 |
| tokens_per_step | 3.524 | 每步平均产出 token（1+accepted/drafts） |
| graph_audit | FULL / 12 tokens / 3 reqs | CUDAGraph 全图捕获 |
| 每步时间 | ≈32ms | tpot_ms × tokens_per_step |

---

## 6. 步骤 ④：Config1 —— 关闭 dsa_offload（hbm），每卡 BS=3

```bash
cd /data/h00932900/offload-full53/runners/fused-full78

# （可选）先验证生成参数，不真正启动
/usr/local/python3.12.13/bin/python3 run_decode.py \
    --env /data/h00932900/offload-l10/runtime-env-local.sh \
    --model /models/GLM-5.3-w4a4c8-mxfp4 \
    --input /data/h00932900/offload-full53/input \
    --snapshot /data/h00932900/offload-full53/capture/rank0 \
    --opp /data/h00932900/offload-l10/opp/vendors/custom_transformer \
    --cache-mode hbm --local-bs 3 --port 8440 \
    --output /data/h00932900/offload-full53/runs/config1-hbm-bs3 \
    --no-profile --prepare-only

# 正式运行
rm -rf /data/h00932900/offload-full53/runs/config1-hbm-bs3   # ⚠️ prepare-only 已建目录，正式运行会 FileExistsError
/usr/local/python3.12.13/bin/python3 run_decode.py \
    --env /data/h00932900/offload-l10/runtime-env-local.sh \
    --model /models/GLM-5.3-w4a4c8-mxfp4 \
    --input /data/h00932900/offload-full53/input \
    --snapshot /data/h00932900/offload-full53/capture/rank0 \
    --opp /data/h00932900/offload-l10/opp/vendors/custom_transformer \
    --cache-mode hbm --local-bs 3 --port 8440 \
    --output /data/h00932900/offload-full53/runs/config1-hbm-bs3 \
    --no-profile
```

结果在 `runs/config1-hbm-bs3/summary.json`（**已完成**，status=passed，见 §5 表格）。关键：`sparse_kv_offload_config.enabled=false`（hbm 模式），`prefetch_indexshare_kv=false`。

---

## 7. 步骤 ⑤：Config2 —— 开启 dsa_offload（fused），关闭 prefetch_indexshare_kv，每卡 BS=12

```bash
cd /data/h00932900/offload-full53/runners/fused-full78

/usr/local/python3.12.13/bin/python3 run_decode.py \
    --env /data/h00932900/offload-l10/runtime-env-local.sh \
    --model /models/GLM-5.3-w4a4c8-mxfp4 \
    --input /data/h00932900/offload-full53/input \
    --snapshot /data/h00932900/offload-full53/capture/rank0 \
    --opp /data/h00932900/offload-l10/opp/vendors/custom_transformer \
    --cache-mode offload --local-bs 12 --port 8440 \
    --output /data/h00932900/offload-full53/runs/config2-offload-bs12 \
    --no-profile
```

**Config2 与 Config1 的唯一差异**：`--cache-mode offload`（→ `enabled=true`）+ `--local-bs 12`。offload dict 已固定 `lookup_backend=fused_lookup_update`、`async_maintain=false`、`prefetch_indexshare_kv=false`。

预备信息（已用 `--prepare-only` 验证通过）：

- `num_gpu_blocks = 6212`（=517×12+8）
- `cudagraph_capture_sizes = [48]`（4×12）
- offload enabled=true、fused_lookup_update、async_maintain false、prefetch_indexshare_kv false

**Config2 状态：未完成**（上次启动被中断，service.log 为空；driver log 停在 `64K snapshot/input check passed`）。NPU 空闲后按上面的命令直接跑。

---

## 8. 步骤 ⑥：结果读取与对比

```bash
cd /data/h00932900/offload-full53/runs
for d in config1-hbm-bs3 config2-offload-bs12; do
  echo "=== $d ==="
  /usr/local/python3.12.13/bin/python3 -c "
import json
s = json.load(open('$d/summary.json'))
print('status:', s.get('status'))
print('local_bs:', s.get('local_bs'), 'global_bs:', s.get('global_bs'))
print('tpot_ms:', s.get('tpot_ms'))
print('round_tpot_ms:', s.get('round_tpot_ms'))
print('aggregate_tps:', s.get('aggregate_tps'))
print('mtp_acceptance:', s.get('mtp_acceptance'))
print('tokens_per_step:', s.get('tokens_per_step'))
print('graph_audit:', s.get('graph_audit'))
"
done
```

对比要点：

- **TPOT**（核心指标，越小越好）
- **aggregate_tps**（8 卡吞吐之和，越大越好）
- **BS 提升**：Config2 BS12 vs Config1 BS3，关注 TPOT 是否恶化、吞吐是否线性扩展
- **每步时间** = tpot_ms × tokens_per_step（含 MTP 摊薄）
- graph_audit 都要是 FULL（全图捕获），status 都要 passed

---

## 9. 常见问题 / 踩坑记录

| 现象 | 原因 / 处理 |
|---|---|
| `ValueError: Free memory on device (86.63/91.75 GiB) on startup is less than desired GPU memory utilization (0.95, 87.16 GiB)` | 连续跑两个 config 之间被杀 worker 的 NPU 内存未释放。等 NPU 清空后重试；兜底可加 `--memory-utilization 0.90` |
| 正式运行报 `FileExistsError`（目录已存在） | `--prepare-only` 已创建输出目录，`mkdir(exist_ok=False)` 失败。`rm -rf <output>` 后再跑 |
| 启动进程 exit 137（SIGKILL） | 用户手动中断 / 外部 kill，service.log 可能为空；清理 `runs/<run>` 残留后重跑 |
| 结果里残留 VLLM::Worker 进程 | `kill -9 <pid>` 清理（Config1 后曾出现 2 个） |
| runner 用的还是旧 vllm-ascend | 确认 `run_decode.py` line 23 `REPO = Path("/data/h00932900/vllm-ascend")`（不是 /vllm-workspace 的 stale 版） |
| `prepare-input.py` 生成 GLM-5.2 输入 | 见 §2：改 tokenizer 路径、`model="glm53-mxfp4"`、root 三处 |
| capture 需要重跑吗？ | 只改 decode 参数（BS/cache_mode）不需要；换模型/输入/KV dtype 才需要 |
| 启动超时 | `run_decode.py` 内启动 deadline 7200s；检查 service.log 是否卡在 HCCL 或 EngineCore failed |
| NPU 被占用 | `npu-smi info` 确认空闲；两个 config 不要并发跑（同端口 8440/kv 43310） |

---

## 10. 遗留任务 / 新会话待办

- [ ] **Config2（#14）**：跑 `runs/config2-offload-bs12`（命令见 §7），等 NPU 空闲
- [ ] **对比报告（#15）**：Config1（hbm BS3，TPOT 9.00ms）vs Config2（offload BS12），输出 TPOT/吞吐对比
- [ ] 可选：Config2 的 profiling（去掉 `--no-profile`，`--profile-ranks 0`）拿 sfa_offload 内核占比

## 11. 新会话改参数指引（高频）

| 想改什么 | 改哪里 |
|---|---|
| BS | `--local-bs N`（num_gpu_blocks 自动 = 517N+8，capture_sizes 自动 = 4N） |
| 开关 dsa_offload | `--cache-mode offload` / `hbm` |
| fused / 非 fused lookup | `run_decode.py` offload dict 的 `lookup_backend`（`fused_lookup_update` 或其它 backend 名） |
| 开 prefetch_indexshare_kv | `--prefetch-indexshare-kv`（会覆盖 dict 里 false 为 true） |
| MTP 档位 | `--speculative-config` 的 `num_speculative_tokens` |
| 端口 | `--port`（decode HTTP）、`--kv-port`（kv 传输，默认 43310） |
| 输入内容 / 长度 | 重跑 §2（改 prepare-input.py 的 token 数目标）→ §3 重抓 KV |

---

## 12. GLM-5.2-l10 64K EP2DP2 实验（已跑通，2026-11-05）

> 本节记录 **GLM-5.2-l10（10 层）** 在 **NPU6,7 / EP2DP2 / MTP3 / 64K 输入** 下的两组实验（Config1 hbm BS3、Config2 offload fused BS12）。与本文前半部分的 GLM-5.3 全量 78 层（TP8）是**不同的模型与拓扑**，路径都在 `offload-l10` 工作区。两组均 `status=passed`，结果见 §12.4。

### 12.1 环境速查（l10）

| 项 | 值 |
|---|---|
| 模型 | `/data/h00932900/GLM-5.2-w4a4c8-mxfp4-l10`（main_layers=10，1 MTP，kv_lora_rank=512，indexer_kv_dtype=fp8） |
| NPU | 仅 **NPU6,7**（Ascend950DT，96GiB HBM/卡） |
| 拓扑 | TP1 × DP2 + `--enable-expert-parallel`（DP0→NPU6，DP1→NPU7） |
| runtime env | `/data/h00932900/offload-l10/runtime-env-npu67.sh`（source a5/runtime-env.sh + 本机 IP 覆盖 + `ASCEND_RT_VISIBLE_DEVICES=6,7`） |
| runner | `/data/h00932900/vllm-ascend/benchmarks/sparse_kv_offload/a5/l10/runners/fused-64k-ep2dp2/run_decode.py` |
| 输入 | `/data/h00932900/offload-l10/input`（request.json 365739 字节，65536 tokens） |
| KV 快照 | `/data/h00932900/offload-l10/capture/rank0`（64K TP2 capture，prefill_tp=2，11 层，0,1,2,6,10 层含 indexer/scale） |
| 自定义算子 OPP | `/data/h00932900/offload-l10/opp/vendors/custom_transformer` |
| 输出目录 | `/data/h00932900/offload-l10/runs64k/` |

关键运行参数（由 `run_decode.py build_arguments` 自动生成，launch.sh 可见）：

- `--max-model-len 67584 --max-num-seqs <BS> --max-num-batched-tokens 4×BS`
- `--kv-cache-dtype fp8 --attention-config '{"indexer_kv_dtype": "fp8"}'`
- `--speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}'`（MTP=3）
- `--compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4×BS]}'`
- `--kv-transfer-config`：`SfaRemoteD2HConnector / kv_consumer / kv_port 43310 / engine_id "matrix-turbo-no-prefetch-exact" / memfabric / device_urma / use_layerwise`
- `--additional-config '{"enable_fused_mc2": 0, "sparse_kv_offload_config": {...}}'`（Config1 `enabled:false`，Config2 `enabled:true, lookup_backend:fused_lookup_update, async_maintain:false, keep_device_kv_cache:false, dram_size_per_dp_GB:48, topk_buffer_size:4096, prefetch_indexshare_kv:false, prefetch_top_k:2048`）
- `--num-gpu-blocks-override`：`517×BS+8`（64K→prefix_blocks=512；Config1 BS3 → 1559，Config2 BS12 → 6212）

### 12.2 测试任务 1：Config1 —— 关闭 dsa_offload（hbm），每卡 BS=3

```bash
cd /data/h00932900/vllm-ascend/benchmarks/sparse_kv_offload/a5/l10/runners/fused-64k-ep2dp2

nohup /usr/local/python3.12.13/bin/python3 run_decode.py \
    --output /data/h00932900/offload-l10/runs64k/config1-hbm-bs3-dbg \
    --env /data/h00932900/offload-l10/runtime-env-npu67.sh \
    --model /data/h00932900/GLM-5.2-w4a4c8-mxfp4-l10 \
    --input /data/h00932900/offload-l10/input \
    --snapshot /data/h00932900/offload-l10/capture/rank0 \
    --opp /data/h00932900/offload-l10/opp/vendors/custom_transformer \
    --cache-mode hbm --local-bs 3 --no-profile \
    --port 8440 --kv-port 43310 \
    > /data/h00932900/offload-l10/runs64k/config1-dbg-driver.log 2>&1 &
```

- `--cache-mode hbm` → `sparse_kv_offload_config.enabled=false`；BS3 → `capture_sizes=[12]`、`num_gpu_blocks=1559`、`--gpu-memory-utilization 0.95`（默认）
- 结果：`/data/h00932900/offload-l10/runs64k/config1-hbm-bs3-dbg/summary.json`

### 12.3 测试任务 2：Config2 —— 开启 dsa_offload（fused），每卡 BS=12

```bash
cd /data/h00932900/vllm-ascend/benchmarks/sparse_kv_offload/a5/l10/runners/fused-64k-ep2dp2

nohup /usr/local/python3.12.13/bin/python3 run_decode.py \
    --output /data/h00932900/offload-l10/runs64k/config2-offload-bs12-run4 \
    --env /data/h00932900/offload-l10/runtime-env-npu67.sh \
    --model /data/h00932900/GLM-5.2-w4a4c8-mxfp4-l10 \
    --input /data/h00932900/offload-l10/input \
    --snapshot /data/h00932900/offload-l10/capture/rank0 \
    --opp /data/h00932900/offload-l10/opp/vendors/custom_transformer \
    --cache-mode offload --local-bs 12 --no-profile \
    --memory-utilization 0.93 --port 8440 --kv-port 43310 \
    > /data/h00932900/offload-l10/runs64k/config2-driver4.log 2>&1 &
```

- `--cache-mode offload` → `sparse_kv_offload_config.enabled=true`（`lookup_backend=fused_lookup_update`、`async_maintain=false`、`prefetch_indexshare_kv=false`）；BS12 → `capture_sizes=[48]`、`num_gpu_blocks=6212`
- `--memory-utilization 0.93`：因 0.95 时 NPU 被占导致内存不足（54MB 差距）而降低
- **与 Config1 的差异**：仅 `--cache-mode offload` + `--local-bs 12` + `--memory-utilization 0.93`
- 结果：`/data/h00932900/offload-l10/runs64k/config2-offload-bs12-run4/summary.json`

### 12.4 结果（两组均 status=passed）

| 指标 | 配置1（hbm BS3） | 配置2（offload fused BS12） |
|---|---|---|
| TPOT (ms) | **14.79** | **17.73** |
| 三轮 TPOT (ms) | 14.69 / 14.67 / 15.01 | 18.31 / 17.56 / 17.33 |
| Aggregate TPS | **405.7** | **1354.4** |
| Per-card TPS | 202.9 | 677.2 |
| MTP acceptance | 0.0 | 0.0 |
| Tokens/step | 1.0 | 1.0 |
| Graph mode | FULL（12 tok / 3 req） | FULL（48 tok / 12 req） |
| Repeatability | all_rounds_match=true | all_rounds_match=true |
| Server exit | 0 | 0 |

对比报告见 `benchmarks/sparse_kv_offload/a5/l10/results/64k-ep2dp2-mtp3-comparison.md`（含 CSV）。

### 12.5 本组实验的踩坑记录

| 现象 | 原因 / 处理 |
|---|---|
| graph audit 首次 step 记录 NONE 导致断言失败 | 第一次 new-req step 是 3-token 初始 step（max_sched=1，非 uniform decode，正确 NONE），audit 只采样一次误报。重跑后正确捕获 12/3 FULL |
| `TsdOpen failed. devId=6, tdt error=1` / `Failed to load Ascend-aicpu_legacy.tar.gz on device` | NPU6/7 被宿主机外部进程占用（HBM 52-72GB、功耗 ~460W 活跃），容器内不可见。等 `npu-smi info` 显示 HBM 回落到基线（~5GB）后重跑。可用后台 watcher 轮询空闲自动重跑（见 `wait_and_rerun_config2.sh`） |
| `Free memory ... less than desired GPU memory utilization (0.95, 87.16 GiB)` | 内存差 54MB。`--memory-utilization 0.93` 兜底 |
| 128K 输入 aivec 355 崩溃（`_prepare_tail_pages` 读 host 越界） | 64K 下 prefix_blocks=512 索引安全，不触发。用户据此改用 64K |
