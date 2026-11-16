# GLM-5.3 KV offload 测试记录

## 协作与同步约定

- 唯一远程同步入口：node05 的 bob 用户。
- 仓库：`/mnt/sfs_turbo/kvio/vllm-ascend`；远程分支：`origin/kvio-ubc`。
- 每次合入前先检查工作区、拉取远程分支，再合入本次修改。
- 优先使用 `git pull --ff-only origin kvio-ubc`；发生分叉时先检查双方提交，保留未推送工作，禁止强推或 reset 覆盖。
- 每轮测试更新本文件，包括配置、代码版本、日志路径、失败原因和验证边界；通过 node05/bob 提交并推送。
- 活跃测试期间不得直接更新共享产品代码。远程有新产品代码时，使用独立工作区完成合入，待测试结束再更新共享运行目录。
- 不提交模型、编译产物、密码、私钥或含远端内存注册信息的 endpoint 文件。

## 2026-11-17：node07 / TP8 / 64K / MTP3

### 环境与范围

- 被测源码：`cdb11318fea252ed86ac20cae9aecc1467171560`。
- node07，8 × Ascend950DT；容器 `kvio-test`，镜像 `kvio:1115`。
- 镜像 ID：`sha256:c90d8f9d6da03cf63850b1384c3cfa5a4565afcf947fe953212e0b5c1084d6b8`。
- CANN 9.1，Python 3.12.13，torch 2.10，torch_npu 2.10.post4，vLLM 0.29.0。
- GLM-5.3 减层模型：6 个主模型层 + 1 个真实 MTP 层；本记录不代表完整模型验证。
- 原完整模型目录：`/mnt/sfs_turbo/models/GLM-5.3-w4a4c4-mxfp4-0902`。
- 实验根目录：

  ```text
  /mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117
  ```

- 减层模型通过硬链接复制到实验目录的 `model/`，未修改原模型配置。
- 容器挂载共享 `kvio` 目录和只读模型目录；宿主机 `/mnt/sfs_turbo/bob` 下的文件默认不可在容器内直接访问。

### 统一参数

| 参数 | 值 |
| --- | --- |
| TP / DP / 最大并发 | 8 / 1 / 1 |
| 精确输入 / 输出 | 65536 / 128 tokens |
| max_model_len | 67584 |
| max_num_batched_tokens | 256 |
| block_size / num_gpu_blocks_override | 128 / 540 |
| gpu_memory_utilization | 0.08 |
| 量化 / KV / indexer KV | ascend / fp8 / fp8 |
| MTP | deepseek_mtp，num_speculative_tokens=3 |
| 主模型图模式 | FULL_DECODE_ONLY，capture_sizes=[4] |
| 草稿执行 | enforce_eager=true；不能称为主模型和草稿全部图执行 |
| 调度 / prefix cache | async scheduling 关闭 / prefix caching 关闭 |
| 采样 | temperature=0，seed=1024，ignore_eos=true |

使用 `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`。镜像默认仅可见卡 0，不能直接沿用。
HCCL_BUFFSIZE=400；PYTORCH_NPU_ALLOC_CONF=expandable_segments:False。
三组启动脚本保存在 `hbm/launch.sh`、`memfabric/launch.sh`、`ubc/launch.sh`。

### 后端配置与比较边界

| 设置 | MemFabric | UBC |
| --- | --- | --- |
| enabled | true | true |
| transfer_backend | memfabric | kvio |
| kvio_runtime | 不适用 | ubc |
| lookup_backend | turbo_lookup | turbo_lookup |
| async_maintain | true | true |
| keep_device_kv_cache | false | false |
| dram_size_per_dp_GB | 2 | 2 |
| topk_buffer_size | 4096 | 4096 |
| 两类 prefetch | 均 false | 均 false |
| attention_backend | 默认 sfa_offload | 实际强制 Gather + SFA |

MemFabric 使用本机映射 Host DRAM；UBC 使用 node05 的专用 2 GiB Host DRAM 导出池。
以上配置尚非仅切换存储后端的严格对照：后续单独比较传输后端时，应另外运行 MemFabric 的
`attention_backend=gather_sfa`，明确标记新实验，不能混用已有结果。

两种 offload 使用 SfaRemoteD2HConnector / kv_consumer；connector 的 transfer_backend 与 manager 保持一致。
HBM 进行真实 Prefill 并捕获 KV；offload 使用冻结的真实 Prefill 快照恢复后执行 Decode。
此方法不能代表在线双机 P/D 端到端验证，TTFT 包含不同的 Prefill/恢复路径，不能直接比较。

### 复现顺序

先检查 `npu-smi info`、`docker ps` 和容器进程，确认没有同一实验的残留服务。
不得停止其他用户任务，不得通过重启参考容器清理本次测试。

在 node07 宿主机设置：

```bash
O=/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117
docker exec kvio-test bash "$O/hbm/launch.sh"
```

另开终端执行快照客户端；服务必须保持运行：

```bash
docker exec kvio-test python "$O/run-hbm-client.py"
docker exec kvio-test python "$O/client.py" hbm
```

`input/tokenize.json` 保存精确 token IDs；服务端 /tokenize 已核对一致。
`input/capture_summary.json` 必须为 `captured_rank_consistency_passed`；
8 个 rank 的 7 层组件逐字节一致，rank0 的快照文件 SHA256 校验通过。

每次切换后端，先停止本实验服务并确认 NPU 进程释放，再启动下一组：

```bash
docker exec kvio-test python "$O/stop-service.py"
docker top kvio-test -eo pid,ppid,args
npu-smi info
docker exec kvio-test bash "$O/memfabric/launch.sh"
# 另一个终端：
docker exec kvio-test python "$O/client.py" memfabric
```

UBC 同理使用 `ubc/launch.sh` 和 `client.py ubc`，但必须先在 node05 启动专属导出池。
导出器和 native 库位于：

```text
/mnt/sfs_turbo/kvio/experiments/glm53-ubc-node03-node05-20261117
```

导出器命令格式：`host_server DEVICE BIND_IP PORT ENDPOINT_YAML BYTES`。
当前专属控制端口 29997，BYTES=2147483648；地址、UDMA 设备必须按现场重新核实。
endpoint 为运行期凭据，权限 600；导出器退出后立即失效，不能复用过期文件。
导出器仅接受一个控制连接，禁止通过 TCP 探活消耗该连接；检查 READY 日志和监听状态即可。
关闭导出器前必须先确认 UBC 客户端与 native context 已停止。

### 已验证结果

HBM 已完成捕获请求及一次正式测量，正式测量数据：

| 指标 | 结果 |
| --- | --- |
| 输入 / 输出 | 65536 / 128 tokens |
| 请求总时间 | 11.7016 s |
| 客户端 TTFT | 8.2043 s |
| 客户端 TPOT | 27.5371 ms/token |
| 草稿轮数 / 草稿 tokens | 127 / 381 |
| 接受 tokens / 接受率 | 0 / 0% |
| 真实 FULL Graph replay | 8 个 rank 均已观测 |

每 rank 累积 254 次 replay 包含捕获请求和正式请求，不能称为正式单请求的 254 次。
证据：`hbm/summary.json`、`hbm/measured.json`、
`hbm/graph-audit/`、`input/capture_summary.json`。
这些结果是减层功能验证；0% 草稿接受率不能作为 MTP 加速收益。
存在图审计和共享机器活动，单次时间不能作为隔离环境的性能结论。

MemFabric 未完成模型请求；UBC 重试也尚未完成，不能宣称输出一致或三组验证通过。
UBC 最近一次检查的日志停在 TP worker 分布式初始化，需检查进程和超时后继续定位。

### 故障与处理经验

1. 初次 HBM 报 `ModuleNotFoundError: acl`。
   原因是启动脚本覆盖 PYTHONPATH。追加现有 PYTHONPATH，保留 CANN Python 路径后解决。
2. HBM 卡 7 报 507033 / halSqCqAllocate。
   等现场原有任务退出后，逐卡进行极小张量写入和读回，8 卡均通过，再重试成功。
   不应据此直接归因于 HBM 不足或重置设备。
3. MemFabric 报 `MEMFABRIC_HYBRID_EXTEND_LIB_PATH is not set`，
   随后 `offload launch load library failed`。
   从历史 CANN 9.1 产物复用 `libmf_hybm_accoffload.so` 到实验 `memfabric/extend/`，
   配置扩展路径及 memfabric_hybrid/lib 的 LD_LIBRARY_PATH。
   导入 torch/torch_npu 后 ctypes.CDLL 加载已通过；这不代表模型运行通过。
   来源：

   ```text
   /mnt/sfs_turbo/bob/kvio-artifacts/experiments/glm53-backends-20261114/node5-hbm-memfabric-20261115/runtime/memfabric-1.3-cann91/memfabric_hybrid/lib
   ```

4. 补齐 MemFabric 扩展后，另一次重试在分布式 worker 初始化阶段退出；
   尚无更具体根因，未发现近期内核 OOM 记录。
5. 旧 UBC fixture 检查 `backend.runtime` 导致断言失败。
   当前实际 runtime 位于 `native_storage.primitive.runtime`。
   已修正实验脚本，仍要求实际类型为 UbcRuntimeAdapter；未改产品代码。
6. 原仓库 staged_kv_restore 针对 TP1：不能原样用于 TP8。
   本实验去掉串行初始化锁，rank0 恢复共享 CPU KV，每 rank 恢复私有 indexer，
   恢复完成后进行 TP barrier。UBC 通过真实 ingress receiver 恢复各组件。
   上述适配仍需完整后端运行验证。
7. stop-service.py 只定位本次模型及其子进程；部分退出 worker 会成为 zombie。
   应区分 zombie 与仍持有 NPU 资源的进程，不能仅看 PID 存在就判断资源未释放。

### 后续验收

- 完成 MemFabric 与 UBC 的 128-token Decode，保存逐 token 对比及首个差异位置。
- 每 rank 记录实际 FULL Graph replay 和 MTP 草稿计数。
- 记录实际 runtime、GET/PUT、恢复读回或传输错误证据。
- 单独增加同为 Gather + SFA 的 MemFabric 对照后，才讨论传输后端性能差异。
- 每项新结果及时追加到本文件；已失败或未完成的测试不得改写成通过。


---

# A5 六主层 GLM-5.3 回归与复现记录

更新日期：2026-11-17。基线：`cdb11318fea252ed86ac20cae9aecc1467171560`。

## 修复范围

- `client.py` 和 `check_repeatability.py` 接收 `--dp-size`，按实际 DP 数量路由、统计并检查 rank 集合，默认仍为 8。
- KVIO 快照回放按请求的 main/indexer block IDs 恢复远端 KV 与设备 indexer/scale；全部写入并同步成功后才报告完成。主 KV 上传只传入快照实际占用的块。
- MemFabric 安装原有 Graph 审计和 MTP 权重比较 hook；KVIO 不安装这些不适用的审计 hook。
- 自动远端字节偏移仅用于 UBC；保留 UMC dense-slot 寻址及显式配置校验。
- 删除 runner 的 FP8 源码覆盖加载器和四份旧源码副本（4804 行）。当前产品实现已有 FP8 支持；旧副本会遮蔽 KVIO 实现并导致内存规划函数参数不匹配。

## 环境与证据目录

所有 Git 拉取、提交、合入、推送只由 **node05 的 bob** 执行。共享主目录为 `/mnt/sfs_turbo/kvio/vllm-ascend`，分支 `kvio-ubc`。

- 测试 worktree：`/mnt/sfs_turbo/kvio/vllm-ascend-review-fix`；测试完成合入后删除。
- 计算：node03，容器 `kvio-test`，镜像 `kvio:1115`，CANN 9.1，Python 3.12.13，torch 2.10.0、torch_npu 2.10.0.post4、vLLM 0.29.0。
- UBC 远端内存：node07，内网 `192.168.0.60`，独立 host exporter，64 GiB，控制端口 29973。测试结束后停止；旧 endpoint 不能复用。
- UBC DP2 使用物理卡 1、2；MemFabric DP1 使用物理卡 3。
- 模型：`/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117/model`，6 个主层 + 1 个 MTP 层，15 个权重分片，约 30.25 GiB 权重。
- 原始日志和复现脚本：`/mnt/sfs_turbo/kvio/experiments/review-fix-six-layer-20261117`，下文简称 `$O`。
- UBC native 库、kernel 和 Python companion：`/mnt/sfs_turbo/kvio/experiments/glm53-ubc-node03-node05-20261117`，下文简称 `$E`。本次未重新编译 native 库。

## 已完成验证

1. **CPU 回归：279 passed**，日志 `$O/final-unit-tests.log`。覆盖 DP 默认值及 1/2/8、错误 rank/重复性、恢复非连续块、FP8/indexer scale 布局、失败时不报告完成、UMC/UBC 偏移和接收器协议。
2. **真实 Prefill：通过**。使用上述六层模型重新计算 65536 tokens，TP1，MTP3，产生七层真实快照。`capture-client.exit=0`；`input/capture_summary.json`、`capture/rank0/manifest.json` 保存输入与 payload 哈希。TP1 的 rank 检查只有一个 rank，不代表跨 TP 一致性验证。
3. **UBC DP2 完整 Decode：通过**。`ubc-dp2-r4.exit=0`；两个 rank 完成 FULL Graph 捕获；预热 + 三轮测量，每 rank 每轮输出 512 tokens，三轮 token 多重集一致。平均 TPOT 42.4218 ms，汇总吞吐约 47.1486 tokens/s。证据：`ubc-dp2-r4/{summary,repeatability}.json`、`service.log`、`restore.pid*.jsonl`。
4. **MemFabric DP1 完整 Decode：通过**。`memfabric-dp1-r7` 使用下述匹配的独立运行包与 C8 算子包；Graph 审计文件正常生成，预热及三轮重复性检查通过。驱动退出码为 0，平均 TPOT 19.1329 ms；完整数值见该目录 `summary.json`。

这些是六主层减层模型的功能回归结果，不代表完整 GLM-5.3 的质量或性能；未执行完整仓库测试、DP8 NPU 推理、原生 UMC 推理。UBC 本轮 MTP acceptance 为 0，不能据此宣称 MTP 提速。

## 复现步骤

先检查 `npu-smi info`、`docker ps` 和 vLLM 进程，只使用空闲卡，不重启其他人的容器或服务。共享模型和历史编译产物必须保留。

### CPU 测试

在可用节点的 `kvio-test` 内执行，`S` 指向待测 checkout：

```bash
S=/mnt/sfs_turbo/kvio/vllm-ascend
cd "$S"
PYTHONPATH="$S" python -m pytest -q \
  tests/ut/tools/test_a5_sparse_kv_runner.py \
  tests/ut/tools/test_a5_staged_restore.py \
  tests/ut/ops/test_model_runtime_safety.py \
  tests/ut/ops/test_asu_over_ubc.py \
  tests/ut/kv_offload/test_kvio_pd_worker.py \
  tests/ut/kv_offload/test_kvio_pd_protocol_scale.py \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/test_kvio_urma_config.py
```

### 快照与运行环境

保留 `$O/capture-launch.sh`、`capture-bootstrap/sitecustomize.py`、`run-capture.py`、`input/` 作为本次真实快照生成依据。新模型必须重新生成快照，不能把完整模型的 MTP 快照改名冒充六层模型快照。

复用本次快照时，先复制 `$O/env.sh`、`decode-env.sh`、`memfabric-env.sh`、`run-backend.sh` 到新的运行目录，并将脚本里的旧 worktree 路径替换为当前 `$S`，检查卡号、IP、端口和输出目录。输出目录必须全新，保留失败尝试日志。

容器内通过 root 读取 bob 所有的 checkout 时，仅在测试进程配置 Git 信任，供 runner 记录来源：

```bash
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory
export GIT_CONFIG_VALUE_0="$S" VLLM_ASCEND_REPO="$S"
```

### UBC 内存池和 Decode

在 node07 启动独立 exporter；确认端口未占用、内存足够，并等待日志 READY 及 endpoint 文件生成后再启动计算。endpoint 含运行时访问元数据，不提交到 Git；exporter 必须活到所有客户端结束。

```bash
# node07；NEW 是本轮新建的共享实验目录
umask 077
"$E/host_server" udmac0d1e2 192.168.0.60 29973 \
  "$NEW/endpoint.yaml" 68719476736
```

参考 `$O/ubc-config.json`，将 endpoint 改为本轮新文件；库和 kernel 使用 `$E/native/{libkvio_urma.so,kernel.o}`，companion 通过 `$E/python` 加入 `PYTHONPATH`。本次 `kvio_urma_device=udmac0d1e2`、`kvio_urma_aivs=2`、`kvio_urma_window=16`。其他物理卡需要先核对 URMA device 映射。

在 node03 的容器执行（`ENV` 为本轮修正后的环境脚本）：

```bash
python "$S/benchmarks/sparse_kv_offload/a5/runner/run_decode.py" \
  --model /mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117/model \
  --input "$O/input" --output "$NEW/ubc-dp2" --env "$ENV" \
  --cache-mode offload --transfer-backend kvio \
  --kvio-config "$(cat "$NEW/ubc-config.json")" \
  --dp-size 2 --main-layers 6 --expected-layers 7 --local-bs 1 \
  --memory-utilization 0.8 --port 18874 --kv-port 46373 --no-profile
```

核对驱动退出码、四轮 `completed=2`、`every_dp_reached_local_bs=true`、`repeatability.json` 的 `all_rounds_match=true`，以及两个 rank 的 Graph 捕获与恢复日志。KVIO 不生成 MemFabric 专用 `graph-bs*.json`。

### MemFabric 依赖与 Decode

`kvio:1115` 的默认环境不能直接完成本次 MemFabric 回归。使用 `$O/memfabric-runtime`（memfabric-hybrid 1.3.0，commit `4bad3e24285bf83524a365ff09c2c2db34d862ef`，CANN 9.1 构建）整体加入 `PYTHONPATH`，并将其 `memfabric_hybrid/lib` 加入 `LD_LIBRARY_PATH`。只复制 `libhcom.so` 或混用其他版本的 Python 扩展不足以修复初始化。

将 `$O/memfabric-opp/vendors/kvio_sfa_fp8_transformer` 前置于 `ASCEND_CUSTOM_OPP_PATH`，随后保留主仓库的 `vllm_ascend/_cann_ops_custom/vendors/custom_transformer`。该独立包提供 `aclnnSfaOffloadC8`，来自已保留的历史 CANN 9.1 FP8 验证产物；本次没有替换全局算子包。

参考 `$O/memfabric-env.sh`，使用上面同一个 runner，改为 `--transfer-backend memfabric --dp-size 1 --port 18875 --kv-port 46375`，去掉 `--kvio-config`，选择新输出目录。检查 `graph-bs1-dp0.json` 的 FULL 模式和 4 个 graph tokens，以及三轮 token 一致性。

## 排障记录

| 现象 | 原因及处理 |
|---|---|
| endpoint 不存在 | 64 GiB exporter 正在初始化；等待 READY，不能复用退出进程的 endpoint。 |
| Git rev-parse 返回 128 | 容器 root 读取 bob 的 worktree；使用上面的进程级 safe.directory。 |
| 内存规划函数拒绝 sparse_kv_offload_config | runner 加载旧源码副本；删除覆盖机制，直接使用产品实现，不能仅吞掉参数。 |
| MemFabric offload.initialize 失败 | 默认包缺少 libhcom 或混用版本；切换整套 CANN 9.1 匹配运行包。 |
| aclnnSfaOffloadC8 不存在 | 共享默认算子包未提供该 MemFabric 路径；仅本轮测试加载独立 FP8 C8 vendor。 |
| 退出时 EngineDeadError | runner 完成重复性检查后终止自己创建的服务进程组。必须同时核对驱动退出码和完整结果，不能单凭 shutdown 日志判成推理失败或成功。 |

## 合入约定

每次合入前，由 node05 的 bob 在干净主目录执行 `git pull --ff-only origin kvio-ubc`。若远端前进，先将新基线合入修复 worktree，处理冲突并重跑受影响验证；不得 reset 或覆盖未推送工作。验证通过后使用 `pengwwang <pengwang.xd@gmail.com>` 和 Signed-off-by 提交，合入 `kvio-ubc`，连同本文件一起推送。确认远端提交一致后，清理本次 worktree 和自建测试进程，保留模型、快照及原始证据。


### Cross-backend comparison boundary

The DP2 UBC and DP1 MemFabric rank-0 token hashes differ. Each backend is repeatable across its three measured rounds. Their parallelism and attention paths differ, so this run establishes functional replay and within-backend repeatability, not numerical equivalence between backends or a controlled performance comparison.
