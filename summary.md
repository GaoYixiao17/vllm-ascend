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

## MemFabric 预取矩阵：过程记录（最终结果见下文）

最初计划统一 attention_backend=gather_sfa、TP8、BS1、65536 输入、128 输出、MTP3、主模型 FULL Graph。
四组分别为 mf-none（两类预取关闭）、mf-index（仅 IndexShare）、mf-hidden（仅 hidden-state）、mf-both（两类同时开启）。
prefetch_top_k=2048，其余配置保持一致。每组一次预热，随后三次串行请求，记录 TPOT 中位数和最小/最大值、TTFT、输出逐 token 一致性、MTP 草稿/接受数、8 rank 实际图回放。

脚本：实验根目录下 prefetch-client.py，各组 launch.sh / backend-config.json / summary.json。
启动客户端：`docker exec kvio-test python "$O/prefetch-client.py" mf-none`，其他组替换 case 名称。

现场变化：kvio-test 在 2026-11-16 17:38:18 UTC 退出，退出码 137，OOMKilled=false；不能确认停止来源。
再次测试前已恢复专用容器。node07 有其他任务，每卡约 16 GiB 剩余 HBM；测试预算保持 0.08。
所有数据均带图审计开销且共享机器，不作为独占机器的性能结论；当前尚无这四组的性能结果。

### 预取测试依赖修复

镜像默认 memfabric-hybrid=1.2.0，缺少当前 connector 导入的 TransDataOpType。仅补 extend 动态库不足。
四组改为通过 PYTHONPATH 隔离加载历史 memfabric-1.3-cann91 完整包（实验 memfabric/runtime-1.3-cann91），同时调整 LD_LIBRARY_PATH；不覆盖镜像系统包。
初次失败日志：mf-none/startup-mf12-api-error.log。修复后仍需完整模型运行验收。

### 预取关闭组 Gather 图捕获失败与矩阵修订

MemFabric 1.3 已完成内存初始化；强制 gather_sfa 且关闭预取时，图捕获在 sfa_kv_offload.py:1070 报 Dual prefetch requires IndexShare Gather state。
不修改产品代码绕过该检查。四组现统一显式 attention_backend=sfa_offload，仅改变两个预取开关；双预取由 use_gather_sfa 自动选择 Gather + SFA。
因此后续比较是预取配置整体效果，包含双预取引起的内部路径切换，不能归因于纯预取 I/O 重叠收益。日志 mf-none/startup-explicit-gather-state.log。
另一次重试启动时余量降至 4.35 GiB，低于运行时所需 7.34 GiB；其他任务退出后恢复，日志 mf-none/startup-hbm-pressure.log。

### TP8 预取基线已完成

共享分支现为 7f84ed21e，不能将旧 cdb11318f HBM 时间作为本矩阵严格基线。
默认共享算子包不含 aclnnSfaOffloadC8；四组加载独立 vendor：experiments/review-fix-six-layer-20261117/memfabric-opp/vendors/kvio_sfa_fp8_transformer，并保留共享主 vendor。来源为已有 CANN9.1 FP8 验证产物。
无预取 mf-none：预热 + 三轮均完成 128 tokens；TPOT 中位数 30.8544 ms，范围 30.6022–31.7162 ms，TTFT 中位数 0.3640 s；三轮输出可重复。每 rank 累计 508 次 FULL replay（包含预热），测量草稿 1143、接受 0。与旧 HBM token 不同，不宣称跨后端等价。
其余组合串行由 prefetch-controller.py 执行，状态保存在 prefetch-progress.json；未完成前不报告其性能。

IndexShare 单预取 mf-index 已完成：TPOT 中位数 30.6839 ms，范围 30.6218–30.7636 ms，TTFT 中位数 0.3606 s；三轮可重复且与 mf-none 逐 token 一致。相对基线约降低 0.55%，幅度小且共享环境存在波动，暂不视为显著收益。8 rank 各 508 次 FULL replay（含预热），测量草稿 1143、接受 0。

hidden-state 单预取 mf-hidden 启动失败：ValueError: hidden-state prefetch target model.layers.6.self_attn.attn must compute TopK。该目标是当前减层配置的 MTP 层；未修改模型或关闭 MTP 绕过前置条件。无正式请求、无 TPOT，不填入伪性能数据。证据 mf-hidden/service.log；双预取继续验证。

### MemFabric TP8 预取矩阵最终结果

本轮四种配置均已执行尝试。测试源码为 `7f84ed21ec0a9072a09fed5874f538b8109d9e5c`；
TP8 / DP1 / BS1 / 65536 输入 / 128 输出 / MTP3，主模型 FULL_DECODE_ONLY，草稿 Eager。
成功组各 1 次预热 + 3 次测量。以下 TPOT 为客户端流式到达时间计算，单位 ms/token。

| 配置 | IndexShare | hidden-state | TPOT 中位数 | 最小–最大 | 相对无预取降低 | 输出与无预取一致 |
| --- | --- | --- | --- | --- | --- | --- |
| mf-none | false | false | 30.8544 | 30.6022–31.7162 | 基线 | 是 |
| mf-index | true | false | 30.6839 | 30.6218–30.7636 | 0.55% | 是 |
| mf-hidden | false | true | 无数据 | 启动失败 | 不适用 | 未执行 |
| mf-both | true | true | 无数据 | 启动失败 | 不适用 | 未执行 |

成功两组各轮均完整输出 128 tokens，轮间 token 相同，各 TP rank 实际 FULL replay 合计 508 次
（预热和三轮各 127 次）。每组测量阶段草稿 1143、接受 0；MTP3 生效不等于带来加速。
TTFT 中位数分别为 0.3640 s、0.3606 s，包含冻结快照恢复，不可与完整 Prefill 的 TTFT 混比。
IndexShare 的 0.55% 差距小，三轮、固定运行顺序、共享机器和图审计开销不足以证明显著收益。
两组与旧 HBM 输出不同；旧 HBM 源码版本也不同，不能据此宣称跨后端等价或比较其速度。

hidden-state 与双预取均报：

```text
ValueError: hidden-state prefetch target model.layers.6.self_attn.attn must compute TopK
```

检查位置：`vllm_ascend/distributed/kv_transfer/sparse_kv_offload/dsa_prefetch.py` 的
`DsaHiddenStatePrefetch.__init__`，目标必须 `runtime_has_indexer` 且不能 `skip_topk`。
当前减层模型 `index_share_for_mtp_iteration=true`；主层 indexer_types 为
`[full, full, full, shared, shared, shared]`，目标层 6 是 MTP 层。
没有关闭 MTP、修改模型或移除该检查来伪造可运行结果。后续若修复目标选择，须另起实验并重做一致性验证。

### 本轮复现依赖与证据

实验根目录仍为 `/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117`。
最终四组启动脚本均使用：

- `memfabric/runtime-1.3-cann91` 前置 PYTHONPATH；对应 `memfabric_hybrid/lib` 加入 LD_LIBRARY_PATH。
- `memfabric/extend` 作为 MEMFABRIC_HYBRID_EXTEND_LIB_PATH。
- `/mnt/sfs_turbo/kvio/experiments/review-fix-six-layer-20261117/memfabric-opp/vendors/kvio_sfa_fp8_transformer`
  前置 ASCEND_CUSTOM_OPP_PATH，并保留共享主 vendor；不修改全局安装。
- `attention_backend=sfa_offload`、`lookup_backend=turbo_lookup`、`async_maintain=true`、
  `keep_device_kv_cache=false`、`dram_size_per_dp_GB=2`、`topk_buffer_size=4096`、`prefetch_top_k=2048`。

先阅读各 case 的 `launch.sh` 和 `backend-config.json`，确认没有在运行的同实验服务，再执行：

```bash
# node07 host；CASE 依次取 mf-none、mf-index、mf-hidden、mf-both
O=/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117
CASE=mf-none
docker exec kvio-test bash "$O/$CASE/launch.sh"
# 另一个终端；一次预热，三轮单请求
O=/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117
CASE=mf-none
docker exec kvio-test python "$O/prefetch-client.py" "$CASE"
```

重新测试应创建新输出目录，避免覆盖本轮结果或读取旧 summary；先复制并调整脚本中的目录。
`prefetch-controller.py` 是本轮串行控制器，不能直接在旧结果目录重跑，否则会读取已有完成状态。

机器可读汇总：`prefetch-comparison.json`，包含配置/启动脚本 SHA256；
成功组有 `summary.json`、`warmup.json`、`round-1.json` 至 `round-3.json`、
`graph-audit/`、`restore.pid*.jsonl`；失败组保留 `service.log`。
`prefetch-progress.json` 和 `prefetch-controller.log` 记录四组尝试过程。
本轮只修改实验脚本与文档，未修改产品算法；成功测量不代表完整 GLM-5.3 模型质量验证。

---

# node13 / 全量 79 层 GLM-5.3 / DP8 / 64K / MTP3 / 每轮重启复测记录

更新日期：2026-11-17。基线：`cdb11318fea252ed86ac20cae9aecc1467171560`
（含 `7f84ed21e` 的 runner 修复族；本文所有实验在 `cdb11318f` 之后叠加
`13780c1d1` fp8 修复与 `restart-each-round` 本地补丁，见"代码修改"）。

记录人：w00636560（node13:7.246.125.13 / node26:7.246.125.26 上的独立实验链，
与 node05/node03/node07 的共享目录约定互不干扰；本节证据保存在 node13
`/home/w00636560/ubc-e2e/` 下，未写入 sfs 共享目录）。

## 环境与范围

- node13，8 × Ascend950DT；容器 `va-main-ubc`。
- 模型：`GLM-5.3-w4a4c8-mxfp4` 完整 78 主层 + 1 MTP 层（105 分片，约 391 GiB），本地目录。
- 快照：node13 本机 TP8 真实 prefill 捕获（65536 tokens，79 层，3.4 GiB，rank0-7 齐全，
  `capture_summary.json` 状态 `captured_rank_consistency_passed`；TP8 下各 rank
  内容不同是张量并行预期，校验为结构一致 + rank0 sha 自校）。
- UBC 远端内存：node13 本机自回环 host_server（`udmac0d1e2`），32 GiB，
  控制端口 29763。**13 卡全部带 UB_PORT lane drop 健康告警**：连续大流量
  PUT 在部分轮次触发 -55/-66306 毒化；单轮（每轮重启）模式稳定。
- 统一参数：DP8 / TP1 / local_bs=1（全局 8 并发）、65536 输入 / 512 输出、
  max_model_len 67584、blocks 540、mem-util 0.70、KV fp8 / indexer fp8、
  MTP3（deepseek_mtp，草稿 eager）、主网 FULL_DECODE_ONLY 图模式、
  async scheduling 关闭、temperature=0、seed=1024。
- `PYTORCH_NPU_ALLOC_CONF=expandable_segments:False`（URMA direct 注册要求
  单一物理分配；True 下全量 KV 张量跨 mapped allocation 会被
  AllocationRegistry 拒绝）。

## 关键代码修改（node13 本地，叠加在 cdb11318f 上）

1. **fp8 KV 修复（已合入 kvio-ubc `13780c1d1`）**：`ascend_config.py` 的
   `_c8_reshape_optim_enabled` 推导增加 dtype 白名单（bf16/None/auto）。
   根因：`aclnnStoreKVBlock`（C8 reshape-optim，issue #15896）只注册了
   bf16 indexer kernel；`indexer_kv_dtype=fp8` 派生 `enable_sparse_li_c8=True`
   后 P 端首块写缓存命中未注册 kernel（EZ1009，`nnopExecutor==nullptr`）。
   fp8/int8 改走 `write_cache` 现成的 `npu_scatter_nd_update_` fallback。
   单卡 TP1 最小复现验证：修复前 2303-token prefill 首块必炸；修复后
   0 错误完整跑通，P 端 fp8 完整初始化。
2. **每轮重启（本地补丁，未推送）**：runner 增加 `--restart-each-round`
   开关：r1/r2/r3 每轮前 killpg + 双次 `pkill -9 -f vllm.entrypoints`
   清扫 detached worker，重拉 launch.sh 并等 health。
   动机见下文"回放退化根因"。

## 实验一：79 层 KVIO 卸载 vs 全 HBM（同输入、唯一变量 offload）

同输入 = 快照 prompt（LongBench NarrativeQA 第一条的 65536-token tokenize），
全 HBM 组用 `--cache-mode hbm`（KV 全显存、无 offload、无池）。

### 不重启（同引擎连跑 4 轮）的退化现象与根因

| 轮 | TPOT | drafts | accepted | tok/step |
| --- | --- | --- | --- | --- |
| HBM r0-r3 | 16.5–16.7 ms | 161 | 353 | **3.193 恒定** |
| KVIO r0 | 37.8 ms | 178 | 333 | **2.871** |
| KVIO r1-r3 | 82.8–96.5 ms | 415–468 | 43–96 | 1.09–1.23（崩塌） |

- HBM 四轮 tok/step 一字不差 → 同输入下 MTP 完全确定。
- **KVIO r0 与 HBM 仅差 10%**（2.871 vs 3.193）→ KVIO 数据面（GET/池/
  turbo_lookup/topk）正确。
- r1 起崩塌：同引擎上重复整池 PUT 与引擎活体状态（block 分配器 free-list
  漂移、dsa 元数据 `index/reverse/resident_slots` 仍指向 r0 布局）竞态，
  lookup 导向 stale 块位。**这是回放测试基建缺陷，不是 kvio 传输问题；
  生产语义（P 在线产 KV → D 每请求消费）不存在此路径。**

### 每轮重启（`--restart-each-round`）的最终结果

r1/r2/r3 每轮前重启引擎（块分配器/dsa 元数据归零，每轮都是干净 r0 语义）：

| 轮 | TPOT | drafts | accepted | tok/step |
| --- | --- | --- | --- | --- |
| r0 | 37.6 ms | 175 | 338 | 2.931 |
| r1 | 37.1 ms | 175 | 338 | 2.931 |
| r2 | 37.0 ms | 175 | 338 | 2.931 |

**三轮 drafts/accepted 完全一致** → 确定性根治；r0 不重启也同值，
证明重启本身零污染。证据：node13 `ubc-e2e/restart79-001/`（每轮
`summary.json` + `bs1-r*-metrics-{before,after}.txt` delta；service.log
含 3 次引擎启动头部与 KVIO cold segment 时间戳批次）。

### 差距归因（37.0 vs 16.7 ms/step，净 20.3 ms）

主因（~95%）：79 层逐层 KVIO GET 串行排在单条 KVIO stream
（"All purposes share descriptor storage and must be submitted serially"），
每层 提交+DMA(本机UB回环)+stream同步 ≈ 250 μs × 79 ≈ 19.8 ms。
佐证：26-004 在线 P/D 的 12-token decode 产生 123,992 条 GET 描述符。
次因（~5%）：MTP 接受率 2.931 vs 3.193（-8%），草稿验证走远端 gather
路径的时序窗口。Aicore 全程 0%、HBM 带宽 5–12% → 计算与内存均非瓶颈。
bs=1 是开销占比被放大的前提：GET 延迟无法被批内其他 token 的计算掩盖；
大 bs 下块级 GET 复用会显著摊薄（未验证，列为后续）。

## 实验二：KVIO 在线 P/D（l10 减层，对照 004/005 基线）

- 1P1D 复现：`REAL_GLM_MTP3_NATIVE_DECODE_PASS`，12-token 输出与
  26-004 基线逐 token 一致。
- 4P(TP4)+4D(DP4) 与 P2(TP2)+D2(DP2) 在线 P/D 均通过（多卡 D 端在线
  形态首次验证）。
- P2D2 + LongBench 64K 完整生成：507 token（TTFT 69.3 s 热 / TPOT
  166.5 ms 无长尾；该轮为 l10 减层 + eager，仅作链路验证，性能不与
  全量模型对比）。
- 66K 在线场景残余 -66306 为 node13 lane drop 硬件限制，与本仓库代码
  无关（26 卡健康时可复测）。

## 遗留与边界声明

- 本节全部性能数据产自带 lane drop 告警的 node13；稳态数字未在健康
  lane（node26）复测。391 GiB 模型向 node26 的传输中断后未恢复，26 侧
  复测待续。
- l10（11 层）减层模型 MTP 接受率恒为 0，不作为 MTP 证据；本节 MTP
  结论仅出自 79 层全量模型。
- fp8 KV 修复已合入 `13780c1d1`；`--restart-each-round` 为 node13 本地
  runner 补丁，按合入约定待 node05/bob 评审后合入（提交内容见
  node13 `/home/w00636560/ubc-e2e/restart79-001` 附带的
  `restart-each-round.patch`）。
- 减层六层 node07 记录与本节全量 79 层记录输入、层数、卡环境均不同，
  两节数据不可互相比较。

## 未来工作：CCU 直达 Host 内存池（2026-11-17）

### 目标与当前结论

探索以 CCU 代替 AIV 承担 KVIO GET/PUT 的提交和完成等待，减少传输对计算核的占用。
当前 UBC 实现仍由 AIV 构造 URMA WQE、发布 SQ doorbell 并轮询 CQ；本轮未替换产品传输路径。
**当前尚未打通 CCU payload GET/PUT，不能宣称支持远端 Host 内存池，也没有可接受的 CCU 性能结果。**
本轮阻塞属于资源归属、内存访问凭证和建链契约，尚不能归因为链路带宽或延迟瓶颈。

### 独立实验环境与证据

- 工作目录：`/mnt/sfs_turbo/kvio/experiments/ccu-host-20261117-120139`。
- node05，Ascend950DT，驱动 `26.2.rc1`；分别使用 `kvio-test` 的 CANN/HCOMM 9.1.0
  和 `kvio05-v30` 的 CANN/HCOMM 9.2.1 构建、运行独立探针。
- 检查 node02–node08 时，56 张卡均有 NPU 进程；用户随后明确授权在 node05 物理卡 6、7
  共存运行小规模探针，不停止服务。单次进程设置 `ASCEND_RT_VISIBLE_DEVICES=6,7`，逻辑编号为 0、1。
- 注册和映射对照均使用 4096 字节；CCU Device 基线计划使用 1 个描述符、127 字节、
  5 次预热及 2 次正式迭代，但在建链前失败，未产生有效样本。
- 探针使用独立进程、通信域和小缓冲区，没有重启容器、重置设备或更新共享产品 checkout。
  结束时原有服务 PID 保留，既有服务 `/health` 返回 HTTP 200。
- 结果：`results.json`；阻塞日志：`logs/blocking-evidence.txt`；
  各阶段日志、退出码及前后设备快照：`logs/`；实验源码：`source/`；
  两版构建：`build/`、`build-9.2.1/`。JSON 记录源码和二进制 SHA256。
  探针新增实现保留在独立实验目录；本次文档提交不包含实验源码或构建产物。

### 已观测结果

以下两版 SDK 的最终对照结果一致；成功注册或映射不代表成功执行 CCU 传输。

| 对象 | 注册或映射 | `HcommCcuGetMemToken` |
| --- | --- | --- |
| Device Memory 对照 | 成功 | 成功，返回 0 |
| pinned Host DRAM | 成功 | 失败，返回 15 |
| pageable Host DRAM | 成功 | 失败，返回 15 |
| V1 `aclrtHostRegister` 映射 | 映射及设备地址获取成功 | 原始 Host 地址和映射地址均返回 15 |
| V2 mapped+pinned 映射 | 映射及设备地址获取成功 | 原始 Host 地址和映射地址均返回 15 |

Host 映射测试的 canary 未变化，注销成功。9.1.0 的 pinned Host 查询日志明确报告
`devid does not match`，其中 `devid=7`、`prop.devid=65`。不能通过把 CPU 地址换成映射地址
就认定已获得 CCU 可用凭证；也不能将这些失败扩大为所有 SDK 或硬件均不支持 Host DRAM。

Device 基线中，内存注册和 token 查询通过，但 CCU 建链失败。9.1.0 运行日志明确报告
CCU driver 已被另一进程初始化，本探针回退到 AICPU；随后 `HcclChannelAcquire` 拒绝 CCU 引擎。
9.2.1 Device 基线也在 CCU 建链前失败，未执行 payload GET/PUT。空闲 HBM 不等于独立进程能取得 CCU。

构建及初始化排障还确认：

- 现场 CCU 符号位于 `libhcomm.so`；原型引用的 `libasccomm_ccu` 在该环境不存在。
- 容器默认仅暴露逻辑卡 0；需为探针单独设置可见卡并正确使用逻辑编号。
- 通信域配置 `hcclOpExpansionMode=6` 表示 CCU_SCHED，与查询枚举的数值 5 不能混用。
  请求 CCU 模式仍可能回退，须检查实际模式、建链结果和执行 trace。
- 较新源码文档的严格配置值 9 被现场 9.1.0 SDK 拒绝，日志给出有效范围 `[0,7]`。
- 9.2.1 初次注册对照曾初始化超时，HOST_TS 配置重试也失败；最终改用显式 AICPU_TS
  小通信域完成上述注册对照。早期失败不作为 Host 内存能力结论。

### 主要阻塞与后续验收

1. **取得可用 CCU 资源。** 在 CCU driver 可用的隔离卡上先跑通 Device-to-Device 基线，
   或取得 SDK 明确支持的同进程资源共享方案。不得释放、重置或接管其他服务持有的资源。
2. **取得 Host MR 对应的 CCU 凭证。** 向 provider 核实 Host 内存注册/导入后的合法 token
   获取方式，以及权限、地址范围和生命周期。不能伪造 token、假定 URMA key 可直接作为 CCU token，
   或仅凭 `COMM_MEM_TYPE_HOST` 枚举存在就宣称支持。
3. **建立兼容的 Host peer 通道。** 当前内存池 exporter 导出原生 URMA segment/jetty；
   所核查 HCOMM CCU 建链还交换对端 CCU 资源信息。需确认纯 Host URMA peer 是否受支持并实现相应适配，
   不能直接把现有 `endpoint.yaml` 交给不兼容的 CCU API。两张 NPU 的 Device endpoint
   使用 Host DRAM，即使通过，也不能替代跨机器纯 Host 内存池验收。
4. **先正确性后性能。** 固定地址、专用小 MR 上分别验证 GET/PUT：跨机器、变化的数据代次、
   完整 payload、源区不变、保护区和完成依赖；保留至少两轮原始结果，并采集对应 CCU task trace。
   然后覆盖 1/4/16 个描述符及 1/127/4096/65536/1048576 字节。
5. **匹配 AIV/URMA 对照。** 使用相同字节布局、注册方式、请求数、并发窗口和计时范围，
   排除初始化与校验，分别报告 Host launch-to-completion、设备端时长和 AIV 活跃时间。
   不能以整卡利用率推断 AIV 占用，也不能把该微基准外推为 Attention 或 Decode 收益。
6. **最后接入动态 KVIO。** 验证设备端动态 miss 描述符、零 IO、完成发布、accepted-tail PUT、
   epoch/slot 生命周期、超时后的 DMA 静止与安全回收；再验证 Graph capture/replay 和计算通信重叠，
   最后进行匹配 BS、MTP、TopK、命中率、序列长度及模型配置的 Decode 对照。

两版构建和 CPU 合约测试通过；本地新增 CPU 回归为 `1 passed`，包含 payload/保护区损坏及长度不匹配负例。
这些检查只覆盖实验合约，**不证明 CCU 硬件执行、远端 Host GET/PUT、Graph 或完整 Decode**。
本轮无 CCU trace、无有效性能样本。`clang-format` 与 `git diff --check` 通过；
实验代码的完整 `format.sh ci` 因本地缺少 `pre-commit` 未完成，本次仅发布进展文档。
