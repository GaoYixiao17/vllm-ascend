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

Final operator hardware validation ran in the original **node05 `kvio-test`** container,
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

## Model integration status and reproduction — 22:31 CST

### 当前状态和结果边界

模型接入源码已补充 `UrmaModelStorage`：每个 TP rank 使用独立远端 arena，
真实 colocated Prefill 从完整 HBM cache 通过 native PUT 入池；Decode 的历史
partial tail 使用 native GET，已接受完整页使用 native PUT 回写；历史 miss
直接进入 fused Gather。补充 packed C8/FP8 Prefill、空 V plane、Graph 生命周期
和 step-boundary 错误检查。PD snapshot ingress 尚未接入。

| 验证层级 | 当前结果 | 实验证据，相对于实验根目录 |
| --- | --- | --- |
| CPU 接入、原 offload、C8、attention/config 回归 | 151 + 183 = 334 passed | `model10l/integration-cpu.log`、`model10l/config-attention-cpu.log` |
| Native Prefill PUT / historical tail GET / accepted PUT | Eager、Graph 均 PASS | `model10l/native-model-validation.json`、`.log` |
| node04 10L HBM 完整 Prefill + Decode | 65,536 输入、128 输出，Decode Graph replay 成功 | `model10l/node04/hbm/service.log`、`round-1.json` |
| HBM 首轮正式测量 | TPOT 25.5522 ms，TTFT 3.4803 s，128 token | `model10l/node04/hbm/one-round-summary.json` |
| node04 MemFabric 完整模型 | 启动期间容器再次停止，未获得有效 Decode 测量 | `model10l/node04/memfabric/service.log` |
| node04 fused URMA 完整模型 | 尚未启动，未获得模型 Decode/性能数据 | `model10l/node04/urma/launch.sh` 仅为准备好的脚本 |

HBM 在用户要求只跑一轮前已经完成五轮，输出 token 完全一致；后续对照只使用
`round-1.json`，不重跑五轮，也不拿五轮中位数与其他组的单轮比较。
TPOT 为 SSE 首个与最后一个输出 token 到达间隔除以 `completion_tokens - 1`；
TTFT 为发出请求到首个输出 token 的时间。它们是客户端测量。
MTP 首轮 drafted=378、accepted=1。

不能据此宣称 MemFabric/URMA 完整模型正确性通过或给出二者的加速比。
早先 node05 使用共享产品目录的临时 HBM 数据不属于本次同源码对照。

**node04 已按用户要求停止实验，不得因本文复现命令自动重启。**
截至停止核验，其原 `kvio-test` 为 STOPPED；我们的 worker 不再占卡，独享
8 GiB exporter 已终止。模型日志、原容器和启动配置保留，驻留服务未修改。
`model10l/node04/USER_STOPPED` 记录本次停止要求。后续在得到恢复指令前只做文档、
源码和只读检查，不运行下述 NPU 命令。

### 路径、环境与必要产物

下文命令是同集群复现记录，依赖已挂载的共享盘、Ascend SDK、模型和实验私有
构建产物；不是仅 clone 仓库就能运行的通用安装脚本。端点密钥、二进制、权重和
请求数据不提交 Git。Git 中包含算子、模型接入源码、CPU 测试和两个 NPU 验证入口。

```bash
H=/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117
S="$H/source"
R="$H/model10l/node04"
MODEL=/mnt/sfs_turbo/models/GLM-5.2-w4a4c4-mxfp4-10layer
```

- Git 分支：`dsa-offload-develop-kvio-ubc-fuse`；算子版本 `5d6831ad6`。
  模型接入改动与本文一并提交；复现模型路径时应使用本次更新后的分支。
- 只使用已有 `kvio-test`，不创建新容器。node05 使用 Docker；node04 的原容器
  位于 containerd 的 `kvio` namespace，两者不能混用 `docker exec`。
- node04 地址 `192.168.0.56`，node05 地址 `192.168.0.196`，网卡 `enp39s0f3`。
  SSH 使用用户指定的 `/home/bob/.ssh/id_ed25519_kvio_jump`，不复制或提交密钥。
- node04 模型环境记录为 vLLM `0.29.0+empty`，Python `3.12.13`，
  torch `2.10`、torch_npu `2.10.0.post4`，CANN `9.1`。
- 模型为 10 个主层加 1 个 MTP 层，11 个 safetensors 分片，约 50.16 GiB。
- 固定输入 `"$H/model10l/input/tokenize.json"` 的 `tokens` 长度为 65,536。
  SHA-256：`c95cee9582f783c87bd50ef104951ecda2a2d91190cdb170d8337f36f92f7150`。
- Native 库和 kernel：`"$H/native/libkvio_urma.so"`、`"$H/native/kernel.o"`。
  Torch companion 位于 `"$H/python"`，通过 `PYTHONPATH` 加载，未全局安装。
- 模型 Python package 冻结到 `"$R/runtime/vllm_ascend"`，三组共用。
  **必须先 `cd "$R/runtime"` 再 `python -m vllm...`**，否则容器默认工作目录可能
  优先加载共享产品目录，导致基线与待测代码不同。
- A5 C8 三输出绑定使用实验私有的
  `"$S/vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so"`。
  SHA-256：`dc0c45269e1817cdb99ade70997647ed73ce3740a0158256225c89a94147cca9`。
  它来自 acceptance 实验，不在 Git 内；不能直接假设基础镜像的绑定等价。

模型 OPP 使用以下两个目录，顺序不可丢失：acceptance 中的新 sparse 算子在前，
共享产品完整 vendor 在后，为 `AddRmsNormBias` 等公共算子提供依赖。
仅保留前者曾导致 `aclnnAddRmsNormBias` 缺失；未替换全局 OPP。

```text
/mnt/sfs_turbo/kvio/experiments/dsa-commit-acceptance-20261117/source/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
/mnt/sfs_turbo/kvio/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
```

MemFabric/URMA 的兼容依赖为同一实验私有的 MemFabric 1.3 / CANN 9.1 runtime：

```text
/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117/memfabric/runtime-1.3-cann91
/mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117/memfabric/extend
```

启动脚本已设置 SDK 环境、上述 OPP、`LD_LIBRARY_PATH`、保留 SDK 的 `PYTHONPATH`，
以及 `MF_HYBM_URMA_SWAP_SPACE_SIZE=64`。不要覆盖掉 SDK 的 Python 搜索路径。

### 构建和算子 / native 接入复现

以下在兼容的现有 `kvio-test` 环境内执行；先确认目标卡满足空闲条件。
Git 操作仍在 node05 的 bob 工作树进行，不在其他节点或容器内切分支。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
H=/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117
cd "$H/source"
bash csrc/kvio_urma/build.sh "$ASCEND_HOME_PATH" "$H/native"
MAX_JOBS=2 python csrc/kvio_urma/torch_extension/setup.py build_ext \
  --build-lib "$H/python" --build-temp "$H/binding"
export PYTHONPATH="$H/python:$H/source:${PYTHONPATH:-}"
```

`build.sh` 同时执行四个 C++ contracts。原 mapped ACLNN Gather 的独立构建证据为
`build-mapped.log` / `build-mapped.exit`；完整模型还依赖上文匹配的 C8 绑定和 OPP，
仅重建 native companion 不会补齐这些模型依赖。

为每次验证启动**独占且新的** 32 MiB Host exporter，不能连接模型正在使用的池。
以下 Host 端命令在 node05 shell 执行，保持 exporter 存活；客户端结束会发 QUIT。

```bash
H=/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117
gcc -O2 -Wall -Wextra -Werror -I/usr/include/ub/umdk/urma \
  "$H/source/benchmarks/ubc_fuse/host_server.c" -lurma -o "$H/host_server"
"$H/host_server" udmac0d1e2 192.168.0.196 29989 \
  "$H/endpoint-repro.yaml" 33554432
```

客户端在 node05 的已有 `kvio-test` 内，以物理 card7 作为逻辑 card0：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
H=/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117
export ASCEND_RT_VISIBLE_DEVICES=7
export PYTHONPATH="$H/python:$H/source:${PYTHONPATH:-}"
cd "$H/source"
python benchmarks/ubc_fuse/validate.py \
  --server 192.168.0.196 --port 29989 --endpoint "$H/endpoint-repro.yaml" \
  --library "$H/native/libkvio_urma.so" --kernel "$H/native/kernel.o" \
  --urma-device udmac0d0e2 --output "$H/validation-repro.json"
```

验证 native 模型接入时，先重新启动一个新的上述 exporter，再执行：

```bash
python benchmarks/ubc_fuse/validate_model.py \
  --server 192.168.0.196 --port 29989 --endpoint "$H/endpoint-repro.yaml" \
  --library "$H/native/libkvio_urma.so" --kernel "$H/native/kernel.o" \
  --output "$H/model10l/native-model-repro.json"
```

后者使用 metadata-only Host tensor 和真实 native 传输，检查 Prefill PUT、历史
partial-tail GET、accepted-page PUT、远端读回，以及 incomplete page 不提前清脏。
它运行 Eager 与 Graph，但不是完整 LLM Decode 测试。

CPU 回归入口（在依赖齐备、加载本分支 package 的测试环境执行）：

```bash
python -m pytest -q \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/test_dsa_prefetch.py \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/test_dsa_plan_backend.py \
  tests/ut/ops/test_urma_fused_gather.py \
  tests/ut/ops/test_urma_model_layout.py \
  tests/ut/attention/test_c8_colocate_prefill.py
python -m pytest -q tests/ut/test_ascend_config.py \
  tests/ut/attention/test_sfa_kv_offload.py
```

### 10L 模型对照参数

| 项目 | 三组共同设置 |
| --- | --- |
| 并行 | TP8 / DP1 / EP8，batch=1 |
| 输入 / 输出 | 固定 65,536 token / greedy 128 token，seed=1024，ignore EOS |
| 主模型 | `FULL_DECODE_ONLY`，capture size `[4]` |
| Draft | MTP3，draft `enforce_eager=true` |
| Cache | FP8，indexer FP8，block size 128，GPU blocks override 540 |
| 调度 | max model len 67,584，max batched tokens 1,024，async scheduling=false |
| 显存预算 | `gpu_memory_utilization=0.15`；首次 0.09 尝试因 KV 预算为负而未通过 |
| 专家多流 | `multistream_overlap_shared_expert=true`，始终保留开启 |
| KV prefetch | `prefetch_indexshare_kv=false`、`enable_prefetch_with_hidden_states=false` |
| 测量 | 预热 2 次，正式 1 轮；所有组用相同客户端和 token IDs 对比 |
| 通信 | HCCL buffer 128 MiB，AIV expansion，host/interface IP 使用实际节点地址 |
| 端口 | API 19025，VLLM 61520，DP master 61530，HCCL base 63520 |

HBM 不启用 sparse offload。MemFabric 使用 `transfer_backend=memfabric`、
`attention_backend=sfa_offload`。URMA 使用 `transfer_backend=urma_fused`、
`attention_backend=gather_sfa`。两种 offload 均为 `turbo_lookup`、
`async_maintain=true`、`keep_device_kv_cache=true`、Host budget 2 GiB、
`topk_buffer_size=4096`、`prefetch_top_k=2048`。
完整 JSON、SDK 环境和 CLI 参数保存在 `"$R/{hbm,memfabric,urma}/launch.sh"`。

URMA 模型池必须重新创建 exporter，旧 endpoint 对应的注册已失效，不可复用。
准备命令（当前 node04 已停止，以下仅记录，不执行）：

```bash
H=/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117
R="$H/model10l/node04"
"$H/host_server" udmac0d1e2 192.168.0.56 29989 \
  "$R/endpoint.yaml" 8589934592
```

模型 `urma_config` 指向上述 endpoint 以及 `$H/native` 中的库和 kernel。
本次配置的 NPU UDMA 映射为物理 0–3 `udmac0d1e2`、物理 4–7 `udmac0d0e2`；
换机器前应核实实际映射。队列参数为 `aivs=8`、`window=16`。

### 现有容器执行、空闲检查与停止

恢复测试前，应连续采样 **1 分钟**：每 15 秒读取一次 `npu-smi info`，共 5 次。
只有待用八卡均持续为 0%、显存足够时才运行 TP8 对照；不要仅依据单次 0% 判断。
本地本轮 fleet 采样文件位于 `/home/bob/kvio/fleet-monitor-latest-20261117/`，
历史模型实验保存了 `"$R/fleet-summary.json"`。采样期间若本次测试已在运行，
该节点总利用率也包含我们的负载，应结合测试进程识别。

节点上已有 `kvio-test` 就复用并按需 start；不另建容器。驻留模型有活动时停止
**我们的实验**，不停止驻留服务。node04 目前有明确停止指令，因此现在不 start。
未来恢复时，先检查容器状态和驻留负载，再使用对应容器运行时：

```bash
# node05: read-only check; start only when testing has been resumed.
docker ps -a --filter name=kvio-test
# docker start kvio-test

# node04: original container is in containerd namespace kvio.
ctr -n kvio containers list
ctr -n kvio tasks list
# If its existing task is STOPPED, delete only that stopped task record,
# then start the existing container. Do not delete/create the container.
# ctr -n kvio tasks delete kvio-test
# ctr -n kvio tasks start -d kvio-test
```

原 node04 运行方法为以下命令，每次只选择一组，前一组退出、卡重新空闲后再跑下一组。
**需要未来明确恢复测试指令后才执行。** 不要直接覆盖当前证据；先归档该组旧日志。

```bash
R=/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node04
ctr -n kvio tasks exec --exec-id fuse-repro-hbm kvio-test \
  python "$R/supervise.py" hbm
# Replace hbm by memfabric or urma for the corresponding single-round run.
```

`supervise.py` 在容器内启动 service 和 `client.py BACKEND 1`，记录该次 PID，
检测驻留服务 18767 端口的 established 连接，发现连接后终止我们的服务和客户端，
正式轮次完成也清理自己的进程组。该监控只覆盖这个服务入口，不能证明所有其他
NPU 活动都已被监测；仍需外部用卡检测。退出仅按保存 PID、命令行和进程组核验，
不得使用全局 `pkill python` 或停止驻留容器。

每组证据在 `"$R/BACKEND/"`：`service.log`、`client.log`、`status.json`、
`round-1.json`、`round-1-{before,after}.prom`、`summary.json` 和 `guard*.json`。
客户端检查输入/输出 token 数、保存完整输出 token IDs，并与 HBM `round-1.json`
逐 token 比较。`guard.json` 只是 heartbeat；没有成功的请求结果不能判定通过。

本轮 node04 原容器在 22:27 重启前检测到 STOPPED/exit 137，重启的是原容器；
随后 MemFabric 初始化期间又变为 STOPPED，未获得请求结果。22:30 用户要求停止后，
没有再启动 node04，独享 exporter 也已关闭。此前把图编译同步等待当作专家多流
故障的推断未得到证实：编译最终完成过，专家多流配置从未关闭。

### 尚未完成的验收

完整 MemFabric 与 URMA 模型 Decode、对 HBM 的 token 一致性和性能对照、kernel
trace、URMA KV prefetch overlap、PD snapshot ingress、真实链路故障恢复及
outstanding-DMA teardown 的 provider 保证仍未完成。不要把 334 个 CPU 测试或
native 接入夹具当作这些验收的替代。

## Follow-up: A5 Turbo default and node05 UBC retry

After the recorded node04 stop, the user authorized conditional idle-node
experiments on node04/node05, then prioritized **node05 UBC**. The original
node04 `kvio-test` was reused; its UBC launch was blocked by an active resident
service connection, followed by nonzero utilization on all eight cards.
Its unused exporter was stopped. No UBC model request ran there.

The node05 MemFabric attempt exposed an outdated manager factory restriction:
A5 allowed only `fused_lookup_update`. The factory now also accepts
`turbo_lookup`, and `SparseKVOffloadConfig.lookup_backend` now defaults to
`turbo_lookup` as requested. Explicit backend selection remains available;
A5's unsupported CPU-manager path is still rejected.

The subsequent node05 UBC attempt reached KV allocation and exposed packed C8
zero-length V allocation. It now creates an empty V tensor on the K tensor's
device instead of passing zero to the positive-size cache allocator. Restoring
packed FP8 Host views also preserves the original one-byte dtype and geometry.
The related CPU configuration/offload/attention/URMA regression suite passes
**370 tests**; evidence: `model10l/a5-turbo-full-cpu.log`.

Current retry directory:
`model10l/node05-ubc-20261117-225141/`. It contains `run-context.json`,
`runtime-fixes.json`, `idle-summary.json`, `urma/launch.sh`, `supervise.py`,
`client.py`, and the frozen `runtime/`. The failed cache-allocation attempt is
archived in `urma/attempt-1-empty-v/`. The next attempt reached Decode Graph
capture, where MlaPrologV3 rejected the legacy 512-wide hot K tensor: FP8
requires the same 656-byte packed single-plane layout as the full C8 cache.
That attempt is archived in `urma/attempt-2-fp8-hot-layout/`. Hot-buffer
allocation and both Lookup backends' C8 resident metadata now recognize FP8;
the regression checks BF16, INT8 and FP8 layouts.

This retry uses the existing node05 Docker `kvio-test`, node IP
`192.168.0.196`, resident-service monitoring port 18768, a fresh 8 GiB Host pool
on port 29991, and a fresh `endpoint.yaml`. Its GPU memory budget is 0.105;
540 cache blocks, 1024-token Prefill chunks, 64K input, 128-token output,
MTP3, main Decode Graph, two warmups and **one formal round** are retained.
`multistream_overlap_shared_expert=true` remains enabled. The one-minute
preflight showed all eight cards continuously at zero utilization.

The next retry is prepared, with the corrected runtime hashes in
`runtime-fixes.json`, but its latest one-minute zero-utilization preflight
found only 8.90 GiB free on physical card0. This is below the current model
budget; do not start until sufficient memory is available as well. Recreate
the dedicated Host exporter and endpoint before retrying; the previous one
has been stopped. Complete UBC model Decode and performance acceptance are
still pending. Node04 is not running our model experiment. Failed attempts
are not included as performance samples.

## 2026-11-18: low-memory retry and node08 start

The node05 low-memory retry kept MTP3, main Decode Graph, shared-expert
multistream and 540 blocks, with 256-token Prefill chunks, HCCL buffer 32 MiB,
`gpu_memory_utilization=0.085` and `kv_cache_memory_bytes=671088640`.
`model10l/node05-ubc-lowmem-20261117-234951/` failed during MTP head sharing:
whole-matrix `torch.equal` requested a temporary 924 MiB allocation.

MTP head equality is now compared in 128-row chunks. It preserves checkpoint
ownership, equality-based sharing, different-head retention and `torch.equal`
behavior for NaNs, empty/scalar inputs and strides. Its CPU suite passes 51
tests: `model10l/mtp-bounded-compare-cpu.log`. The subsequent NPU retry at
`model10l/node05-ubc-lowmem-mtp-20261117-235918/` passed model loading/head
comparison and reached KV allocation. It then failed a 44 MiB allocation with
only 40.63 MiB free on card0. This confirms removal of the observed head-compare
startup allocation; it does not establish model Decode acceptance. Failed test
processes and unused exporters were stopped, preserving the original container
and resident service.

The user then explicitly authorized node08. One-minute fleet samples initially
showed eight idle cards with 31.92 GiB free each and an existing `kvio-test`
(`kvio:1115`, only `sleep infinity` inside). The resident GPU worker processes
were outside this Docker container. New experiment directory:
`model10l/node08-ubc-20261118-001332/`.

Node08 parameters restore 1024-token Prefill chunks, HCCL buffer 128 MiB and
memory utilization 0.15, retain the explicit 640 MiB KV planning budget,
540 blocks, MTP3, shared-expert multistream, main Decode Graph, two warmups and
one formal round. Node IP is `192.168.0.26`, interface `enp39s0f3`; the private
Host exporter uses port 29991 and `endpoint.yaml`. All other model/SDK/OPP/native
artifacts follow the earlier reproduction instructions.

The existing node08 `kvio-test` was reused; no new container was created.
`host-driver.py` owns the exporter and invokes `supervise.py urma` through
`docker exec`. It monitors the resident API on port 8666 when available and
resident worker CPU activity/restarts when the API is not listening, recording
`resident-activity.json` and `resident-samples.jsonl`. CPU activity is a
conservative heuristic, not per-process NPU utilization. The experiment
supervisor stops only its own API/client groups on activity or stale monitoring.

At launch the resident workers restarted, then continued allocating HBM. Our
API startup began, but the monitor detected resident initialization activity
and stopped it before our NPU model started. Free HBM then fell from about
31.92 GiB to 5.48 GiB per card. This was a changing resident allocation, not a
UBC Decode result. The Docker container again contains only `sleep infinity`;
our unused exporter was also stopped. Evidence: `urma/service.log`,
`urma/guard-result.json`, `stopped-resource-change.json` and the resident monitor
files. Starting a later retry requires a fresh endpoint/exporter and another
idle/memory check; do not reuse the stopped exporter's registration.

## 2026-11-18: both backends on node03

The user moved both fused UBC and MemFabric to **node03**, sequentially on
physical cards 0–7 in the existing Docker `kvio-test`. The node05 waiting gate
was cancelled; it has no active experiment. No new container was created.
A fresh one-minute preflight (five samples, 15-second intervals) found zero
utilization on all eight node03 cards and at least 91.34 GiB free per card.

The shared frozen package and run metadata are under:

```text
/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node03-ubc-node05-mf-20261118-003138/
```

Despite the historical directory name, the current `run-context.json` places
both cases on node03. The active run directory is `node03-retry2/`, containing
`host-driver.py`, `supervise.py`, `client.py`, `urma/launch.sh` and
`memfabric/launch.sh`. Node IP is `192.168.0.214`; interface `enp39s0f3`, API
port 19025, HCCL base 63520, vLLM ports 61520/61530. Both launchers retain TP8,
EP8, 10 layers, 64K input, 128 output, MTP3, main Decode Graph, two warmups,
one formal round, 1024-token Prefill chunks, HCCL buffer 128 MiB, 540 KV blocks,
explicit 640 MiB KV budget and `multistream_overlap_shared_expert=true`.
Turbo Lookup is the default and is explicitly selected in both launchers.
UBC uses `gather_sfa`; MemFabric uses the direct `sfa_offload` C8 kernel.
The MemFabric 1.3 CANN 9.1 SDK and the two-directory OPP union described above
are required. The package working directory must be the frozen `runtime/`.

From node03, with idle cards and no experiment still running, reproduce
MemFabric using the existing container:

```bash
R=/mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/model10l/node03-ubc-node05-mf-20261118-003138/node03-retry2
python "$R/host-driver.py" "$R" memfabric
```

Archive the previous case logs before a retry. The driver checks free memory
and utilization before starting. During execution it monitors NPU device-file
owners with `fuser`, stopping only its own API/client groups if a new external
owner appears. Do not poll `npu-smi` every second while Prefill kernels run:
on node03 a query blocked beyond the old six-second monitor TTL, producing a
false resource-stop in the earlier `node03/` attempt. The resident monitoring
method and its samples are recorded in the active directory.

UBC initialization exposed an FP8 tail-clear compilation error: Triton cannot
store an integer zero through an FP8 pointer. `prepare_tail_pages` now passes
an INT8 byte view for one-byte caches, preserving the complete packed C8
payload, pointer and strides. Its BF16/INT8/FP8 regressions pass; the related
CPU suite reports **373 passed** in `model10l/fp8-tail-cpu.log`. UBC then passed
Decode Graph capture, accepted its first 64K request, but produced no token
for more than eight minutes. TP0/TP7 host stacks waited on the shared-expert
`router_output_ready` event. This is a stall observation, not proof of a
transport failure. Our service was stopped, with stacks and `stall-note.txt`
retained under `node03-retry2/`.

UBC exporters from interrupted live Prefill are quarantined with their remote
registrations retained (ports 29991 and 29992). Do not reuse those endpoints
or free their memory without proving in-flight DMA retirement. A further UBC
retry needs a fresh exporter, endpoint and port; update `host-driver.py` and
`urma/launch.sh` together. These quarantine records are in `node03/` and
`node03-retry2/`. MemFabric does not use either exporter.

MemFabric initially failed Graph initialization because the C++ offload
adapter and Meta dispatch recognized packed INT8 but not FP8. Both now route
`float8_e4m3fn` to the existing C8 specialization without changing its dtype.
The real compiled extension passes all **8 native Meta tests** (INT8/FP8,
compact/full plans, output padding) in `model10l/fp8-sfa-meta.log`. A subsequent
model attempt exposed one more INT8-only check in the inner C8 adapter; that
check now also accepts FP8. The rebuilt final extension passes 17 native Meta
and tail-layout regressions in `model10l/fp8-final-regression.log`. Its SHA-256
is `8e7d0ce9a61d76a8e1ca8debecb6f0481ab13de21a82c585413d35fd53e9f9aa`.
The model retry with this final extension passed the FP8 adapter checks but
failed to find `aclnnSfaOffloadC8`. Inspection showed the previous selective
OPP package did not contain this operator. Select **`sfa_offload`**, the
parent directory, rather than only `sfa_offload_c8`/`sfa_offload_c16`: the
attention CMake filter visits parent directories before their children.
A private replacement was successfully built in `opp-build-c8/` with the
parent selection and installed into `opp-c8/`. Both C8 ACLNN symbols were
verified by actually loading its shared library. The MemFabric launcher
prepends `opp-c8/vendors/custom_transformer` to the earlier two-directory
OPP union. The build script/log and installer log are in
`model10l/build-opp-c8.sh`, `model10l/build-opp-c8.log` and
`model10l/install-opp-c8.log`. Set `CMAKE_BUILD_PARALLEL_LEVEL=8` for the
nested dependency build as well as `--parallel 8` for the outer build.
No global CANN files were replaced.

The next attempt exposed a capture-time Host-to-device copy in mapped
tail-page preparation. The manager now passes a one-element view of its
existing `tail_addresses[plane + 2]` device row instead of allocating and
copying an address tensor during Graph capture. Packed C8 skips its empty
V plane; C16 independently uses the correct K/V address rows. All 28 tests
in the manager/tail-layout regression run pass (`model10l/tail-address-cpu.log`).
The latest node03 MemFabric retry includes this fix and the private C8 OPP. MemFabric acceptance is now complete as recorded below. UBC model Decode
and its direct performance comparison remain pending; failed attempts are
excluded.

The private full binding is built in `binding-build-fp8/`; build logs are
`model10l/build-binding-fp8*.log`. It is installed only into the experiment
source/frozen package, with no global package replacement. Native Meta
regression command, after sourcing the CANN environment and using the source
working directory:

```bash
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_sfa_offload_meta.py
```


### Node03 MemFabric: completed final implementation

The final model run completed two warmups and **one formal round**. The exact
result is `model10l/node03-memfabric-final.json`; per-request token IDs, SSE
events, usage and MTP counters are in `node03-retry2/memfabric/round-1.json`.

| Metric | Final formal round |
| --- | --- |
| Input / output | 65,536 / 128 tokens |
| TTFT | 3.907072 s |
| Client TPOT | 29.113069 ms/token |
| Repeatability | Both warmups and formal round agree |
| HBM reference | All 128 output token IDs match |

The HBM token reference is from node04; it is not a same-node performance
baseline. No fused-UBC speedup can be claimed because that case has not
completed model Decode. The final MemFabric run keeps TP8/EP8, MTP3, main
Decode Graph, Turbo Lookup and shared-expert multistream enabled. The guard
reports `client exited 0`. The API began shutdown after measurement; its
cleanup exceeded the supervisor's five-second grace period and it was
reclaimed with SIGKILL (`service_exit=-9`). This occurred after the client
had saved the complete request results; it is not an OOM or request failure
diagnosis. The original container remains available.

The Prefill error before this run was identified in the worker's CANN log as
`OffloadSparseCopyOps_0`: its MTE requires 32-byte-aligned addresses and
lengths, while one packed C8 row is 656 bytes. The final fix sends only fully
selected adjacent row pairs through SparseCopy. Unpaired boundary rows use
an exact-byte Host copy during colocated Prefill, preserving unselected
neighbor history, including history no longer authoritative in the main HBM
cache after Decode. This fallback does not run in main Decode. Earlier
versions and their measurements are archived under
`memfabric/attempt-8-before-exact-boundary/` and are excluded from final stats.

The final CPU suite has **35 passing regressions**, including INT8/FP8,
negative/out-of-range padding, aligned row pairs and exact boundary writes:
`model10l/mf-alignment-exact-cpu.log`. Actual node03 NPU tests pass for both
INT8 and FP8 with the real MemFabric 1.3/CANN 9.1 SDK, validating 1312-byte
aligned pair transfers and unchanged unselected neighbors. Evidence:
`node03-retry2/memfabric-alignment-npu.json`, `probe-mf-alignment.py`,
`probe-mf-alignment.sh` and `model10l/mf-alignment-exact-npu.log`.

Ruff check/format and `git diff --check` pass for these changes. The full
`format.sh ci` check remains unavailable because this container lacks
`pre-commit`; the exact failure is in `model10l/format-fp8-final.log`.

## 2026-11-18 HBM MemFabric 与 KVIO UBC 复现入口

本节区分生成链路完成、真实传输完成和 token 一致性通过。三者不能互相替代。
本次提交新增可审查的复现脚本；不提交原始日志、模型、wheel、二进制、密钥或远端注册 endpoint。

### 结果与边界

| 路线 | 模型与拓扑 | 已验证结果 | 尚未通过 |
| --- | --- | --- | --- |
| HBM | GLM-5.2 十个主层加原始 MTP，node04+node05 TP16 | 4096-token 真实 Prefill，128-token 输出；主模型 FULL_DECODE_ONLY Graph，MTP3，草稿 Eager | 减层模型不代表完整模型质量 |
| MemFabric | 上节 node03 最终十层运行，TP8/EP8 | 65536-token 输入，128-token 输出；两轮 warmup、一轮正式测量；与 node04 HBM 的 128 个 token 全部一致 | 不是本轮 TP16、4096-token 请求的同拓扑性能对照 |
| KVIO UBC | 与本轮 TP16 HBM 相同模型和输入 | 16 rank 注册真实 UbcRuntimeAdapter；Graph 重放；128-token 生成；实际 GET 和完整块 PUT | 输出前 7 个 token 相同，索引 7 开始分歧，数值一致性失败 |

TP16 HBM 与 UBC 的草稿统计均为 127 次 draft、381 个 proposed token、0 个 accepted token。
HBM 索引 7 的 token 为 `61484`，UBC 为 `29516`。两组相同的低接受率不能用于认定 UBC 导致接受率下降。
本轮没有测得可报告的 UBC 模型加速收益，也未验证完整深度模型。

### 已纳入仓库的脚本

脚本目录：`benchmarks/sparse_kv_offload/a5/reproduction_20261118/`。

- `tp16/launch_hbm.sh`：本次 HBM Graph 基线启动参数，参数 0/1 分别对应 node05/node04。
- `tp16/launch_capture.sh`、`capture_sitecustomize.py`：同模型 Prefill 捕获。
- `tp16/capture_client.py`：保存确切 4096-token 输入、128-token 输出和指标前后快照。
- `tp16/validate_snapshot.py`：CPU 校验文件及组件 SHA256、dtype、shape、块大小和 rank 摘要一致性。
- `tp16/launch_ubc.sh`、`ubc_sitecustomize.py`：独占池上的 UBC Decode；通过原 P/D 组件接收路径导入真实快照。
- `tp16/compare_client.py`：先确认本地 8 个 rank 已注册真实 UBC，再检查健康状态并请求；比较完整 token ID 序列和指标差值。
- `tp16/audit.py`：按协议 owner 规则核对各 rank 的导入完成与 GET/PUT 计数。
- `node03_memfabric/`：上节成功运行所用的监督器、客户端及启动脚本；其中 URMA launcher 是另一条诊断入口，不代表该路线已通过数值验收。

这些是现场脚本快照，保留实际实验路径与 IP，便于复核。迁移环境时需统一调整路径、地址、端口和镜像内依赖。
它们不是安装后即用的通用部署工具，也不会自动创建容器或加载模型。

### 版本和依赖

本轮 TP16 使用 `/mnt/sfs_turbo/kvio/vllm-ascend-tp16`，基线提交
`51f53d9a58a31ca00fcbb5ef16a162ac611ffeae`，其运行区当时另有未提交改动。
本目标分支采用 fused UBC 路线，包含更新的 MemFabric 修复；两者不是相同源码树。
不能将 TP16 成功启动或本次传输结果解释为对本分支当前 HEAD 的完整模型验收。
本次不把另一架构运行区的未提交补丁直接覆盖到 fused 实现。

TP16 所用通用算子库、UBC native library、kernel 和 companion 来源必须一并保留：

```text
/mnt/sfs_turbo/kvio/vllm-ascend-tp16
/mnt/sfs_turbo/kvio/experiments/glm53-ubc-node03-node05-20261117/native
/mnt/sfs_turbo/kvio/experiments/glm53-ubc-node03-node05-20261117/python
```

主模型为 `/mnt/sfs_turbo/models/GLM-5.2-w4a4c4-mxfp4-10layer`。
TP16 使用 node05 `192.168.0.196` 与 node04 `192.168.0.56`，每节点 8 张 Ascend950DT。
HBM/UBC 共用 max_model_len=4352、max_num_batched_tokens=256、max_num_seqs=1、
fp8 main/indexer KV、temperature=0、seed=1024、ignore_eos=true、输出 128 token。
HBM/UBC 都保持主模型 `FULL_DECODE_ONLY`、capture_sizes=[4]；草稿 `enforce_eager=true`。

### TP16 执行过程

1. 检查每卡剩余 HBM、现有任务、端口及模型文件。实验预算 `gpu_memory_utilization=0.065`，不停止其他服务。
2. 用 `launch_capture.sh 0/1` 启动两节点 HBM。将 `capture_sitecustomize.py` 放到其 PYTHONPATH 首部的 `capture-bootstrap/sitecustomize.py`。
3. 执行 `capture_client.py`。客户端等待健康检查，保存输入和指标，并触发 4096-token Prefill 捕获。
4. 执行 `validate_snapshot.py`。捕获钩子仅在 rank0 保存 payload，其他 rank 保存摘要；只有各 rank 的组件摘要与 rank0 全部一致时才能复用 rank0 文件。
   本轮 16 rank 各有 11 层、21 个快照组件，128-token block，共 32 个历史块。将 rank0 数据文件复制到第二节点再校验。
5. 在专用目录创建独占远端 Host DRAM 池，记录 exporter PID 和 endpoint。本轮 64 GiB、端口 30318：

   ```bash
   host_server udmac0d1e2 192.168.0.196 30318 /tmp/kvio-tp16-20261118/ubc/endpoint.yaml 68719476736
   ```

   `host_server` 是上述实验依赖目录中的原生 exporter。endpoint 包含注册信息，保留在实验目录，不入 Git。
6. 停止本轮 HBM 并确认其 worker 已退出、显存已释放。复制 `ubc_sitecustomize.py` 为两节点 `ubc/bootstrap/sitecustomize.py`，同步 endpoint。
7. 用 `launch_ubc.sh 0/1` 启动 UBC。`kvio_pd_tp_hosts` 必须按全局 TP rank 配置：前 8 个地址为 node05，后 8 个为 node04。
8. 执行 `compare_client.py`，然后在两节点分别执行 `audit.py`。必须同时检查输出、接收完成、组件哈希和实际 GET/PUT，不能仅根据 HTTP 200 或 Graph 捕获成功下结论。

### TP owner 与远端池布局

本轮独占池内部使用一个供 16 rank 共享的逻辑 main KV 区。
原生 P/D 协议只在 rank0 导入 main KV，其他 rank 接收 indexer/scale；完整块 PUT 也仅由 rank0 提交。
因此不能为每个 TP rank 单独添加 remote_base_offset：这会让非 owner rank 读到没有 main KV 的 arena。

快照每 rank 21 个组件，与在线接收组件数量不同：rank0 接收 21 个组件，rank1–15 各接收 10 个 indexer/scale 组件。
本轮修正共享 arena 后，各 rank 都完成接收，failed=0；每 rank 记录 50,037 个 GET 描述符，
16 rank 总计 800,592 个；rank0 写回 11 个 PUT，共 923,648 字节，其他 rank 不重复写回。

### 失败尝试与排除项

- 切换窗口内误连旧 HBM 的响应已归档为 `pre-cutover-invalid`，未计入 UBC 结果。客户端随后增加 UBC 后端身份检查。
- 第一次 UBC 初始化遗漏 `kvio_pd_tp_hosts`，在调度器检查处失败；补齐后重试。
- 失败后残留 worker 导致显存不足。只按日志 PID、工作目录及进程身份清理本轮 worker，未重置 NPU、未停止 DeepInfer。
- 错误分 rank arena 版本从第 0 个 token 分歧；修正为共享区后，首个分歧移到索引 7。两版结果不混合统计。
- Graph 捕获与真实 UBC GET/PUT 已完成，不等于输出一致性通过。下一步应固定相同解码输入，对索引 7 前后的 Lookup、KV、Attention 输出和 logits 做逐层比较；也需要对称 P/D HBM 控制来排除调度路径差异。

### 原始证据位置

本轮 node05 `kvio-test` 内：`/tmp/kvio-tp16-20261118/`；node04 containerd `kvio` namespace 的 `kvio-test` 使用同名目录。
本机归档：`/home/bob/kvio-experiments-20261118/ubc/`，其中
`validation-result.json`、`rank0-7-audit.json`、`rank8-15-audit.json`、HBM/UBC response 和 metrics 是最终对照依据。
临时脚本、原始日志及模型快照仍保存在仓库外。node02 的减层尝试不属于通过结果，其 `kvio-test` 已按用户要求停止。
