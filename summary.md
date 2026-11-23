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

## 2026-11-18：统一 Gather 接口、共享远端 arena 与 node02 六层验证

### 代码基线和部署

本轮基于 fuse 分支 `083b5ee27` 实施接入。统一测试目录为
`/mnt/sfs_turbo/kvio/experiments/ubc-fuse-integrated-20261118`，下文记为 `R`。
`R/source` 保存最新源码，`R/python` 保存主扩展，`R/native` 保存 native library 和
kernel，`R/artifact-sha256.txt` 保存构建产物和源码归档摘要。修改后的 Python
存储代码也有独立摘要。测试使用现有 `kvio-test`，endpoint 注册信息、权重和原始
日志保留在实验目录。线上 P/D ingress 的接入仍待实现。

主扩展与 native kernel 在 node05 的 CANN 9.1.0、Python 3.12、
PyTorch 2.10.0+cpu、torch_npu 2.10.0.post4 环境构建成功。主扩展采用项目
CMake 构建，SoC 使用 `ascend950dt_9582`。初次 `setup.py build_ext` 因归档缺少
Catlass 子模块退出，随后使用现有 CANN/OPP 完成独立主扩展构建。

### 实现变化

- 主扩展注册 `torch.ops._C_ascend.dsa_kv_gather.urma` 重载，显式传入持久
  context、注册区、workspace 和远端 plane 布局。context 与设备传输实现移到
  `csrc/attention/dsa_kv_gather/`，共用原 Gather 的 miss、页表、slot 和 ready 逻辑。
  独立 companion 改为加载主扩展的兼容入口，已有 `kvio_ubc` 接口继续注册。
  底层 ABI4 provider library 与 device kernel 仍独立构建。
- 同一 TP 组使用共享远端 main KV arena，组内 rank 0 导入和写回，其他 rank
  读取同一地址。DP 副本默认使用不重叠基址，实例可显式设置 `remote_base_offset`。
  初始化检查各 rank 的布局一致性。hot KV、tail、队列和 workspace 由各 rank 持有。
- URMA 初始化使用 meta plane 描述容量，跳过 MemFabric SHARED 初始化及 Host
  GVA 广播恢复。profile 预算纳入 native 队列和 descriptor 工作区。
- 完整页写回在 PUT 前后校验本地状态，全 TP 确认成功后清 dirty，仅 owner 记录
  物理 PUT。错误归约使用返回张量，覆盖 communicator 返回新张量的情形。
- 初始接入在每层 Prefill PUT 后做 `_agree()` 和 `pool.check()`，模型测试在 MTP
  Prefill 中出现等待。现已改为异步提交 Prefill，在已有 sampler/writeback 边界做
  全 TP 完成确认，避免逐层 Host 等待。该改动的回归和 TP8 存储测试通过，包含
  MTP/shared-expert 的模型执行仍有未解决停顿。
- READ 的 576 B 分块来自早期小块验证。A5/Host 查询报告
  `max_read_size=268435456`、`max_write_size=268435456`。READ 现按 256 MiB
  上限分块，656 B 行编码为一条 WQE。边界、超过 4 GiB 的逻辑传输与地址溢出
  契约已覆盖。node02 TP8 真机也验证了 83,968 B READ 的完整字节。

### 已完成验证

| 检查 | 结果 | 证据位置 |
| --- | --- | --- |
| 四个原生 C++ 契约 | 通过 | node05 `/tmp/kvio-integrated-20261118/native-build.log` |
| 主扩展构建与实际重载注册 | 通过 | node05 `/tmp/kvio-integrated-20261118/main-build4.log`、`import.log` |
| 最新同步修正及原有 manager/prefetch/attention/packed KV 回归 | 203 passed | `R/results/node02/regression.log` |
| Gather 独占池真机用例 | 78 项通过 | `R/results/node02/operator-result.json` |
| Prefill PUT、历史 tail GET、完整页 PUT、不完整页保留 | Eager、Graph 通过 | `R/results/node02/storage-result.json` |
| TP8 单写多读、两轮 payload 更新 | 8 rank 全部逐字节通过 | `R/results/node02/tp8-pass/rank0.json` 至 `rank7.json` |
| node05 十主层 HBM、TP8、MTP3、主模型 Decode Graph | 两轮 4096 输入、128 输出，token ID 一致 | `R/results/node05/hbm/result.json`、`response-0.json`、`response-1.json` |

TP8 存储夹具使用两个 656 B plane，只有 rank 0 注册两个源 plane，8 rank
共享 167,936 B arena，各 rank 对两轮数据做 83,968 B READ 并核对字节。
首次夹具设置了不合法的 `HCCL_CONNECT_TIMEOUT=60`，随后还暴露常驻服务占用
默认 NPU 端口 16666。最终使用合法 timeout、指定网卡与
`HCCL_NPU_SOCKET_PORT_RANGE=auto`、`HCCL_HOST_SOCKET_PORT_RANGE=auto` 后通过。
先初始化并 warm up HCCL，再创建 native context，与模型运行顺序一致。
早期失败日志保留，汇总见 `R/results/node02/validation-result.json`。

### 模型实验顺序、参数和当前结果

按用户要求，node02 采用先 URMA、后 HBM。减层模型在
`R/models/glm52-6layer-mtp`，由 GLM-5.2 十主层 checkpoint 按字节裁剪得到六主层，
保留原始 MTP，将源第 10 层映射到目标第 6 层。权重约 30.1794 GiB，未做 dtype
转换。配置、量化描述、shard payload 摘要及来源在 `derivation.json`。

公共参数为 TP8、PP1、DP1、4096 输入、128 输出、temperature=0、seed=1024、
ignore_eos、FP8 main/indexer KV、max_model_len=4352、max_num_batched_tokens=256、
max_num_seqs=1，关闭 prefix cache 和两种 KV 预取。node02 单卡实际空闲约 6.1 GiB，
测试使用 `gpu_memory_utilization=0.06`、显式 128 MiB KV cache、HCCL buffer 16 MiB。
URMA colocated 模式保留 device KV，使用独占 64 MiB exporter。

| 实验 | Graph 结果 | 请求结果及等待位置 | 证据 |
| --- | --- | --- | --- |
| node05 十主层 URMA、MTP3，逐层 Prefill 完成等待版本 | 捕获成功、API 就绪 | 首个请求停在 MTP Prefill，rank 7 栈含 `UrmaGatherPool.check` | `R/results/node05/urma/stack-rank7.txt` |
| node02 六主层 URMA、MTP3、shared-expert 多流开启 | 06:08:52 捕获完成，约 50 s、0.18 GiB，API 就绪 | 首个请求超时。rank 0 在 attention o_proj 的 TP all_reduce，rank 7 在 FX 算子调用 | `R/results/node02-six/urma-attempt-1/` |
| node02 六主层 URMA、MTP3、关闭 shared-expert 多流 | 06:37:06 捕获完成，约 1 s、0.18 GiB，API 就绪 | 首个请求仍超时 | `R/results/node02-six/urma/` |
| 随后的同配置六主层 HBM、MTP3、关闭 shared-expert 多流 | 捕获成功，实际进入 aclgraph replay | 生成部分 token 后停住，rank 0 在 `_get_draft_token_ids_cpu` 的 Event.synchronize | `R/results/node02-six/hbm/` |
| 六主层 URMA、关闭 MTP，capture size 1 | 07:09:07 捕获完成，约 51 s、0.07 GiB，API 就绪 | 首个请求仍超时，栈在 FX eager 算子调用 | `R/results/node02-six-nomtp/urma/` |
| 随后的六主层 HBM、关闭 MTP | 捕获成功，实际进入 aclgraph replay | 两轮 4096 输入、128 输出均完成，token ID 一致 | `R/results/node02-six-nomtp/hbm/` |

日志中 `Capturing CUDA graphs 0%` 的中间状态一度被误读为捕获失败。
完整日志确认上述 URMA 模型均完成 Graph 捕获并通过健康检查。停顿发生在
请求执行阶段，首个 Prefill 经 `AclGraph.fx_run_eagerly`，栈局部变量显示
`is_capturing=False`。目前没有足够证据把根因确定为 URMA READ、Graph replay、
MTP 或 shared-expert 多流中的任一项。关闭多流和关闭 MTP 均尚未使 URMA 请求完成，
HBM/MTP3 控制也出现等待。随后无 MTP 的 HBM 控制通过，两轮客户端总耗时约
0.7563 s、0.6544 s，结果见 `R/results/node02-six-nomtp/hbm/result.json`。
这些是完整请求总耗时，尚未采集可比较的 URMA TPOT。该控制说明六层权重和当前
HBM/Decode Graph 路径能够完成请求，而 URMA 关闭 MTP 后仍存在执行等待。
因此，MTP 并非 URMA 停顿的充分解释，URMA 与 HBM 的 token parity 和性能收益
仍待验收。

node05 的本轮容器曾被外部任务 stop，后又被 pause，Docker 记录
`OOMKilled=false`。按用户选择保留暂停，后续实验转到 node02。清理仅针对本轮
独立源码目录的测试进程，未停止常驻模型服务。中断时无法确认 DMA 退役的
exporter 保留隔离，endpoint 内容不入 Git。

### 检查和复现入口

代码内入口为 `benchmarks/ubc_fuse/validate.py`、`validate_model.py`，共享测试目录
的 `tools/launch-six-node02.sh`、`six-client.py`、`launch-six-nomtp-node02.sh`、
`nomtp-client.py` 保存实际模型参数及先 URMA 后 HBM 的客户端流程。后者会在两组
响应均存在时比较完整 token ID 序列。原始模型、二进制、endpoint 和日志均保存在 Git 外。

变更 Python 的 Ruff check/format、语法检查及 `git diff --check` 通过。
完整 `format.sh ci` 曾因当前编辑环境缺少 pre-commit 中止，尚未完成全仓 hook 门禁。

## 2026-11-18：node04/node05 六层 URMA Graph 卡顿修复

本节更新上节“URMA 首请求超时”的结论：六主层、无 MTP、TP8、
FULL_DECODE_ONLY Graph 在 node04 和 node05 均已完成两轮 4096 输入、128 输出，
重复请求 token ID 一致，且两台 URMA 均与 node05 本轮 HBM 基线逐 token 一致。

### 定位与修复

- node05 原代码、`TASK_QUEUE_ENABLE=1` 可复现：首个分块 Prefill 完成，
  下一分块第 0 层之后卡住。Graph 已捕获、API 已就绪；不能归因于捕获失败。
- `py-spy --native` 显示 TP0 主线程在 `libtorch_npu` 的
  `pthread_mutex_lock`，证据位于 `results/node05-six-fast/urma/native-tp0.txt`。
- 仅关闭主机任务队列，两台旧二进制均完成两轮请求。node05 随后的同参数
  HBM 基线也完成两轮，输出与 URMA 一致。
- 三处 URMA `OpCommand` 回调原来捕获 `regions/workspace/tensors`。
  回调释放临时 Tensor 的最后引用可能在任务线程获取缓存分配器锁，
  与等待任务队列的调用线程形成锁冲突。修复移除这些 Tensor 容器捕获，
  只捕获持久 `ctx`、流和数值参数；注册缓冲区仍由 `ctx` 持有。
  两台使用修复后二进制恢复 `TASK_QUEUE_ENABLE=1` 均通过，支持上述生命周期定位；
  尚未用完整原生线程栈逐锁还原锁环。
- 未增加环境变量，未禁用 Graph，也未把关闭任务队列作为最终修复。
- `validate.py` 增加临时 Gather 输入与连续设备分配交错的 64 次回归，
  验证异步输入释放和分配器交互，使用开启的主机任务队列运行。

### 本轮验证与复现

共享根目录仍为 `/mnt/sfs_turbo/kvio/experiments/ubc-fuse-integrated-20261118`。

| 节点、版本 | 结果 | 日志目录（相对共享根） |
| --- | --- | --- |
| node05 原版，任务队列开 | Prefill 卡住，已保留 Python/原生采样 | `results/node05-six-fast/urma/` |
| node05 原版，任务队列关 | 两轮 128 token 一致，实际 Graph replay | `results/node05-six-fast/urma-tq0/`，响应保存在同级 `urma/` |
| node04 原版，任务队列关 | 两轮 128 token 一致，与 node05 HBM 一致 | `results/node04-six-fast/urma/`、`comparison.json` |
| node05 HBM，任务队列关 | 两轮 128 token 一致，与同节点 URMA 一致 | `results/node05-six-fast/hbm/` |
| node05 修复版，任务队列开 | 两轮 128 token 一致，与本轮 HBM 一致 | `results/node05-six-hostqueue-fix/urma/` |
| node04 修复版，任务队列开 | 两轮 128 token 一致，与 node05 本轮 HBM 一致 | `results/node04-six-hostqueue-fix/urma/` |

各模型目录保留 `launch.sh`、`model-config.json`、`request.json`、
`client.py`、`bootstrap/sitecustomize.py`，响应与 `result.json` 在 `urma/` 或 `hbm/`。
node04 修复版的 `hbm/response-1.json` 是 node05 基线副本，未宣称 node04 单独重跑 HBM。
两节点配置均为六主层、TP8、PP1、DP1、FP8 主 KV/indexer、
max_model_len=4352、分块 Prefill=256、并发=1、KV=128 MiB、
关闭 shared-expert 多流和 KV 预取、保留设备 KV 供 Prefill，64 MiB 独立远端池。

node05 复用已启动的 `kvio-test`。node04 同名容器已不存在，其现有镜像
Torch 2.13 与已编译 Torch 2.10 扩展 ABI 不兼容；同步 node05 的 `kvio:1115`
镜像后重建 `kvio-test`。仅停止本轮模型进程，容器保持运行，未停止其他服务。
共享主扩展通过临时文件原子替换，运行中的旧进程继续使用旧映射。

主扩展重新编译通过。新增 Python 用例的 Ruff 检查、格式检查及
`git diff --check` 通过。下方补充本轮硬件回归结果。

此次验收覆盖六层无 MTP TP8。MTP3、十层模型、TP16、PD 接入和预取重叠
仍需单独验证。本轮客户端耗时包含冷编译与排队，不能用作 TPOT；
未新增实际 WQE/CQ 等待时间性能数据，未据此宣称性能优化。

本轮硬件回归已完成：`TASK_QUEUE_ENABLE=1` 下 **84/84 PASS**，包括
30 个 Eager、36 个 Graph、6 个 40 次环回绕、6 个临时输入/分配器交错
（每组 64 次提交）及 6 个 sticky failure/no-DMA 场景。
证据为 `results/node05-six-hostqueue-fix/operator-result.json`、`operator.log`、
`operator.exit`（0）。两台模型测试进程均已退出，`kvio-test` 保持运行。

本轮再次执行 `bash format.sh ci`，仍因未安装 `pre-commit` 返回 1；
完整 hook gate 尚未通过，Ruff 与差异检查已单独通过。

## 2026-11-18：MTP3、TP16 图模式验收与 64K HBM/URMA 对照

运行时为 `42dfd6f74`，六主层模型另保留原 MTP 权重。node04、node05 的
`kvio-test` 使用共享测试树及同一扩展（SHA256
`6c2cb004cce4aada1457dc2e97fb54bc919b6b7947377980268ffb2569b5bab2`）。

- TP8、MTP3、4096→128：URMA（node05）与 HBM（node04）各两轮，
  Graph 捕获和实际 replay 成功，重复及跨后端 token ID 一致。
- TP16、无 MTP、4096→128：URMA 两轮通过 Graph replay；随后升级 64K 对照。
- TP16、无 MTP及 MTP3、65536→128：两个后端均两轮通过，
  两节点均有 Graph 捕获和实际 replay 证据，全部 token ID 一致。
- TP16 的 MTP3 与无 MTP 最终 token ID 也一致。
- GLM 当前代码强制 draft Eager（`llm_base_proposer.py`），本次是
  主模型 FULL_DECODE_ONLY Graph + 三步 MTP Eager，不代表 draft 图模式。

### 64K 性能结果

同一双节点 TP16、PP1/DP1、并发 1、temperature=0/seed=1024、
max_model_len=65792、分块 Prefill=256、固定 KV 预算 512 MiB、
num_gpu_blocks_override=516、FP8 主 KV/indexer、关闭前缀缓存、
异步调度、shared-expert 多流及两种 KV 预取。URMA 为 Prefill 保留设备 KV。
远端 exporter 为 512 MiB；注册审计确认 16 ranks 布局相同、仅全局 TP0
注册 Prefill source MR 并负责写入。64K 已实际跑通，非容量估算。

`measure_latency.py` 对已预热服务执行流式测量，额外 2 次预热后采样 5 次；
不启用 URMA 每层/每步日志及 counters.cpu() 诊断包装。两边均开启
TASK_QUEUE_ENABLE=1。下表均为中位数，冷编译请求不纳入：

| TP16 配置 | 后端 | TTFT 中位数 (s) | TPOT 中位数 (ms) | 端到端中位数 (s) | Decode token/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 无 MTP | HBM | 3.342 | 3.688 | 3.806 | 271.15 |
| 无 MTP | URMA | 4.140 | 5.631 | 4.863 | 177.59 |
| MTP3 | HBM | 7.294 | 19.318 | 9.744 | 51.77 |
| MTP3 | URMA | 7.817 | 26.410 | 11.184 | 37.86 |

URMA 相对 HBM：无 MTP 的 TTFT/TPOT/端到端增加 23.9%/52.7%/27.8%；
MTP3 增加 7.2%/36.7%/14.8%。TTFT 统计首个流式 token 到达；TPOT 为
首末 token 间隔除以输出 token 数减一，按 token 数处理 MTP 分组输出，
不按 chunk 数计算。Decode token/s 不包含 Prefill；端到端包含 Prefill。

每个后端、每种配置共完成 2 次正确性请求 + 2 次性能预热 + 5 次性能采样；
流式 token ID 全部与正确性结果及另一后端一致。
MTP3 两后端指标均为 1134 次 draft、3402 个 draft token、接受 9 个，
仅第 0 个位置接受（约 0.265%）；不能用这个减层模型推断完整模型的 MTP 收益，
也未覆盖一次接受第 1/2 位置的真实模型路径。

本轮是完整服务路径的延迟对比，尚未采集物理 WQE/CQ 等待时间分解，
不能将全部延迟差归因于 URMA 链路。机器同时保留既有驻留任务，
各测量目录保存 NPU 前后快照；5 次采样不代表生产负载结论。

### 证据与检查

共享根 `R=/mnt/sfs_turbo/kvio/experiments/ubc-fuse-integrated-20261118`：

- `results/tp8-six-mtp3-graph/`：TP8、4K MTP3 验证。
- `results/tp16-six-graph/urma/`：TP16、4K 无 MTP 初验。
- `results/tp16-six-64k/{urma,hbm}/`：TP16、64K 无 MTP。
- `results/tp16-six-mtp3-64k/{urma,hbm}/`：TP16、64K MTP3。
- 各模式保留 `server.log`、`server-node04.log`、`result.json`、
  `performance.json`（逐样本及 token 到达时间）、`performance.metrics.txt`、
  `npu-before-perf.txt`；MTP3 URMA 的 NPU after 快照未单独补采。
- `results/graph64k-comparison.{json,md}`：汇总及共享注册审计。
- 每组根目录保留 launch、请求、客户端、bootstrap 和 check-and-measure 脚本。
  `tp8-six-mtp3-64k/` 仅准备了脚本，未运行，不是通过的测试项。

新增流式测量脚本的 4 项单元测试通过，覆盖 MTP 多 token chunk、
文本流 usage 计数、截断响应及 token ID/usage 不一致。Ruff 检查和格式检查
通过，`git diff --check` 通过。完整 pre-commit gate 仍因工具缺失待执行。
本节不宣称十层/完整模型或 shared-expert 多流、跨层预取已经验证。

## 2026-11-18：MTP3 新增算子时间线与跨层预取对照

延续上一节六主层、TP16（node05 + node04）、65536→128、并发 1 配置，
主模型 FULL_DECODE_ONLY Graph、MTP3 Eager、aivs=2/window=16，
其余内存、量化、调度设置保持一致。HBM、URMA 关闭预取、URMA 开启预取
以及同版代码关闭预取复测均完成 2 次正确性请求、2 次预热及 5 次测量；
全部输出 token ID 一致。开启与关闭预取的性能样本均不运行 profiler。

### 算子采样方法

单独完成性能测量后，再对一个相同请求启动 torch_npu profiler。
配置 delay_iterations=260、max_iterations=16、ignore_frontend=true，
跳过 256 个分块 Prefill，采集 Decode。16 ranks 均保留原始数据及离线解析结果。
vLLM worker 是 daemon，不能在线解析，因此另用非 daemon Python 调用
`torch_npu.profiler.profiler.analyse()` 解析。

采样启动时各 rank 的 profiler 初始化存在偏斜，首个共同 all-reduce
出现约 5.4 秒的等待；这不是正常算子性能。分析窗口取 16 次主模型
Graph replay 中第二次启动至最后一次启动之间，丢弃首尾步，仅归一化
中间 14 个完整 Decode step。HBM 和 URMA 使用相同窗口规则。
新增算子下表是单个 rank 的 kernel 累计设备时长，既不跨 rank 求和，
也不能直接将并行 kernel 累计值当作关键路径延迟。

| 配置 | TTFT 中位数(s) | TPOT 中位数(ms) | TPOT 均值(ms) | TPOT 范围(ms) | 端到端中位数(s) |
| --- | ---: | ---: | ---: | --- | ---: |
| HBM | 7.190 | 19.166 | 19.166 | 18.885–19.497 | 9.589 |
| URMA 关闭预取（初测） | 7.508 | 25.685 | 25.566 | 24.604–26.029 | 10.769 |
| URMA 开启预取 | 7.587 | 25.131 | 25.319 | 24.743–26.195 | 10.759 |
| URMA 关闭预取（同版复测） | 7.707 | 25.660 | 25.567 | 24.678–26.136 | 10.966 |

关闭预取的 URMA 新增设备算子累计时长（每 rank、每 Decode step；并行时长不可直接相加）：

| 类别 | rank 0 (ms/step) | rank 8 (ms/step) |
| --- | ---: | ---: |
| 远端 Gather + finish | 4.898 | 5.252 |
| Lookup / Maintain | 1.942 | 1.937 |
| Tail 规划 + native GET/PUT 队列 | 0.074 | 0.074 |
| resident 路由 / guard / writeback 规划、验证、提交 | 0.075 | 0.074 |

### 新增开销的归属

- 远端 Gather 包括 `dsa_kv_gather_urma_v1` 与 finish；关闭预取时，
  rank0 每步 9 次 Gather。主模型图中的 6 次共约 0.743 ms，
  MTP Eager 流中的 3 次共约 4.141 ms，占 Gather 主内核时间约 84.8%。
  因此主要读取开销在 MTP 路径，并非主模型图中三个跟随层的读取。
- 元数据为 `DsaLookup`、`DsaMaintain` 和 `aclnnDsaMaintain`，
  HBM 路径没有这些热池 Lookup/Maintain 操作。
- Tail/队列为 `_prepare_tail_pages`、`kvio_urma_transfer_v4` 与 finish。
  rank0 每步 10 次 native transfer、其他 rank 9 次，是 kernel 调用次数，
  不是 WQE 数；写入所有者多一次 writeback 提交，可能是空计划。
- 路由/提交包含 `_resident_plan_inputs`、`_guard_attention_output`、
  `_plan_writeback`、`_validate_completion`、`_commit_writeback`。
- Host API 计数另显示，每步 AllReduce 从 HBM 的 9 次增加到 URMA 的
  11 次（两次错误共识），`aclrtSynchronizeEvent` 从 1 次增加到 2 次
  （额外 pool completion boundary）。这些 CPU 等待会覆盖已统计的
  设备执行，不能再次加到 kernel 累计时长上。
- 尚未独立记录物理 WQE 计数及纯 CQ 等待。Gather 内核包含规划、READ、
  SQ/CQ 处理；profiler 的 `Wait Time(us)` 是任务等待字段，不是 CQ 等待，
  本文未将它误当作 CQ 时间。

### 跨层预取接入与真实重叠

测试开关为 `prefetch_indexshare_kv=true`，仅开启 IndexShare 同组跟随层
精确预取；`enable_prefetch_with_hidden_states` 仍关闭。后者当前只提供
GLM W4A8/W8A8 的预测系数，不能直接用于本轮 W4A4 模型。

原运行时的单个 pool 限制一个图内提交流，不能同时承载主流和预取副流。
本次在现有文件内接通：

- `urma_model.py` 为绑定的预取流创建第二个持久 pool，仅注册已有热池，
  不注册 Prefill source MR；远端 arena、payload 和热池本体均复用，
  新增的是独立队列/工作区。aivs=2 时每 rank 新增 6 MiB 队列和少量元数据。
- `dsa_prefetch.py` 在初始化时绑定副流，消费 ready event 后将预取的
  sticky error 合入主 latch；writeback 共识也包含该 latch。
- `acl_graph.py` 的 capture/replay scope 管理两个持久 owner。捕获的
  finalizer 将预取读者并回主流，回放完成事件覆盖两组队列的生命周期。

开启后 rank0 时间线中，三个跟随层 Gather 确实出现在独立流：
主模型主流 3 次约 0.401 ms，预取流 3 次约 0.347 ms，
MTP Eager 流 3 次仍约 4.151 ms。预取流 Gather 与 MatMul/RMSNorm/
SparseFlashAttention/Swiglu 类计算核直接重叠约 0.140 ms/step；
rank8 对应约 0.162 ms/step。该重叠口径不包含与通信、其它操作的重叠，
也不等于最终端到端节省的时间。

同版关闭预取复测的 TPOT 25.660 ms 与初测 25.685 ms 接近，
开启后的 25.131 ms 中位数改善约 2.06%，均值改善约 0.97%。
采样范围明显重叠，仅凭各 5 个样本不能证明稳健的生产收益；
当前仍保持默认关闭。预取只覆盖主模型跟随层的小部分读取，
不减少 MTP 三个串行 draft 的 Gather/维护开销，所以不能期待消除
URMA 对 HBM 的完整延迟差。六层、低接受率结果不外推至完整模型。

### 验证与复现资料

- 相关 101 项 CPU 单测通过，包括新加的热池独立注册、MR 索引路由、
  不变的预取流绑定、错误合并以及双 owner 图作用域测试。
- 新 runtime 在 TP16 MTP3 64K 图回放中，预取开启和关闭均完成多轮
  token 一致性验证及性能采样；新功能不要求重新编译原生扩展。
- Ruff 检查及格式检查、差异检查通过；完整 pre-commit gate 仍因工具缺失待执行。

共享根 R 下的路径：

- `results/tp16-mtp3-profile-off/{urma,hbm}/`：初测、性能及算子分析 JSON。
- `results/tp16-mtp3-profile-off/profiles/{urma,hbm}/*/ASCEND_PROFILER_OUTPUT/`：
  `kernel_details.csv`、`api_statistic.csv`、`trace_view.json` 等原始解析数据。
- `results/tp16-mtp3-prefetch-on/`：开启预取的正确性、性能、profile、
  每 rank 的 `prefetch_registered` 审计（7 个热池视图，不含 source）。
- `results/tp16-mtp3-prefetch-off-repeat/`：同版代码关闭预取复测。
- `results/mtp3-prefetch-analysis.{json,md}`：全部样本与算子归一化结果汇总。
- `tools/profile-client.py`、`tools/analyze-operators.py`：采样和窗口分析脚本。

本轮模型进程均已退出，两台 kvio-test 容器保持运行，未停止其它驻留服务。

## 2026-11-18：MTP3 Gather 的延迟归因

仍使用六主层、TP16、64K→128、主模型 Decode Graph 和 MTP draft Eager。
原始 14 步设备时间线在 rank0 测得三次 draft Gather 主内核平均
2.554、0.821、0.767 ms，合计 4.141 ms。第一轮贡献约 62%。
随后使用隔离的计数版原生库，在同配置模型上读取 WQE 与设备计时器。
排除前 4 个 Decode step 后，rank0 和 rank8 各取 16 步，WQE 计数
逐次与通过有效性检查的 miss 数吻合，诊断请求的 128 token 与 HBM 一致。

| 调用 | Query 行数 | 每次平均实际 READ WQE | Miss 率 | CQ 循环占设备计时比例（rank0 / rank8） |
| --- | ---: | ---: | ---: | ---: |
| 主模型最后一层 | 4 | 76.6 | 0.94% | 58.4% / 62.8% |
| MTP 第 1 次 | 4 | 4213.2 | 51.43% | 66.8% / 68.8% |
| MTP 第 2 次 | 1 | 1392.8 | 68.01% | 66.6% / 68.6% |
| MTP 第 3 次 | 1 | 1295.5 | 63.26% | 66.6% / 68.6% |

每行 packed KV 为 656 B，一个有效 miss 对应一条 READ WQE。
三次 draft 每 rank、每 step 平均约 6902 条 WQE，共 4.32 MiB。
每次 miss 经过地址计算、SQE 构造、提交和 CQ 消费。首轮处理 4 行，
将 target 验证后的输入带入 draft，后两轮按自回归依赖各处理 1 行。

首轮捕获快照中，MTP 的 8189 个有效 TopK 项覆盖 7525 个不同位置，
前两行只重叠 56 个位置。主模型最后一层的 8182 项覆盖 3017 个位置，
前两行重叠 1634 个位置。这一组 draft 三轮合计访问 9805 个不同位置，
超过每层 8192 个长期驻留槽位。MTP 使用独立的 Lookup 状态和 KV 热池，
并在各轮重新计算 TopK。快照支持访问局部性差、缓存容量承压的解释，
尚未逐项拆分容量淘汰与跨步访问变化的贡献。首轮 5051 条 WQE 中有
4759 个不同源位置，单靠合并重复源读最多消除该快照约 5.8% 的 READ，
还需处理不同目标槽的本地复制。

原融合 Gather 使用 2 个 AIV，单队列窗口 16。每批提交后等待整批完成，
每次轮询搬一个 CQE 并执行流水线屏障。MTP 三轮的 CQ 循环约占
67%–69%，包含搬运、屏障、解析和空轮询。这是各核最大 CQ 计时与
最大整核计时的比值，两个最大值可能来自不同核，无法直接换算为纯链路等待。

对同一组捕获输入在单卡回放，每配置测量 3 组、每组 10 次，
下表为三个调用各自中位数之和。校验热池 CRC 和路由一致，批量 CQ
实验版本另通过 84 项硬件用例。

| CQ 消费 | AIV | 窗口 | 模式 | 三次累计（ms） |
| --- | ---: | ---: | --- | ---: |
| 逐条 | 2 | 16 | Eager | 4.128 |
| 逐条 | 2 | 16 | Graph | 4.118 |
| 批量 | 2 | 16 | Eager | 2.998 |
| 逐条 | 8 | 16 | Eager | 1.096 |
| 批量 | 8 | 16 | Eager | 0.804 |
| 逐条 | 2 | 4 | Eager | 7.848 |

同输入切换 Eager/Graph 的差值约 0.01 ms。批量 CQ 在 2 AIV 下减少
约 27% 的累计耗时，增至 8 AIV 的改善更大。TP16 上提高队列并发后的
共享 exporter、链路及 AIV 资源竞争仍需实测。三个自回归 draft 之间
有 token 依赖，主模型 IndexShare 预取覆盖的跟随层无法消除这些读取。

原始证据位于共享根下的 `diagnostics/mtp-gather/`，包括
`model/rank{0,8}/calls.jsonl`、`microbenchmark.json`、
`bulk-validation.json` 和 `analysis.json`。诊断与批量 CQ 版本均为实验构建。

## 2026-11-18：融合 Gather 批量 CQ 优化与 TP16 对照

融合 Gather 按 CQ ring 边界批量读取候选完成项，顺序消费已完成前缀。
无进展时只轮询队首。原 SQ 提交窗口、完成代际判断、超时与错误回传保持一致。
独立原生构建通过 84 项硬件用例，包括 ring wrap、失败状态及 Graph replay。

node04/node05 上以六层、TP16、64K→128、主模型 Decode Graph＋MTP3 Eager、
预取关闭，复用同一 HBM token 基线。每组 2 次预热、5 次测量，采样与端到端测量分开。

| CQ / AIV | 第 1 轮 TPOT 中位数（ms） | 第 2 轮 TPOT 中位数（ms） | 第 1 轮最慢 rank MTP Gather（ms/step） |
| --- | ---: | ---: | ---: |
| 逐条 / 2 | 25.914 | — | 4.422 |
| 批量 / 2 | 26.316 | — | 3.152 |
| 逐条 / 8 | 26.199 | 24.796 | 1.206 |
| 批量 / 8 | 25.074 | 24.937 | 0.907 |

六个已完成的 case 均通过 token 一致性检查及双节点 Graph replay 检查。
批量 / 8 将最慢 rank 的 Gather 从 4.422 ms 降到 0.907 ms，
TPOT 改善远小于局部内核收益，且两个 8 AIV 方案的相对排名随轮次变化。
第 2 轮的两个 2 AIV case 受 node05 容器 Docker stop 中断。
当前结果未支持在所有部署中统一上调 AIV；无进展轮询计数构建已准备好，
尚未完成 TP16 诊断复测和优化后的预取对照。

共享实验记录在 `results/tp16-mtp3-cq-matrix/`，包括各轮原始性能、
Graph 采样与 `comparison.json`。批量 CQ 构建位于
`diagnostics/mtp-cq-opt/native/`，硬件校验位于同目录的上一级。

## node03 全模型批量 CQ 验证

使用现有 `kvio-test` 容器，加载共享完整权重
`GLM-5.3-w4a4c4-mxfp4-0902`（78 个主层、1 个 MTP 层）。
单节点 TP8、MTP3 Eager、主模型 FULL_DECODE_ONLY Graph，
URMA 批量 CQ、8 AIV、窗口 16、跨层预取关闭、并发 1。
使用 8 GiB 独立 exporter 和显式 8 GiB KV 预算。
引擎实际分配 66,048 token，覆盖 65,536 输入和 128 输出。

首轮在权重加载 87/102 个分片时有 worker 退出，未取得该 worker 的具体异常。
开启崩溃诊断并重试后，全部权重加载完成。Decode 图捕获耗时 318 秒，
实际回放有日志证据。两次请求分别用时 358.683 秒和 48.662 秒，
均生成 128 token，输出逐 token 一致。首条耗时含 Prefill 计划冷编译，
不纳入热态性能统计。本轮未运行全模型 HBM 对照。

活跃服务地址为 node03 容器内 `127.0.0.1:29734`。共享根下的
`results/node03-glm53-full-cq-bulk8-retry/` 保留启动脚本和测试记录。

预热 2 次后完成 5 次正式流式测量。中位数 TTFT 46.526 秒，
TPOT 14.077 ms，端到端 48.316 秒，Decode 71.04 token/s，
计入 Prefill 的输出吞吐为 2.65 token/s。
所有流式样本的 128 个 token 均与两次正确性请求逐个一致。
本轮重复输入的 864 个 draft token 全部被接受，TPOT 只代表这一输入与接受率。
`urma/performance.json` 保存逐次结果，`urma/performance.metrics.txt`
保存 MTP 计数。测量完成后服务保持运行，健康检查通过。

## 远端 d86975c2a 快速回归

快进到远端 `d86975c2a`，在 node05 的 `kvio-test` 内使用独立源码和构建目录，
配套重编主扩展、ABI5 原生库和设备内核。原生 CPU 契约及异步队列测试通过，
相关 Python 单测 116 项通过。

- ABI5：窗口 64、完成间隔 64、在途上限 2048，含 4100 次 Graph replay，108 项通过。
- ABI5：窗口 64、完成间隔 16、在途上限 2048，含 40 次 Graph replay，108 项通过。
- 新主扩展配对旧 ABI4 库和内核，窗口 16，108 项通过。

三组均使用独立 exporter，覆盖随机源索引、动态 payload、普通 GET 互操作、
即刻同流消费者及 sticky error。证据保存在
`/home/bob/kvio-fleet-test-20261118/d86975c2a/`。
node03 现有全模型服务的健康检查仍为 200。本轮范围是算子及 ABI 回归，
全模型服务仍使用上轮批量 CQ 构建。

## NarrativeQA 全模型 EP8／DP8／TP1、每卡 BS16

node03 运行 MemFabric，node08 运行 kvio-ubc。两边使用 GLM-5.3 W4A4C4
全模型、MTP3（主模型 Decode 图，draft eager）、相同的 ABI5 构建。
请求取自 `/mnt/sfs_turbo/kvio/longbench_narrativeqa_64k.jsonl` 的 19 条样本。
压测输入按 GLM tokenizer 保留正文头尾和完整问题，关闭前缀缓存。
每轮固定路由 128 条请求，每个 DP rank 16 条，另用引擎运行指标核对全批 Decode。
单卡采样限定 DP rank 0，TPOT 从单独的无 profiler 请求轮统计。

当前 UBC 同机 Prefill 依赖 `keep_device_kv_cache=true`，仅 64K × 16 的
主 KV 就约需 50.6 GiB／卡，加上 73.35 GiB 全模型权重即超过单卡 91.75 GiB。
16K 首次预热时，HCCL 的实际 256 MiB 缓冲小于 413 MiB 的 EP 算子需求。
增大缓冲后，node03 在初始化 KV 时申请 168 MiB TopK 缓冲失败，node08
在引擎预热时 HCCL AllGather 超时。输入缩短至 8K 后，两边均成功完成
模型预热，均在初始化同一 TopK 缓冲时显存不足。8K 失败时活跃分配约
82.81 GiB、allocator 已预留约 89.06 GiB。79 层 MTP3 TopK 预留约 13.1 GiB。

共享证据目录位于 `/mnt/sfs_turbo/kvio/experiments/ubc-fuse-integrated-20261118/results/`，
16K 和 8K 目录分别为 `glm53-full-dp8-bs16-split` 与
`glm53-full-dp8-bs16-split-8k`，各自保存输入清单、启动脚本及两组日志。

4K 补充尝试启用了 expandable segments，HCCL buffer 配置为 256 MiB，
只捕获 64-token Decode 图。两边仍在初始化每层 168 MiB 的 TopK 缓冲时失败，
活跃显存约为 89.04 GiB（node03）和 89.21 GiB（node08）。本轮没有生成 TPOT
或单卡 profiling。失败服务进程组已退出。4K 证据在 `glm53-full-dp8-bs16-split-4k`。

### 64K BS16 复现方案

以 `8b81189cd557158ac0e867651fd0ac3d0894b827` 的 `RESULTS.md` 和
`reproduction.md` 为流程参考。历史 BS16 用 TP8 生成真实 KV，再在 D 端
按调度器分配的块恢复快照，D 端关闭 `keep_device_kv_cache`。15.257 ms 是
GLM-5.2、TP1／DP16／EP16、同一长前缀共享的结果。独立 KV 的 BS16 历史中位数
为 15.604 ms。在线 Layerwise Prefill 则由 AscendStore 复用少量设备层缓冲，
通过 P/D connector 逐层传输。当前 fuse 同机 Prefill 的逐层 PUT 读取的仍是
每层独立的设备 full KV。

先用同一 GLM-5.3 checkpoint、TP8／DP1 捕获 NarrativeQA 真实 KV。由当前
tokenizer 保留问题并控制为 65,536 token，保存模型、token IDs、组件布局和哈希。
一次请求生成一份快照，复核各 TP rank 的组件摘要后再决定是否只保存 rank0。
两端用同一批输入和快照，关闭跨请求前缀共享。node03 沿用 MemFabric staged restore；
node08 给 fuse 增加窄的 snapshot ingress，在 D 端根据 main block ids 写入
`UrmaModelStorage` 的 DP arena，根据 indexer block ids 恢复 indexer 及 scale。
复用现有 Gather 和持久队列。保留 P/D scheduler 的完成边界，待所有组件写入、
传输完成和错误检查后发布 ready。沿用 TP16 的 owner、代次和范围校验，
每个 TP 组共用一份 main arena，独立 DP rank 各有各的 arena 和块所有权。

按 65,536 输入、2,048 输出估算，完整主 KV 约为 52.19 GiB／DP、
417.53 GiB／8 DP，另计块保护及对齐。可先按每 DP 56–64 GiB 规划，
当前 112 GiB exporter 只适用于较短的输入。若模型实际有 22 层 indexer，
indexer 和 scale 约为 2.92 GiB／卡。D 端仍须先检查 TopK 与 indexer
同时常驻后是否有空间捕获 64-token 图。性能验收使用 DP8 全部 128 请求
共同稳定 Decode 窗口、完整 token 对照及 MTP 接受率。单卡 profile 独立采集，
核对主模型 Graph 回放和三次 draft 后再做算子分解。

### 双机 DP16／EP16／TP1 快照接入

在以 fuse `67953f9a0` 为基线的 `experiment/ubc-dp16-snapshot` 工作树，
接入 `SfaRemoteD2HConnector` 的 TP1 离线快照模式。调度器传递 prompt 摘要
和目标块 ID，worker 校验模型、层布局、块范围及 payload SHA。主 KV
恢复至 MemFabric 本地映射或 UBC 远端 arena，indexer 和 scale 留在 NPU。
UBC 使用固定大小的注册暂存区，沿用现有队列完成检查，再通知调度器放行。
原 P/D connector 路径与同机 Prefill 路径保留。

两组相关 CPU 单测共 100 项通过。node08 对 node05 的 896 GiB arena
完成了近池尾的三个非连续 83,968-byte 块 PUT/GET 和相邻块校验。
node03 用全量 GLM-5.3 TP8 捕获了 9 条 65,536-token NarrativeQA 快照，
每条 79 层在八个 TP rank 的组件摘要相同。容器被终止两次，后续双机对比
固定使用这 9 条快照，按请求循环取样，关闭共享前缀。

node08 和 node03 的 NPU 之后分别被外部 TP8 服务占用。双机计算改用
node05 与 node02，UBC exporter 改到独立的 node03 Host DRAM。
共享证据目录为 `results/glm53-dp16-snapshot/`。

双机 MemFabric 对照使用两台计算机各自的本机 Host DRAM，不连接 exporter。
node05 完成 KV 注册，node02 在 `HalMemSetAccess` 返回 17，驱动记录
`Alloc uba failed (ret=-19)`。独立单卡探针用 64 MiB 请求（SDK 映射粒度
1 GiB）和 56,908,316,672 bytes 请求均重现该错误。未取得 MemFabric TPOT。

node03 成功注册 896 GiB UBC exporter。node05 和 node02 分别向池尾附近的
三个非连续块执行 PUT/GET，逐字节校验通过，邻接未写块保持初始内容。
UBC 关闭 `expandable_segments` 解决了直接 MR 注册跨分配段的问题。
权重在 EP16 拓扑每卡为约 46.54 GiB。目标 64-token Decode 图已捕获；
后续仅启动该图，独立执行 smoke、全批预热、正式计时和 rank0 profiling。

首轮真实请求暴露了两个问题。Tail GET 原来对每个 MR 和每层远端偏移
编译一个 kernel，已将两个值改为运行时参数。NPU 描述符验证覆盖偏移 0、
512 GiB 和 1 TiB。随后诊断出写回按 Graph 补齐的 16 行访问了只有
1 行的采样输出。两个后端均按实际采样行数截断 Decode 写回，保留校验。
加入回归用例后，相关测试共 101 项通过。诊断日志保存于 UBC 的
`*-padded-writeback-diag.log`。

最终 UBC 单请求验证 16/16 完成，每条生成 16 token。同一输入的跨 rank
输出一致。前 8 个 token 有 12/16 与 TP8 捕获参考一致，其余 4 条
存在差异，尚未通过同拓扑参考定位。

UBC 双机每卡 BS16 的预热轮 256/256 完成，每条 65,536 输入 / 512 输出。
无 profiler 的共同满批窗口 34.14 秒，含 105 个全 rank BS16 样本。
窗口内平均 TPOT 124.05 ms/token，中位数 126.15 ms/token，
全局输出吞吐 2,074.44 token/s。整轮 MTP 接受率为 86,551 / 133,914
（64.63%）。证据为 `ubc/warmup/summary.json` 和轮前后 metrics。

正式 2,048 输出轮只有 14/256 完成。node05 的 DP0 首先在
`sample_tokens -> writeback_completed_blocks -> pool.check` 返回
URMA -53，其他 rank 随后报告 Gloo peer closed。客户端 rank0 首条请求
收到 1,795 tokens 后中断。正式轮无有效 TPOT，rank0 profiling 未启动。
当前改动仍在本地工作树，实验基线为 `67953f9a0`，未包含远端
`55810423a` 的后续 Gather 优化。node03 的 896 GiB exporter 在该轮结束后已释放。

### node05 两卡并行验证

计算固定在 node05 的 `kvio-test` 容器，node02 仅提供 12 GiB UBC
远端 Host DRAM。保留 node05 上原有进程使用的物理卡 1 和 5。
UBC 用物理卡 0、2，MemFabric 本地映射用 3、4。离线写回算子验证
和 NarrativeQA 快照捕获顺序使用 6、7。Decode 采用减层 GLM-5.3
（6 层主模型加 1 层 MTP）、DP2／EP2／TP1、MTP3 draft eager，
主模型捕获 64-token Decode 图，每个 rank 最多 16 条请求。

合成 64K 的首轮 UBC 验证 32/32，每个 rank 8 条生成 384 token、8 条生成
2,048 token。MTP 接受率为 0，日志未出现 `-53`。16 行和重排后 15 行的
独立 NPU 算子测试使用 1–4 个有效采样 token，对照 CPU 验证了 158 个
KV plane/layer 的直连描述符和 14 个 plane/layer 的哈希描述符。
引入非法 padding 和过期代次均按预期返回 `-53`，过期代次未清除 dirty 位。

MemFabric 开始时加载了与当前 Torch adapter 不匹配的 OPP，Graph warmup
因 `mrIds != nullptr` 失败。将 adapter 配对到 6 个张量入参的
`DsaKvGather` OPP 后，两 rank 完成 Graph 捕获、回放和 64 token smoke。
两张卡都通过本地 SDK 映射 Host DRAM。

另外用 TP2 的同一减层模型回放 `longbench_narrativeqa_64k.jsonl` 三条
65,536-token 输入，实际 Prefill 捕获七层主 KV 和 indexer 组件，
复核两 TP rank 的组件摘要和所有文件哈希。HBM 捕获每个输入生成
8 个 token，累计接受 2／57 个 draft token。

UBC 合成输入复现轮和两套后端的 NarrativeQA 基线均完成 32/32 条。
每卡先从 16 条降到 15 条，提前结束请求分别为 1,700 和 1,795 token，
其余 30 条均生成 2,048 token。两套后端的 NarrativeQA 基线逐请求比较，
32/32 条完整输出 token ID 一致。UBC 和 MemFabric 的 draft 接受分别是
20／194,341 和 20／194,388，约 0.01%。历史全模型异常轮的负载具有更高接受率，
这两轮未复现 `-53`。

NarrativeQA 客户端平均 TPOT 为 UBC 39.76 ms、MemFabric 45.33 ms。
两套服务在同机交错运行，UBC 保留了故障诊断同步，且 TPOT 包含形状首次编译。
这组数字用于观察运行过程。合成 UBC 首次出现 15／16 个活动请求时，两卡计数
至少 24 秒未增长，同期产生位置准备、尾页准备、输出保护和写回计划的新内核。

两处改动已合入本地实验工作树。Sparse MTP 的后续单 token draft 按实际 KV 写入
位置计算设备端序列长度，移除尾页准备和写入位置在拒绝 token 后的偏差。
设备测试里两次后续 draft 分别由 2/5、1/5 行对齐改为 5/5、5/5，
proposer 单测 53 项通过。UBC 写回计划将实际行数作为运行时参数，16 和 15 行
共享同一个 Triton 内核。158 个 plane/layer 的直连描述符、负例和 14 个
plane/layer 的哈希描述符均通过设备验证。相同 16 行压力输入下，单次计划约
2.95 ms（旧版约 2.96 ms），本改动主要减少首次编译。

两项改动叠加后，UBC 使用相同的 0、2 卡和 node02 远端池完成同一组
NarrativeQA 32/32 条，未出现 `-53`。32 条完整输出 token ID 与改动前 UBC
逐条一致。平均 TPOT 为 32.84 ms，这轮复用编译缓存，且 MemFabric 长轮已经退出，
TPOT 差值仅作诊断记录。MTP 接受 20／194,353，较高接受率下的
历史故障仍待定位。三组相关单测合计 154 项通过。

共享证据目录为 `results/next-writeback-20261119/`，写回算子日志在
node05 的 `/home/bob/kvio-writeback-parallel-20261119/`。逐请求对照结果
在 `narrative-capture/summary.json`，两项改动在 `ubc-mtp-tail-fix/changes.patch`。

### fuse 分支同步与全模型复测

`6341a4689` 已推送至 `dsa-offload-develop-kvio-ubc-fuse`，包括快照接入、
MTP 尾页对齐及写回计划复用。node02 使用该提交的 Python 树，
node04 单独提供 8 GiB 远端池，计算与 node05 的调试隔离。
首轮 TP4 在分配 MoE 权重时到达每卡约 90.8 GiB，未启动引擎，随后用 TP8 重试。

TP8 首轮用统一 UDMA 名称启动，主模型开始 Graph 回放后卡 4–7 的原生 CQ
返回 `-66050`，卡 0–3 在组内传播后看到 `-53`。HCCP 枚举和历史 DP16
配置都指向卡 4–7 使用 `udmac0d0e2`。独立探针在卡 4 用此名称通过
Gather 读回，对跨行信号数的断言暴露了初轮原生文件仍基于 `67953f9a0`。
重试使用从 `6341a4689` 重新构建的原生库及设备内核，并用同提交的探针校验。

node05 继续验证批形状变化的编译开销。对 16、15、13 请求，位置准备
在常规 Decode 和 MTP draft 各生成一个版本，共两份（原六份）。
输出保护和原生 Tail GET 计划各由三份减为一份。设备测试覆盖 Graph 的 padding
槽、实际 draft 写入位置、NaN/Inf 错误输出保护和 Tail GET 描述符。
完整 UBC 预热还为 79 层各编译了一个 Prefill PUT 计划。动态 MR/远端偏移版本
在直连和哈希路径验证了 0、64 KiB、512 GiB 和 1 TiB 的地址，
共 8 个编译产物减至 4 个。写回计划先检查页是否完成，再读取逐 token
有效位。在 158 个 plane/layer 的设备测试中，单请求完成一页的 16 行用例从
1.91 ms 降至 1.07 ms，约 1,700 个描述符的压力用例从 2.95 ms 降至 2.46 ms。
新优化保存在本地工作树及 `runtime-shapes/runtime-shapes.patch`。

同一 node02 TP8／DP1、每卡同一请求、MTP3 主模型 Decode 图，
用三条 NarrativeQA 65,536 输入／256 输出测试。HBM 完成 3/3，
平均 TPOT 16.05 ms、平均 TTFT 38.84 s，合计接受 469／894（52.46%）。
修正绑卡并重编后，卡 4 的探针 110 项通过。UBC 完成 3/3，
平均 TPOT 23.16 ms、平均 TTFT 48.86 s，合计接受 466／903（51.61%）。
三条的完整输出与 HBM 逐 token 一致。UBC 平均 TPOT 增加 7.11 ms
（44.34%），TTFT 增加 10.02 s。

HBM 和 UBC 分别执行 298 和 301 轮 draft。按正式请求首尾 token 的时间间隔
粗略归一化，每轮约 41.19 和 58.86 ms。多出的三轮按 HBM 单轮时长估算约为
0.16 ms/token。掉速主要对应每轮 Decode 时间增加。代码路径中，UBC 在 SFA
消费前完成热池 Lookup/Maintain、远端 Gather、就绪路由发布，MTP 三轮也通过
这条路径。写回边界包含两次 TP 错误共识和每步一次的 pool 完成检查。
历史减层测得第 1、2、3 次 draft 每 rank 约 4,213、1,393、1,296
条 READ WQE，反映了首轮 4 行、后两轮各 1 行及较差的 TopK 局部性。
旧版诊断中的 4.14 ms 是减层、旧 CQ 配置的三次 Gather 累计时间。
本轮单独发起的 768-token UBC 请求完成，msprof 动态挂载拒绝了 PID，
因此全模型本轮没有算子级采样。Prefill 逐层 PUT 及其冷编译单独影响 TTFT。
全模型日志和逐请求对照位于 `results/full-6341a4689-node02/`。

## GLM-5.3 C8，64K 共享前缀与两个 4 GB URMA 内存池

本节复现单计算节点、双 Host DRAM 的全模型 Decode。历史基线使用 node05 的 8 张 NPU，DP0–3 读 node04，DP4–7 读 node05。每台 host 注册 **4,000,000,000 B**，两台合计 8,000,000,000 B。TP1、DP8、EP8，每卡 BS16、MTP3，目标模型 FULL_DECODE_ONLY 图，draft 为 eager。使用 Gather + SFA、IndexShare 提前一层、预取流 8 AIV。该场景复用已生成的同一个外部 Prefill 快照，128 个请求各有一个不同的后缀 token。输入为固定的合成 token 序列。

每层的物理页依次为保留页 0、512 个只读前缀页、4 个 rank 各 16 个私有尾页。每页 128 token，每个 packed KV 行 656 B。79 层的前缀占 3,396,337,664 B，每个池的 arena 占 3,827,513,344 B（577 × 128 × 656 × 79）。一个 exporter 只恢复一份主 KV，其他请求仍恢复各自的 indexer。每池若改成服务 8 个 BS16 rank，容量需要重新计算。

### 在其他机器上运行

1. 在同一 CANN、PyTorch、torch_npu、vLLM 环境中安装本分支，编译匹配的主扩展、native URMA 库和 kernel，准备模型需要的 C8 及 Gather 自定义 OPP。构建命令见 [URMA 构建说明](benchmarks/ubc_fuse/README.md)。原环境为 kvio-test、vLLM 0.29.0、CANN 9.1、Ascend A5。分别查询两个 host 和八张卡的 UDMA 设备名。
2. 每台内存服务器用独立运行目录启动一个 exporter，给出该机的实际地址、端口和设备名。保存本次 PID；保持进程存活直到校验结束。将两个 endpoint 分别放在计算节点两个不同目录，所有 worker 须能读这两个文件并能在各自目录中创建锁和 ready 文件。endpoint 含访问凭据，使用私有目录并按原字节复制。每次重新启动 exporter 都重新获取 endpoint。
3. 将同一模型和快照挂载进计算容器。快照目录需要 requests.json、摘要目录中的 complete 和 rank0/manifest.json，以及 manifest 列出的所有层文件。仓库内的 reference.json 保存私有池逐请求前 112 个输出 token ID 的 SHA-256，按 suffix 1000–1127 排列。回放会保存原始输出并逐请求校验摘要。相同 tokenizer、相同 token IDs、相同 checkpoint 和量化配置是逐 token 对照的前提。
4. 在算力节点的容器中按下面的变量启动服务。替换路径、网卡、IP 和设备名。基础环境应已设置 CANN、自定义 OPP 和 MemFabric 动态库搜索路径。服务继承这些路径。等待 /health 成功后，在另一终端使用相同的环境变量运行回放。

```bash
# 在两台 exporter 主机上分别执行
umask 077
mkdir -p "$POOL_DIR"
"$HOST_SERVER" "$HOST_UDMA" "$HOST_IP" "$PORT" "$POOL_DIR/endpoint.yaml" 4000000000 >"$POOL_DIR/exporter.log" 2>&1 &
echo $! > "$POOL_DIR/pid"
# 日志出现 READY 后复制本次 endpoint.yaml 到计算节点。
```

```bash
# 以下在计算容器中运行；路径为该容器可见的绝对路径
export MODEL=/mnt/paas/models/GLM-5.3-w4a4c8-mxfp4-22407b79
export SNAPSHOT_DIR=/path/to/capture OUTPUT=/path/to/new-output
export POOL_A=/path/to/pool-a/endpoint.yaml POOL_B=/path/to/pool-b/endpoint.yaml
export URMA_LIBRARY=/path/to/native/libkvio_urma.so URMA_KERNEL=/path/to/native/kernel.o
export NPU_URMA_DEVICES='{"0":"udmac0d1e2","1":"udmac0d1e2","2":"udmac0d1e2","3":"udmac0d1e2","4":"udmac0d0e2","5":"udmac0d0e2","6":"udmac0d0e2","7":"udmac0d0e2"}'
export KVIO_SHARED_PREFIX_DIGEST=3df1c0359e0fc078c13a8efbd1e36079dc81a716ad8685efc6f4a0d51d2c49c7
export VLLM_HOST_IP=192.168.0.196 HCCL_IF_IP=192.168.0.196
export HCCL_SOCKET_IFNAME=enp39s0f3 GLOO_SOCKET_IFNAME=enp39s0f3 TP_SOCKET_IFNAME=enp39s0f3
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=2
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=512 TASK_QUEUE_ENABLE=1 VLLM_USE_V2_MODEL_RUNNER=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:False
python benchmarks/ubc_fuse/dual_pool/serve.py
# 在另一个终端执行；OUTPUT 必须为新目录
python benchmarks/ubc_fuse/dual_pool/replay.py
```

客户端按 DP rank 定向发送 16 个请求，每个输入为 65,536 个共同 token 加一个私有 token，贪心生成 112 token。验收要求 128/128 输出与私有池参考的前 112 token 完全一致，external prefix hit 计数增加 8,388,608。使用独占的服务实例以便读取计数差值。每个请求保留一页尾部，max_model_len 为 65,664。启动器打开外部快照复用并关闭 vLLM 通用 prefix caching；进入调度前会校验 token IDs 的摘要和长度。

如需校验物理内容，将本次计算节点的各池 ready 记录、对应 manifest 和 check_pool.py 提供给对应 exporter 主机。以有权读取该 exporter 内存的账户在每台主机分别执行以下命令。每池应报告 79 层匹配，再停止计算服务，最后按保存的 PID 停止本次两个 exporter 并删除本次 endpoint 副本。

```bash
python3 check_pool.py --pid "$(cat "$POOL_DIR/pid")" --endpoint "$POOL_DIR/endpoint.yaml" \
  --ready "$READY_FILE" --manifest "$MANIFEST_FILE"
```

历史双池实验记录位于 node05 的 `/home/bob/kvio-profile-node04-node05-233128`。该次输出 128/128 匹配，external hits 为 8,388,608，MTP 接受 9,561 / 14,427。历史 DP0 trace 为该目录的 `trace_view.json`。

原始快照在共享盘的 `/mnt/sfs_turbo/kvio/glm53-c8-repro-20261119/node05-ubc-loopback/capture`，可在有相同挂载的计算节点直接使用。原始 token 参考保存在 node05 的 `/home/bob/kvio-full-prefix4g/private-urma/tokens128`。

采集与历史实验相同的满批 DP0 profiling 时，在运行 serve.py **之前**设置以下环境。在单独的新目录启动服务；先创建 gate 目录和 control.json，使 8 个 rank 各恢复满 16 个请求后一起开始 Decode。这个同步仅用于本次固定 128 请求的 benchmark。用同一组输入执行一次 replay.py；profile_hook 记录满足 16 请求、每请求 3 draft 的稳态 step 12–19，原始 trace 在 `$RUN/profile-bs16/profile/dp0`，collection.done 表示采集完成。下一组实验使用新的 RUN。

```bash
REPO=$(pwd)
RUN=$(mktemp -d)
export PYTHONPATH="$REPO/benchmarks/ubc_fuse/dual_pool/profile:$REPO:${PYTHONPATH:-}"
mkdir -p "$RUN/gate-bs16/ready"
echo '{"label":"gate-bs16","bs":16,"profile":true}' >"$RUN/control.json"
(cd "$RUN" && python "$REPO/benchmarks/ubc_fuse/dual_pool/serve.py")
# 另一个终端从仓库目录运行 replay.py
```

### 单机 4 GB 对照

只启动 node05 的一个 exporter，设 `KVIO_POOL_COUNT=1`、`POOL_A` 为其 endpoint；在启动服务和回放的终端均导出 KVIO_POOL_COUNT。为保持同一 arena 容量，8 个 rank 各 BS8，生成 120 token，target graph capture size 32，关闭 IndexShare 跨层预取。使用独立的 OUTPUT，直接运行相同的 serve.py 和 replay.py，省略前述用于双池 BS16 的 profiling hook。此配置的 64 个私有尾页由 8 × 8 个请求使用。双池实验使用默认的 KVIO_POOL_COUNT=2。

本轮 node05 单池对照来自独立 split 组的全模型预热；原始结果在 `/home/bob/kvio-fuse-feature-ab-z7xxdu/split/ubc/warm`。8 个 rank 的峰值均为 8，64/64 请求的前 120 个输出 token 与私有池逐项相同，external hits 增加 4,194,304，arena 为 3,827,513,344 B。该组使用单池实验工作树；本次整理后的分支以双池全模型验证。两组 BS、预取策略和输出长度不同，性能数字应分别报告。

### 2026-11-20 整理后分支的双池全模型复验

| 检查 | 本次结果 |
| --- | --- |
| 并发与输出 | 8 个 rank 各达到 BS16。128 个不同后缀，各生成 112 token，与私有池参考逐 token 相同 |
| 外部前缀命中 | 8,388,608 / 8,388,608 token；替换前缀中一个 token 后，服务返回 HTTP 400 |
| Host 物理数据 | node04 由 DP1 首次写入，node05 由 DP6 首次写入；回放结束后两池均有 79/79 层的物理前缀 SHA-256 与快照一致 |
| 内存 | 每池导出 4,000,000,000 B，各 rank 均报告所在池的 arena 为 3,827,513,344 B。rank 0–3 连接 node04，rank 4–7 连接 node05 |
| MTP3 接受率 | 9,561 / 14,427 = 66.27%，与历史双池记录相同 |
| DP0 设备侧稳态 step | 收集 step 12–19，取连续 target pass 首层 SFA 起点之间的 5 个完整间隔，均值 134.20 ms，范围 126.66–140.32 ms。历史相同口径 132.01 ms |
| 客户端 TPOT | 同时满批窗口 3.436 s，12 个满批采样点。请求在该窗口内的最少有效 token 数为 27，低于沿用的 28-token 门槛，本轮不发布稳态 TPOT。历史合格窗口为 55.35 ms/token |
| 代码检查 | URMA 布局、共享快照、预取和 SFA PD 连接器共 183 项定向单测通过；Ruff 及 git diff 空白检查通过 |

本轮原始证据位于 node05 的 `/home/bob/kvio-dual-repro-fZ0SJY`。下列文件均相对于此目录。

| 文件 | 用途 |
| --- | --- |
| `result.json`、`pool-check.json`、`physical-integrity.json` | 输出和命中计数、两池逐层物理校验 |
| `ubc/profile-bs16/item-*.json`、`ubc/profile-bs16/running.jsonl` | 每请求生成 token 与接收时间、各 rank 并发采样 |
| `trace_view.json`、`kernel_details.csv`、`rank0-analysis.json` | Perfetto trace、内核明细、设备 step 分析 |
| `server.log`、`client.log`、`pools.log`、`admission.json` | 服务、客户端、exporter 生命周期和不匹配前缀的拒绝结果 |

本次复用了共享盘上的已编译产物。C8、Gather 和通用 OPP 的搜索顺序以及 SDK、native 库的准确位置见该运行目录的 `launch.py`。同一共享盘环境可使用以下路径；移植时替换为目标系统对应的、与本分支 ABI 匹配的构建。

```bash
BASE=/mnt/sfs_turbo/kvio
SDK=$BASE/experiments/glm53-6layer-node07-64k-mtp3-20261117/memfabric
NATIVE=$BASE/experiments/ubc-fuse-integrated-20261118/results/full-6341a4689-node02/native-exact
export URMA_LIBRARY=$NATIVE/libkvio_urma.so URMA_KERNEL=$NATIVE/kernel.o
export MEMFABRIC_HYBRID_EXTEND_LIB_PATH=$SDK/extend MF_HYBM_URMA_SWAP_SPACE_SIZE=64
export PYTHONPATH="$SDK/runtime-1.3-cann91:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$SDK/extend:$SDK/runtime-1.3-cann91/memfabric_hybrid/lib:${LD_LIBRARY_PATH:-}"
C8=$BASE/experiments/ubc-fuse-20261117/opp-c8/vendors/custom_transformer
GATHER=$BASE/experiments/dsa-commit-acceptance-20261117/source/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
COMMON=$BASE/vllm-ascend-tp16/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export ASCEND_CUSTOM_OPP_PATH="$C8:$GATHER:$COMMON"
```

验收后停止本次计算服务和 node04、node05 两个 exporter，node05 的 8 张 NPU 均已释放。

## 2026-11-20 拆分 Gather + SFA 的双池与四池对照

使用 node05 的 8 张 NPU，GLM-5.3-w4a4c8-mxfp4-22407b79 全模型，TP1/DP8/EP8、每卡 BS16、MTP3。主模型 FULL_DECODE_ONLY，draft eager。输入沿用 digest 为 3df1c0359e0fc078c13a8efbd1e36079dc81a716ad8685efc6f4a0d51d2c49c7 的 65,536-token 快照，每个请求增加一个不同的后缀 token，生成 112 token。两组均关闭 IndexShare 和 hidden-state 预取。每 rank 使用 16 个 URMA jetty，window=64、completion_interval=16、max_inflight=2048。模型、快照、运行时 source、绑定及 native 产物相同。

| 项目 | node04 + node05 双池 | node03 + node04 + node05 + node07 四池 |
| --- | --- | --- |
| 每台 host 导出量 | 4,000,000,000 B | 4,000,000,000 B |
| 每池服务的 rank | 4 | 2 |
| 每池物理页数 | 577 | 545 |
| 每池实际 KV arena | 3,827,513,344 B | 3,615,242,240 B |
| 总导出量 | 8,000,000,000 B | 16,000,000,000 B |
| DP0 设备 step 均值 | 144.74 ms | 127.95 ms |
| 客户端满批稳态 TPOT | 61.65 ms/token | 54.61 ms/token |
| Gather 累计耗时 / step | 38.30 ms | 20.18 ms |
| Gather submit / step | 8.21 ms | 8.21 ms |
| Gather wait / step | 29.83 ms | 11.72 ms |
| SFA / step | 12.75 ms | 12.75 ms |
| MoE dispatch/combine / step | 13.11 ms | 15.51 ms |
| 采集 8 步的实际 READ 数 | 3,776,515 | 3,777,568 |
| 采集 8 步的 PUT 数 | 0 | 0 |
| 输出与私有池参考一致 | 128/128 | 128/128 |
| 外部前缀命中 token | 8,388,608 | 8,388,608 |
| MTP 接受率 | 9,561 / 14,427 = 66.27% | 9,561 / 14,427 = 66.27% |
| 物理前缀 SHA-256 | 两池各 79/79 层匹配 | 四池各 79/79 层匹配 |

四池设备 step 降低 11.60%，客户端 TPOT 降低 11.43%。READ 数相差约 0.028%，Gather 等待减少约 18.11 ms/step，MoE 耗时增加约 2.41 ms/step。设备计时取采集范围内的 5 个完整首层 SFA 起点间隔，READ 计数覆盖完整的 8 个采集 step。两组客户端公共满批窗口分别为 3.630 s 和 3.083 s，最少有效输出 token 分别为 30 和 28，均达到既定计时门槛。本节是单次运行的结果。

为保持被采集 rank 的远端服务器一致，四池映射采用 DP0–1 → node04、DP2–3 → node03、DP4–5 → node05、DP6–7 → node07。node03、node04、node07 仅提供 Host DRAM。每池包含保留页 0、512 个共同前缀页，以及两个 rank 各 16 个请求的一页私有尾部。尾页按 pool-local rank 编址。四池的 arena 变小来自每池私有尾页数量减少。

本轮沿用融合特性对照的运行时接线，native 从远端 kvio-ubc-sfa-offload-opt 的 a922c7523 重新编译。完整 source、运行脚本、C++ 绑定、OPP 和产物 SHA-256 在 node05 的 /home/bob/kvio-sfa-compare-1TcBxw 中。双池拆分组位于该目录的 split 子目录。四池入口与结果在 /home/bob/kvio-split-fourpool-LdaegS 中，source 指向同一份拆分运行时。移植时须同时使用 ABI 匹配的绑定和 native 库。

复现四池时，将原双池 urma_config 的 endpoints_by_dp_rank 改成以下顺序，使用本次新启动的四个 exporter descriptor；其余模型、BS、图、队列和预取配置保持上表设置。每次运行使用唯一目录和新的 KVIO_SHARED_RUN_ID。KVIO_SHARED_PREFIX_TOKENS=65536、KVIO_SHARED_TAIL_PAGES=1。

```python
endpoints_by_dp_rank = [
    endpoint_node04, endpoint_node04,
    endpoint_node03, endpoint_node03,
    endpoint_node05, endpoint_node05,
    endpoint_node07, endpoint_node07,
]
```

| node05 绝对路径 | 内容 |
| --- | --- |
| /home/bob/kvio-split-fourpool-LdaegS/trace_view.json | 四池 DP0 Perfetto trace |
| /home/bob/kvio-split-fourpool-LdaegS/kernel_details.csv | 四池算子明细 |
| /home/bob/kvio-split-fourpool-LdaegS/rank0-analysis.json | 四池设备 step 与算子分解 |
| /home/bob/kvio-split-fourpool-LdaegS/comparison.json | 双池和四池完整对照 |
| /home/bob/kvio-split-fourpool-LdaegS/result.json | 输出、接受率、物理校验与 rank 映射 |
| /home/bob/kvio-split-fourpool-LdaegS/pool-placement.json | 四个 exporter 的实际 NUMA 页分布 |
| /home/bob/kvio-sfa-compare-1TcBxw/split/trace_view.json | 同条件双池 DP0 trace |

实验结束后四个 exporter 和 node05 的 8 张 NPU 均已释放。

## 2026-11-20 远端 SFA 融合分支复验

远端 kvio-ubc-sfa-offload-opt 的 a922c7523 已重新构建 native、隔离绑定、全模型接线绑定和 SfaOffloadOpt OPP。完整构建目录为 /home/bob/kvio-sfa-compare-1TcBxw，产物摘要在 build-manifest.json。

单卡 Graph 对照使用 64 个查询行、TopK 2048、656 B packed KV、16 jetty、completion_interval=16。每种模式采样 40 次，两种计时顺序下每次均实际提交 6,554 条 READ；默认融合与拆分各 419 个 CQE，tile_rows=32 为 422 个 CQE。回读 KV 字节一致，融合输出相对拆分的最大绝对误差为 0.015625，平均绝对误差为 3.3993e-8。

| P50 | 先测拆分 | 先测默认融合 |
| --- | --- | --- |
| Gather + SFA | 358.60 us | 366.05 us |
| 默认融合 | 357.41 us | 357.73 us |
| tile_rows=32 | 349.54 us | 351.41 us |
| tile_rows=16 | 370.65 us | 373.62 us |

全模型默认融合与上节双池拆分采用相同并行、批量、请求、内存池和关闭预取的设置。默认融合 DP0 为 146.15 ms/step，拆分为 144.74 ms/step。默认融合算子累计为 53.67 ms/step，拆分 Gather + SFA 合计 51.05 ms/step。完整 8 步分别提交 3,884,415 和 3,776,515 条 READ。融合组 128 个请求均生成 112 token，0/128 与参考逐 token 相同，其中 55 个请求的首 token 已不同；MTP 接受率为 67.54%。两个池的物理前缀仍均为 79/79 层匹配。生成轨迹和稳态读取量已经出现差异，整网数据应结合这些差异评估。

融合组原始结果位于 /home/bob/kvio-sfa-compare-1TcBxw/fused，包含 trace_view.json、kernel_details.csv、rank0-analysis.json 和 result.json。单算子原始数据位于同目录的 micro 下。tile_rows=32 的全模型测试尚未执行，队列在用户要求四池拆分组优先后已取消。


## 2026-11-20 四卡六层模型官方配置对照

本轮在 node05 的物理 NPU 0–3 完成四组测试，ASCEND_RT_VISIBLE_DEVICES 固定为 0,1,2,3。4–7 卡未用于本实验，期间已有其他任务在使用它们。并行固定 DP4 / EP4 / TP1，每卡 BS16，MTP3，V1 runner。target 使用 FULL_DECODE_ONLY，capture size 为 64，draft 使用 eager。本轮未测试 V2。

模型为 /mnt/sfs_turbo/kvio/glm53-c8-repro-20261119/reduced-c8-six-fourway，从 GLM-5.3-w4a4c8-mxfp4-22407b79 保留主模型第 0–5 层，将原 MTP 第 78 层映射为第 6 层；未转换张量，保留全部 256 个路由专家。新的 TP4 Prefill 实际计算了 65,536 token 的七层 KV，四个 TP rank 的组件 SHA256 完全一致，rank 0 文件 SHA256 也已校验。未使用全模型的 MTP KV 代替减层模型缓存。

所有组使用同一份新快照和共同前缀，digest 为 3df1c0359e0fc078c13a8efbd1e36079dc81a716ad8685efc6f4a0d51d2c49c7。64 个请求各加一个不同 suffix token，输入 65,537 token，输出 112 token，seed=1024，temperature=0。四组逐 token 输出完全一致，每组峰值均为四个 rank 各 BS16，prefix 命中总计均为 4,194,304 token。六层模型的 MTP 接受数均为 0，不能用本轮数据推算全模型的接受率或绝对 TPOT。

参数参考 [GLM-5.2 & GLM-5.3 官方教程](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html#51-context-below-1m) 的 Decode 配置，并适配当前 vLLM 0.29.0 / Ascend V1。LM-head TP 从教程的 8 调整为本次的 4，MTP 固定为 3，BS 固定为 16。本轮比较的是参数组合，未分别归因每一个开关的收益。

| 参数 | 基线 | 官方参数组合 |
| --- | --- | --- |
| async scheduling | false，显式 no-async-scheduling | true |
| finegrained_tp_config.lmhead_tensor_parallel_size | 1 | 4 |
| enable_cpu_binding | false | true |
| multistream_overlap_shared_expert | false | true |
| enable_mlapo | false | true |
| OMP_NUM_THREADS | 2 | 10 |
| HCCL_BUFFSIZE | 512 | 900 |
| VLLM_ASCEND_DP_ALLREDUCE_ON_NPU | 0 | 1 |

两组共同启用 recompute_scheduler_enable 和 enable_npugraph_ex，enable_static_kernel=false、enable_super_kernel=false、enable_fused_mc2=0、HCCL_ALGO=level0:fullmesh、ASCEND_LOCAL_COMM_RES={"version":"1.3"}。PYTORCH_NPU_ALLOC_CONF 固定 expandable_segments:False。此前直接使用教程的 True 时，UBC 初始化报 logical MR spans mapped allocations；当前 direct MR 注册要求逻辑区域来自单个分配。HBM 与 UBC 在本轮保持相同 allocator 设置，未声称已经穷举 HBM 所有最优配置。

HBM 使用完整设备 KV、prefix caching 开启、600 个逻辑 block。UBC 使用共享前缀物理页、prefix caching 关闭、8480 个逻辑 block；每个请求保留一页私有尾部。UBC 固定 Gather + SFA，关闭 IndexShare KV 预取和 hidden states 预取，16 AIV、window=64、completion_interval=16、max_inflight=2048，656 B/READ。rank 0、1、2、3 的池依次位于 node04、node03、node05、node07，只有 node05 使用 NPU，其余三台仅提供 Host DRAM。每池 exporter 分配上限为 4,000,000,000 B，实际 arena 为 310,933,504 B。两个 UBC 组四个池均通过 7/7 层物理前缀校验，原始证据见各组 physical-integrity.json。

### 计时口径和结果

rank 0 profiling 覆盖第 12–19 个满足 BS16、每请求三个 draft token 的 Decode step。设备 step 采用连续 target 首层 SFA 起点之间的间隔，去除采集首尾后统计五个完整间隔。它包括采集时的执行间隙和开销，不等同于无 profiling 的 TPOT。

为避开采集与早期 SSE 缓冲，本轮另统一统计每个请求第 64–104 个输出 token 的客户端公共窗口。验证 collection.done 的墙钟时间早于窗口起点，四个 rank 均为 BS16，窗口至少 0.5 s、至少四次满批采样、每请求至少 16 个计时 token。四组均通过，实际窗口 0.786–1.155 s、满批样本 6–9 次、最少计时 token 36–38 个。该口径作为本节稳态 TPOT；它与前面全模型实验的较长窗口门槛不同，不能混用。每个配置只有一次服务运行。

服务端全程均值从 request_time_per_output_token_seconds 的 sum/count 增量得到，定义为每请求 decode_time / (generated_tokens - 1) 后取均值；种子请求不计入增量。它包含本轮采集开销，单独列出。

| 模式 | profiling step ms | 采集后满批稳态 TPOT ms/token | 服务端全程均值 ms/token |
| --- | --- | --- | --- |
| HBM 基线 | 27.926 | 24.083 | 32.862 |
| HBM 官方参数 | 24.678 | 20.154 | 27.362 |
| UBC 基线 | 35.901 | 30.217 | 38.625 |
| UBC 官方参数 | 30.979 | 26.895 | 36.276 |

官方参数组合使 HBM 的稳态 TPOT 降低 16.31%，UBC 降低 11.00%；profiling step 分别降低 11.63% 和 13.71%。本次已测最优 HBM 为 20.154 ms/token，UBC 为 26.895 ms/token，UBC 多 6.741 ms/token，即 33.44%。这是减层模型、MTP 接受率为零下的单次运行结果。

UBC 基线的完整八个采集 step 提交 817,440 条 READ，官方参数组为 818,913 条，增加约 0.18%；两组 PUT 均为零。这些数来自 native 队列序列号差值，未用 miss 或理论 topk 数代替实际 WQE 数。改善未伴随 READ 数量减少。

### 优化后 UBC 与 HBM 的差值

| rank 0 profiling 指标，每 step | HBM 官方参数 | UBC 官方参数 |
| --- | --- | --- |
| step | 24.678 ms | 30.979 ms |
| 可见 kernel 活动并集 | 9.787 ms | 14.241 ms |
| step 内未被该并集覆盖的时间 | 14.891 ms | 16.738 ms |
| SFA 累计 | 1.308 ms | 1.285 ms |
| Gather submit 累计 | 0 | 2.211 ms |
| Gather 独立 wait 累计 | 0 | 0.160 ms |
| Gather finish 累计 | 0 | 0.031 ms |
| DsaMaintain 累计 | 0 | 5.164 ms |
| DsaLookup 累计 | 0 | 0.272 ms |

profiling step 多 6.301 ms，其中可见 kernel 活动并集多 4.454 ms，未覆盖的时间多 1.847 ms。后者不能直接全部归因于 CPU 计算。DsaMaintain 有跨流覆盖，其独占于所有其他可见 kernel 的时间约 1.115 ms；Gather 并集约 2.402 ms，其中约 0.522 ms 不与其他可见 kernel 重叠。算子累计不能直接相加解释 step 差值。独立 wait 仅度量提交之后的等待，submit 内也可能因在途队列达到上限等待 CQ；不能把 0.160 ms 当作总远端等待成本。

下一步若继续优化，应优先定位主机下发与依赖间隙、维护/查找路径，以及 submit 的队列处理开销。此次只有配置收益已得到验证，未修改或合入新的算子实现，也未合入此前仍未验证的预取限核改动。

### 原始文件和复现入口

实验根目录为 node05 的 /home/bob/kvio-fourcard-six-rslncijc。matrix.json 保存参数对照，comparison.json 汇总四组结果，artifact-manifest.json 保存运行源码和 native 产物的路径与 SHA256，cleanup.json 保存释放记录。快照验证见 capture-validated.json，新快照目录为 snapshot，实际捕获文件在 capture/rank0。

| 组目录，均位于实验根目录下 | 含义 |
| --- | --- |
| hbm-baseline | HBM 基线 |
| hbm-decode | HBM 官方参数组合、本轮已测最优 |
| ubc-baseline | UBC 基线 |
| ubc-official | UBC 官方参数组合、本轮已测最优 |

四个组目录下均有 trace_view.json（Perfetto 可打开）、kernel_details.csv、rank0-analysis.json、result.json 和 steady.json。trace 为 DP rank 0；UBC rank 0 实际读取 node04 Host DRAM。两个 UBC 组另有 physical-integrity.json，ubc/profile-bs16/profile/dp0/queue-counts.json 保存实际 READ/PUT 数。

launch.py 保存完整参数，hbm/node05.argv.json 或 ubc/node05.argv.json 是实际启动 argv，bootstrap 下为采集、满批门控和 benchmark 专用响应处理。响应处理只移除流式消息中重复回显的整段 prompt_token_ids，保留输出 token ID 和 usage；采集、门控与响应处理在全部四组一致。steady.py 重新核验采集后公共窗口，metrics.py 汇总服务端指标，analyze.py 解析组内 kernel_details.csv。完整二进制构建目录与上一节相同，为 /home/bob/kvio-sfa-compare-1TcBxw，使用 ABI 匹配的绑定和 native。

再次运行时须建立新实验目录，复制上述脚本及匹配的 source/OPP/native，调整 launch.py 中的网卡、IP、端口和模型路径；模型路径必须同时匹配 snapshot manifest.model。为每次测试创建新的输出与门控目录，禁止复用已存在的 ready 标记。先完成新模型真实 Prefill 快照校验，再跑 HBM 生成 reference-generated.json，UBC 的 reference.json 指向该文件。UBC 每次启动新的 exporter，使用新 descriptor 和共享运行 ID，测试后由 run.sh 的 EXIT trap 停止本次服务与四个池。

四组实验结束后已释放 0–3 卡及 node03/node04/node05/node07 上本次的四个内存池，32857 exporter 端口及 29772 API 端口均确认无监听。4–7 卡上的其他任务未作操作。


## 2026-11-20 八卡全模型官方参数复验

用户允许八卡空闲时进行全模型测试后，确认 node05 的 NPU 0–7 均无运行进程，再启动本轮实验。复用了上一节有效参数，改为 DP8 / EP8 / TP1、每卡 BS16、MTP3、LM-head TP8，V1 target FULL_DECODE_ONLY、draft eager，capture sizes=[64]。模型为 /mnt/paas/models/GLM-5.3-w4a4c8-mxfp4-22407b79，实际配置为 78 层主模型和一层 MTP。沿用先前真实 TP8 Prefill 的 79 层、65,536 token KV 快照，同一前缀 digest、128 个 suffix 请求、每请求输出 112 token。新目录为 /home/bob/kvio-full8-official-z5fvyycl，input-validation.json 固定模型配置和快照 manifest 的 SHA256。

先运行 HBM，退出并释放八卡后运行 UBC。两组统一使用 async scheduling、CPU binding、shared expert overlap、MLAPO、OMP_NUM_THREADS=10、HCCL_BUFFSIZE=900、DP_ALLREDUCE_ON_NPU=1 和 expandable_segments:False。UBC 保持 Gather + SFA、关闭两类预取、16 AIV、window=64、completion_interval=16、max_inflight=2048。八个 rank 依次每两个使用 node04、node03、node05、node07 的池，四个 exporter 各 4,000,000,000 B；每池共享前缀 arena 为 3,615,242,240 B。只有 node05 使用 NPU。

### 正确性和计时边界

两组均生成 128 × 112 token，128/128 请求与同一份参考逐 token 一致，总 prefix 命中均为 8,388,608 token。两个组的八个初始 BS16 门控标记均齐全，rank 0 profiling 在第 12–19 个 BS16 Decode step 采集。UBC 的四个池均通过完整 79/79 层物理前缀 SHA256 校验。两组原始 MTP counter 均为接受 9,561 token、draft 14,811 token，比值 64.5534%。

| 本轮全模型指标 | HBM 官方参数 | UBC 官方参数 |
| --- | --- | --- |
| rank 0 profiling step，五个完整间隔 | 60.795 ms | 99.219 ms |
| 可见 kernel 活动并集，每 step | 60.485 ms | 94.027 ms |
| 服务端请求平均 TPOT，全程统计 | 27.342 ms/token | 1301.017 ms/token |
| 客户端八卡满批稳态 TPOT | 无有效公共窗口 | 无有效公共窗口 |

本轮两组客户端均未满足满批公共窗口验证。HBM 的常规 14–105 token 窗口为负，UBC 常规窗口仅约 0.101 s 且无满批采样；改用与减层实验一致的 64–104 token 窗口仍均无效。不得用 profiling step 除以假设的接受长度冒充客户端稳态 TPOT，也不得把上表全程请求均值当作满批稳态值。

### UBC 收尾异常

UBC 满批八个采集 step 的 CPU 标记间隔约 0.095–0.104 s/step；请求陆续结束后，运行中请求数降至每 rank 2–4 时仍长时间未结束。客户端每请求首个输出事件到末事件的间隔约 2.810–248.934 s，最终全部正常完成且 token 校验通过。这导致请求平均 TPOT 达到 1301.017 ms/token。必须同时报告这一现象，不能仅以 99.219 ms/step 宣称整轮性能达标。

收尾期间存在新的 Triton 编译产物，IR 函数为 sparse_offload_plan.py 的 _resident_plan_inputs，原始 IR 文件时间晚于采集结束约 30 s；日志含 SSBUFFER return code=2, will fallback to enable_dynamic_cv_pipeline=False。IR 证据已保存在 tail-jit/7V4ZXK3ADbWA1oNRMGk8Jvj2DkQ7ePAUEJqub6pGWpA 下。编译日志输出可能缓冲到关停时，不能仅以日志行时间定位编译耗时。

代码层面，model_runner_v1.py 的图分派要求 uniform_decode，非均匀 Decode 的图模式还会跨 DP 同步；本轮只预捕获 64 token 的 target 图。尚未采集收尾区间的运行时图模式和编译时间分解，因此不能断言全部收尾延迟都由图回退或某一个 JIT 内核造成。后续应在同一服务上对规划内核的不同实际形状充分热身、重复整批请求，并记录每步图模式和 num_scheduled_tokens，再区分冷态编译、图覆盖和执行开销。

该问题在历史四池基线也有证据。/home/bob/kvio-split-fourpool-LdaegS 的 metrics-before.txt / metrics-after.txt 同口径请求平均 TPOT 为 1502.851 ms/token，旧记录只报告其满批窗口 TPOT 54.607 ms/token。本轮不将两种口径混用，也不把收尾问题归为新参数首次引入。历史与本轮为不同服务运行，只能作参考。

### 满批算子差值

UBC profiling step 比 HBM 多 38.424 ms。UBC 的 Gather submit / 独立 wait / finish 分别累计 8.048 / 10.323 / 0.262 ms/step，Gather 活动并集为 18.633 ms/step，其中 13.286 ms 不与其他可见 kernel 重叠。SFA 为 HBM 13.234、UBC 12.677 ms/step。DsaMaintain 累计 21.460 ms/step，但不与任何其他可见 kernel 重叠的时间仅约 0.024 ms，跨流覆盖明显；不能将其累计直接加到主流延迟。MoE dispatch/combine 累计从 7.180 增至 15.105 ms/step。

完整八个采集 step 实际提交 3,693,258 条 READ、0 条 PUT，每条 READ 为 656 B。计数与五个稳态 step 间隔的计时范围不同，原始队列计数在 ubc/ubc/profile-bs16/profile/dp0/queue-counts.json。独立 wait 不包含 submit 阶段因在途上限而发生的等待。

### 结果位置和资源释放

实验根目录 /home/bob/kvio-full8-official-z5fvyycl 下的 hbm、ubc 分别保存两组数据。两组目录均有 trace_view.json（Perfetto）、kernel_details.csv、rank0-analysis.json、result.json、steady.json、launch.py 和实际 argv。comparison.json 汇总完整对照。UBC 另有 physical-integrity.json，rank 0 读取 node04 Host DRAM。run-all.sh 保存先 HBM 后 UBC 的顺序和八卡空闲检查，测试使用独立的 29774 API 端口及 32859 exporter 端口。复现需建立新目录，禁止复用输出及门控标记。

测试结束后八卡均确认无运行进程，四个远端池已停止，API 和 exporter 端口均无监听，见 cleanup.json。本轮仅新增实验记录，未合入算子改动或未经验证的预取改动。


## 2026-11-20 收尾冷编译修复与 DeepEP SIMT 对照

本轮按用户要求多个 agent 并行，仅使用 node05 的物理 NPU 0–3。主复现用 0–1 卡 DP2 / EP2 / TP1、每卡 BS16、六层 C8 + 一层 MTP、MTP3；3 卡做规划/回写/RoPE 多尺寸语义微测；2 卡做 native SIMT 单算子；主复现释放后 0 卡补独立 CQ 回收 ABA。未使用 4–7 卡或其他服务器的 NPU。主复现只用 node04/node05 Host DRAM 池，初始基线沿用 4 GB exporter，修复组改为每池 512 MiB、实际 arena 310,933,504 B。独立单算子使用自有 256 MiB 本机池。

### 收尾根因与修复

对全模型旧缓存的复查显示，profiling 完成后仍新增 101 个 Triton 编译变体，持续约 245 s，与最长约 249 s 的首末输出事件跨度吻合。主要为 _prepare_positions_and_prolog_slots 56 个、_guard_attention_output 24 个、_prepare_tail_pages 14 个、_plan_writeback 4 个，另有 RoPE/长度指针对齐等变体。

普通六层模型的 MTP 接受率为零，同长请求基本同时结束，不能直接复现收尾。此次给 32 个请求循环设置 max_tokens=31/34/49/66/81/112，强制请求数逐级下降。同一服务先 cold，再重复同样请求 warm；使用相同 64K 六层真实 KV 快照及 suffix1000–1031。两组每轮输出逐请求与 HBM 参考一致，并直接跨 case 校验全部 token。target 图分派全程 FULL、padded_tokens=64，长停顿集中在 MTP eager 的 sample/规划路径。一个原始尾段 step 的 execute 约 3.7 s、sample 约 21.8 s，而 target 仍 FULL，故不能再把这批长暂停归因于 target 图回退。

修复没有新增生产文件或环境变量，仅改四个现有 Triton 文件。

| 文件 | 修改 |
| --- | --- |
| sparse_offload_plan.py | 将位置/slot 的五个计数及 tail TASKS 作为不特化的运行时标量；两条 lengths 向量保持 16 B 对齐；零请求早退 |
| kvio_graph.py | guard 的 N 不随 token 数值/整除性生成新编译变体 |
| kvio_writeback.py | REQUEST_BLOCK 根据持久池容量和请求数上界确定，避免收尾反复变化 bucket |
| rope.py | SISO num_tokens 只作 runtime loop 上界，取消不必要的值/整除性特化 |

没有改变 URMA 队列、远端布局、数据精度或 SFA 接口。计数只参与 mask/循环边界，静态向量尺寸仍保持编译期常量。

| 严格两卡六层复现 | 基线 | 最终四文件修复 |
| --- | --- | --- |
| 冷批次 wall，包含初次恢复/编译 | 251.345 s | 42.216 s |
| 冷批次最大首末输出事件跨度 | 208.392 s | 2.347 s |
| 热批次 wall | 4.539 s | 4.360 s |
| 热批次最大首末输出事件跨度 | 2.340 s | 2.288 s |
| 首个请求完成后的新编译变体 | 60 | 0 |
| cold / warm 输出逐请求匹配 | 32/32、32/32 | 32/32、32/32 |

基线的 late variants 为 positions32、guard14、tail8、resident1、writeback3、rope2；最终全部为零。修复后首个请求完成后的 step 均无超过 1 s 的暂停。完整 cache 元数据数量从 88 降为 27。热态单轮差异较小，不宣称稳态吞吐显著提高；首末输出事件有聚合 token，不能将事件跨度直接除 token 数当严格 TPOT。

首 token 前仍有约 37 s 的初次静态/MTP 编译，这是启动热身问题，与此次收尾暂停分开记录。修复后全层八卡尚未复测；2.347 s 是两卡六层结果，不能写成全模型结果。

证据根目录 /home/bob/kvio-tail-simt-i9gr10fb。有效对照为 tail-baseline 与 tail-fixed-complete，后者启动前固定四个文件 SHA256，source-manifest.json 与运行后复核一致。tail-fixed 为探索运行，其 writeback 文件在启动后被替换，已标注 PROVENANCE.txt，禁止用作严格 A/B 结论；tail-fixed-final 是少了最终 RoPE 修复的中间三文件组。最终分析在 tail-analysis/comparison.json、findings.md、cross-case-token-validation.json，以及每 case 的 inventory.csv/json、jits.json；steps/dispatch/plan/jit JSONL 在组内 ubc 下。

19 项 CPU 回归测试在主工作树及独立审计均通过，覆盖真实 Ascend binder key、连续/对齐、零请求与 bucket 稳定性。NPU3 多尺寸语义覆盖 Native/local copy、partial-prefix 跨 parity、writeback descriptor count/MR/local/remote/bytes；RoPE 的 head1/head32 gathered cos/sin 和 head4 NeoX cache/position 共 30 组输出逐元素 bitwise 一致。Ruff check/format 与 git diff --check 通过；全仓 format.sh ci 仍因缺 pre-commit 不可运行。主工作树修复提交为 957f6a818、83a794470、29d25e0b0。

### DeepEP-Ascend 思路对照与 SIMT 实测

参考上游 deepseek-ai/DeepEP-Ascend 的 4dfccac4fc345519427e1019557301c9e59e9c76。[handle.hpp 的 ring_doorbell](https://github.com/deepseek-ai/DeepEP-Ascend/blob/4dfccac4fc345519427e1019557301c9e59e9c76/deep_ep/include/deep_ep/comm/handle.hpp) 明确在 SQ head 写入之后、doorbell 前后使用两次 DDR DSB；SIMT WQE 字段写入参考 impls/ep 的 dispatch/combine。直接 GM 写、V→S join 与双 DSB 作为候选实现的显式顺序，不能用 CPU wire 编码校验代替硬件可见性验证。

当前 Gather 已有每 AIV 独立 jetty/SQ/CQ、最多 64 条 WQE 的 UB staging + 批量 DataCopy 发布、CQ 每16条 checkpoint 和 inflight2048。批请求与每 AIV 通道不能再次计为 SIMT 新增收益。可测试的新增部分是并行 WQE 字段构造、直接 SQ GM 写入，以及减少逐 miss 标量操作。

UB staging 直接由 VF 读取的候选出现 err341。纯 constant→GM VF probe 通过，加入 TPipe UB 读即失败；线程降为256、READ降为48仍失败，故问题已缩小到本次 UB/SIMT 地址或编译交互，不能归为 CQ 协议，也不能声称所有编译器均不支持。使用独立 GM descriptor staging 的兼容候选通过设备验证；普通 GM load 曾读到旧 descriptor，虽 READ/CQ/ready 都对，但 KV 字节大量不对，改为 asc_ldcg 绕 L1 后完整字节才通过。

严格 canonical ABA 固定 NPU2、本机 Host DRAM、48行、每条656 B、8 AIV/jetty、CQ interval16、inflight2048、max_io4096。原始 a922 的 native kernel 与候选同池/同输入测量，均严格 21,136 READ、1,326 CQE、13,865,216 B KV 与 ready 路由校验通过。

| 单次完整 Gather，ACL Graph P50 | 时间 |
| --- | --- |
| 原始 canonical，先测 | 553.75 us |
| SIMT + GM staging + asc_ldcg，64窗口 | 725.62 us |
| 原始 canonical，再测 | 548.69 us |

候选慢约 31–32%，不合入。修改源码但关闭候选的 build-base 为549.33 us，与原始基线范围一致。额外 GM staging、每批 VF 启动及 join 的成本尚未摊薄。扩大窗口到1024，max_io32768 的同条件对照也通过全部数据检查，但 legacy720.31 us、SIMT853.48 us，仍慢约18.5%；不能把大批量改动算作已验证 SIMT 收益。

分段 profiling 每类采八次，原始 canonical 的 submit/wait/finish 平均为523.285/27.636/1.999 us，SIMT64 为719.716/3.661/2.190 us。wait 更短主要伴随提交更慢，总 Gather 反而更长，不能只看 wait 判断收益。全模型旧 profiling 中 submit 约8.048 ms，占99.219 ms step约8.1%，其中独占其他可见 kernel 约5.54 ms；仅替换 WQE 构造不能承诺整网倍数提速。

SIMT 结果及 SHA256 在 /home/bob/kvio-simt-native-ab-20261120/comparison.json；canonical64-trace_view.json、simt64-final-trace_view.json 可用 Perfetto 打开，CSV 同前缀。源码候选在 /home/bob/kvio-simt-urma-runtime-20261120，仅用于实验，未合入远端。原始 wire CPU oracle覆盖 partial/checkpoint/owner/ring及uint32 wrap，硬件数据校验仍是必要条件。后续若继续，应先解决直接 UB/SIMT 交互或从已有 GM 计划直接生成 WQE，避免新增暂存与细粒度 VF 启动；当前未验证这些路径的收益。

### 独立 CQ 渐进回收负结果

另独立测试压力等待时只回收到足够容纳新窗口，最后 wait 仍全部 drain。NPU0、8 AIV、window64、CQ16、inflight2048、max_io4096，21,136 READ/1,326 CQE、KV 与 ready 均通过。两组只换 kernel，使用同一 library，并启用同一压力计数诊断。

| ABA | P50 | P95 | 每调用 pressure 计数 |
| --- | --- | --- | --- |
| 基线 | 463.61 us | 464.29 us | 8 |
| 渐进回收 | 471.13 us | 475.68 us | 79 |
| 基线复测 | 461.18 us | 461.98 us | 8 |

更多的频繁 poll/queue 保存抵消了局部早返回收益，本 case 慢1.62–2.16%，不合入。不同卡/内存放置的绝对延迟不能和上面NPU2跨表比较，只采用各自同池ABA。数据与二进制摘要在 /home/bob/kvio-pressure-ab-20261120/comparison.json，独立审计在 /home/bob/kvio-native-audit-20261120/AUDIT.md 和 TAIL_REVIEW.md。

全部主复现服务和独立测试池均已停止，0–3 卡已释放，未操作4–7卡上的任务。仅合入经过验证的尾段编译修复；SIMT、压力回收和此前未验证的预取改动均未合入。


## 2026-11-20：legacy Gather 低核跨层预取重评（六层、十层）

按用户要求只使用 node05 物理 NPU0–3，每个 case 两张卡；4–7 卡不参与。固定已通过 KV 字节/ready 校验的 canonical legacy kernel，主 Gather 为16 AIV/jetty、window64、CQ interval16、inflight2048，不混入 SIMT 或压力回收候选。分别测试关闭预取及提前一层、1/2/4/8-AIV 预取。预取池的 jetty 数与预取流的 vector limit 同步设置；主计算流始终32 Cube/64 Vector，主池仍16 jetty。

### 十层模型与正确性门槛

十层模型为 `/mnt/sfs_turbo/kvio/glm53-c8-repro-20261119/reduced-c8-ten-fourway`，从 GLM-5.3 C8 源权重保留主层0–9、原 MTP78重编号到10，保留全部256专家，不转换精度。40个shard、12,553个tensor、50.2285 GiB；derivation.json 和 validation.json 记录 payload SHA256、tensor header、量化描述及配置核验。不是早期 GLM-5.2 C4 十层模型。

TP1/DP2/EP2、每rank BS16、MTP3、target FULL_DECODE_ONLY capture64、draft eager、LM head TP2，沿用已验证的官方配置。输入为固定65536-token共享前缀加suffix1000–1031、输出112 token；不是 NarrativeQA。本次重新执行 TP2 prefill，保存主10层+MTP共11层真实KV，并单独跑十层HBM生成32个参考输出。五个筛选组的cold/warm/measure/profile四阶段共640个输出均与新参考逐token一致；每轮prefix hits=2,097,152。

node04和node05各提供512 MiB独立Host池，rank0远端读node04、rank1回环读node05；十层arena为488,609,792 B。并行两个case时每host合计1 GiB，低于4 GB上限。IndexShare类型为full/full/full/shared/shared/shared/full/shared/shared/shared，能将6层的Gather移到预取流；六层模型仅有3层。

### 十层筛选结果：不同时间/卡对，仅用于选候选

TPOT取未开启profiler的64–104输出token公共稳态窗口，两个rank均BS16；profile step取五个同类设备边界间隔，二者分开统计。实际READ取另一个8-step完整计数窗口，不能与五步或非profile时间混算IOPS。

| 预取AIV | NPU | TPOT ms/token | Profile step ms | target SFA整体区间之和 ms | rank0实际READ/8steps | 其中预取READ |
| --- | --- | --- | --- | --- | --- | --- |
| 关闭 | 0–1 | 26.5205 | 33.4687 | 1.5953 | 896,011 | 0 |
| 1 | 0–1 | 27.4315 | 32.4392 | 6.0370 | 913,842 | 109,395 |
| 2 | 2–3 | 27.7220 | 35.5035 | 4.0119 | 885,423 | 109,395 |
| 4 | 0–1 | 25.0709 | 32.1200 | 2.8065 | 889,497 | 109,395 |
| 8 | 2–3 | 27.9294 | 34.9514 | 2.2033 | 891,165 | 109,395 |

实际READ为main+prefetch两套队列的SQ增量减PUT；本次PUT=0。逐jetty按uint32环绕处理，两rank均验证error=0、pending=0、producer==retired，CQ是checkpoint数量而不是READ数。两套队列都统计，避免把转移到预取流的READ误报为消失。十层预取覆盖约12%，六层约2.8%；main context含target leader和MTP，现有总计数不能拆出逐层miss或MTP独立READ。

### 低核的代价发生在哪里

十层同一批6个预取调用，1/2/4/8-AIV的平均submit为757.15/418.64/216.38/115.14 us，独立wait为157.33/159.60/158.11/157.90 us。对应SFA整体区间为901.23/562.98/361.85/260.71 us，但SFA的aicore/aiv核心执行时间仍约155–164 us，launch始终32 AIC/64 AIV。证据支持预取占用部分Vector资源后延迟了全宽MIX算子的调度/完成；不能写成SFA算术本身变慢，也不能仅凭时间轴99%以上重叠声称预取被完全掩盖。

低核首先拉长submit驻留，并非独立wait更长。submit内部也可能因在途压力等待，单独缩短wait或推迟CQ drain不保证改善此处竞争。预取迁移6次target Gather后，target主流Gather从约0.778 ms降到0.289 ms，但预取本身及SFA整体区间增长必须一起评估；MTP三次主流Gather仍约1.66–1.79 ms。

六层先完成同卡、同一对持续运行Host池的off→p1→off控制。三个未profile轮的均值分别26.3528/25.2339/24.4892 ms/token；两次off漂移1.8636 ms，p1位于其间，不能据此认定有稳定收益。其完整数据一并保存，避免只报告最好的单轮。

十层五组原始证据：`/home/bob/kvio-prefetch-ten-g2p702_w`；六层：`/home/bob/kvio-prefetch-lowcore-cx0641sh`。各case的`trace_view.json`可用Perfetto打开，`kernel_details.csv`、`rank0-analysis.json`、`ubc/queue-counts-rank{0,1}.json`及各phase summary均保留。仓库内可移植结果见`benchmarks/ubc_fuse/lowcore_20261120/`。实验运行时基于tail-fixed-complete/source固定快照，包含lookahead提交位置与独立预取核数接线；不是声称未修改的生产HEAD直接具有相同实验行为。候选配置提交ba794d7fa位于独立工作树，尚未合入远端fuse分支。

### 待验证方向：宽核提交、少核等待

用户提出submit放计算流、独立wait放限核预取流。该方向可以将WQE生产速度与CQ轮询占用分开，但当前数据只证明低核submit更慢，不能证明拆流端到端获益。主流submit会串行占用当前层SFA之前的时间；submit内部仍可能因inflight压力等待，尚不能理解为无等待的纯发布。少核wait也仍占AIV，不能保证与全宽MIX SFA无资源竞争。

当前UrmaGatherPool.gather在一次native自定义op内同流执行submit/wait/finish，transaction还限制一个Graph submission stream。因此需要显式拆分submit与complete阶段，令少量wait worker覆盖全部持久jetty，保证submit完成事件→wait/finish→下一层consume；同context不能让前一轮wait与下一轮submit并发改SQ/CQ，plan/workspace/ready的生命周期也必须覆盖完成事件。仅在Python外层换stream或把16通道wait直接改成1个原有block，不能作为正确实现。此方向暂列后续候选，尚未进行硬件性能与Graph正确性验证。

### 十层同卡、同池 ABA 最终结果

三组均使用NPU0–1，复用同一对持续运行的node04/node05 exporter，每host512 MiB。同模型、快照、参考输出、源文件与客户端；8个关键运行时文件SHA256在复验前后相同。p4保留了筛选时的HCCL/DP/connector控制端口，URMA exporter端点相同，故不声称启动参数逐字只有一项不同。

| 顺序 | 三轮未profile TPOT ms/token | 均值 | Profile step ms |
| --- | --- | --- | --- |
| 关闭，前置 | 25.1842 / 24.7022 / 24.9594 | 24.9486 | 31.0513 |
| 4-AIV | 26.1163 / 25.4743 / 25.4136 | 25.6681 | 32.0075 |
| 关闭，后置 | 27.5155 / 26.8892 / 26.7777 | 27.0608 | 33.5748 |

两次关闭基线漂移2.1122 ms，p4处于其间；既不能把筛选的5.47%表观加速当收益，也不能把相对前置off的2.88%差异当稳定退化。当前结论是未建立可重复的净收益，保持legacy且关闭预取作为基线，不将ba794d7fa候选合入生产分支。实验patch作为非激活归档保留，便于继续验证提交与完成阶段解耦。所有自有服务及双Host池已停止，没有操作NPU4–7。

完整ABA为`/home/bob/kvio-prefetch-ten-g2p702_w/aba-off-a`、`aba-p4`、`aba-off-b`；各有Perfetto `trace_view.json`。分析与复现步骤同步保存在仓库`benchmarks/ubc_fuse/lowcore_20261120/`。本次只更新实验文档及非激活候选patch，不将主工作树此前其他未提交修改一并提交。`git diff --check`通过，runtime patch相对其指定基线的`git apply --check`通过；全仓`bash format.sh ci`仍因缺少pre-commit退出，不能报告为通过。

### submit / wait / finish 与 AICPU 边界

canonical三个kernel均为KERNEL_TYPE_AIV_ONLY。submit执行miss扫描/向量压缩、prefix+页表地址计算、UB构造WQE、MTE写SQ和门铃，亦生成ready中的header/路由；inflight压力下还会内部等待CQ。wait按jetty取CQE、轮询owner/status、回收checkpoint并更新CQ/队列状态。finish仅1个AIV聚合sticky error，成功时不另写ready，失败时将pool置-1/路由清零；安全消费由wait+finish后的done事件保证。KV数据本体由URMA硬件搬运，AIV负责控制与元数据。

当前没有AICPU实现或切换开关。submit的向量压缩/UB/MTE不能原样搬成CPU代码；wait是更适合研究的控制代理，但必须另行验证AICPU对现有CQ/SQ/doorbell的可达性、缓存与内存序，以及Graph跨engine完成依赖。finish本身几微秒、单AIV，单独搬迁可能反被启动/同步成本抵消。不能把158us的wait kernel Duration当成纯网络延迟，里面还有CQ访问/回收、执行期间的调度与资源竞争；kernel开始前排队需另看时间轴gap。现有wait每block只处理一个jetty，可保留16逻辑block在限4-AIV流分波执行；若改成4逻辑block，就必须新增跨16队列的遍历，不能漏回收。


## 2026-11-20：BS16 / MTP3 / 95%命中，8卡并发读取四Host的Gather基准

用户授权本轮使用node05全部8卡。四Host为node04/node03/node05/node07，分别服务NPU0–1/2–3/4–5/6–7；node05为本机回环，其余6卡跨机。每host仅512 MiB持久Host池，两卡使用不重叠192 MiB区间。使用已验证的canonical legacy kernel及同一binding，16 AIV/jetty、window64、CQ interval16、inflight2048，未使用预取、SIMT、SFA或全模型执行。

BS16、MTP3按target一次Gather的16×(1+3)=64行构造，TopK2048，64K上下文，packed KV每行656 B。固定随机payload和indices，每行102 miss、前26行额外1 miss，总6554/131072 miss，实际命中率94.9996948%。每卡每次实际6554 READ、419 CQE、4,299,424 B有效KV；八卡每轮52,432 READ/34,395,392 B。READ是实际WQE数，CQE是checkpoint数，不将两者混用。输入membership固定，重放仍发同样的READ，不因前次已回填而将命中率提高；未模拟MTP索引复用去重。

延迟覆盖submit+wait+finish全部阶段，由ACL Graph内NPU Event计时。single模式40轮、每轮一个Gather，8进程每轮同步放行；sustained模式24轮，每轮重放16次、每图16个Gather，共256次/rank。sustained为批次均摊延迟，不能冒充单调用P95。测量前后逐jetty快照验证error/pending=0、producer==retired、uint32差分READ匹配；每卡回读miss KV字节及完整ready路由均逐元素通过。

| NPU | Host | 单次P50 us | 单次P95 us | 连续重放均摊P50 us |
| --- | --- | --- | --- | --- |
| 0 | node04 | 355.36 | 383.41 | 325.53 |
| 1 | node04 | 309.21 | 372.52 | 325.29 |
| 2 | node03 | 312.04 | 388.31 | 323.84 |
| 3 | node03 | 300.23 | 396.04 | 323.89 |
| 4 | node05 | 424.32 | 508.20 | 432.01 |
| 5 | node05 | 420.12 | 502.14 | 431.88 |
| 6 | node07 | 314.27 | 387.56 | 322.04 |
| 7 | node07 | 324.21 | 388.57 | 321.84 |

吞吐以同轮8进程最早host_start到最晚host_end的共同窗口计数，包含提交/完成通知开销，排除barrier等待；逐轮真实READ累加后除以对应窗口总时长，不相加各rank独立峰值。连续测量322,142,208条READ / 2.660110161 s，得到八卡同步批次有效KV吞吐 **79.4423 GB/s、121.1011 M READ/s**。其中含25%的node05回环payload；同一总窗口下跨机6卡贡献59.5817 GB/s、90.8258 M READ/s。这里是有效KV字节率，不含协议/报文开销，也不是物理链路线速；较快远端卡先完成批次、回环卡随后结束，不能当作8卡永久独立满负载的峰值之和。

node05回环4–5卡本轮慢于其他三对，未通过交换卡/Host映射定位原因，不归因于网络。NPU4在实验前已为81AF8009 UB bus-error Warning，实验后状态相同；未复位，当前操作数据/CQ校验通过，此状态保留为性能结果的限制。测试服务及四个池均已释放。

原始结果：`/home/bob/kvio-gather-bs16-mtp3-hit95-20261120-sw56xlgp/`。仓库归档`benchmarks/ubc_fuse/gather_hit95_20261120/`含八卡原始计数/时间、脚本、二进制与关键源码SHA256；endpoint包含活跃MR信息，不归档。重新实验必须复制到新目录、修改必要的模型/SDK及Host路径，确认8卡空闲后运行run.py；它会新建Host池并在finally停止池。不能直接在原目录重跑，否则旧barrier文件会破坏同步。


## 2026-11-20：四卡并发，每个Host服务一张卡

配置沿用BS16、MTP3、64行、TopK2048、656 B/READ、实际命中率94.9996948%；主Gather16 AIV/jetty、window64、CQinterval16、inflight2048。使用node05 NPU0–3，按顺序对应node04/node03/node05/node07；node05为本机回环。每host512 MiB池，仅一张卡在offset0读。

| NPU | Host | 单次P50 us | 单次P95 us | 连续重放均摊P50 us |
| --- | --- | --- | --- | --- |
| 0 | node04 | 213.194 | 234.100 | 164.562 |
| 1 | node03 | 209.009 | 230.918 | 163.269 |
| 2 | node05 | 265.743 | 298.691 | 227.223 |
| 3 | node07 | 210.800 | 267.450 | 162.805 |

| 模式 | 每轮最慢卡设备P50/P95 us | 共同窗口P50/P95 us | 四卡加权M READ/s | 有效KV GB/s |
| --- | --- | --- | --- | --- |
| single | 267.471/299.279 | 421.408/472.506 | 62.474043 | 40.982972 |
| sustained | 227.223/229.847 | 227.746/230.417 | 115.008746 | 75.445737 |

计时包含submit、wait、finish。single为40轮每轮1次调用；sustained为24轮、每轮每卡256次调用，其P95为批次均摊值。吞吐采用同轮最早host_start到最晚host_end，排除barrier等待、包含host提交和完成通知开销；使用总READ/共同窗口总时长，不相加各卡独立峰值。GB/s为十进制有效KV payload，不是协议线速或物理DRAM总带宽。

每卡每次实际6554 READ、419 CQE、4,299,424 B；四卡每轮26,216 READ、17,197,696 B。原始16jetty SQ/CQ均重算匹配，error/pending=0且producer=retired。每卡回读miss字节和完整ready路由通过。固定membership强制每次重放保持95%命中，不利用前一轮回填提高命中率；这是合成单算子测试，不是全网TPOT。

上一轮八卡持续批次为79.442307 GB/s、121.101078 M READ/s，最慢卡均摊P50为432.221 us；本轮四卡75.445737 GB/s、115.008746 M READ/s，均摊P50为227.223 us。总吞吐约为前者94.97%，最慢卡均摊延迟下降47.43%。两轮NPU集合、Host到卡映射也不同，不将差异唯一归因于Host两卡共享。两轮均有25%本机回环payload；本轮共同窗口的跨机部分约56.584303 GB/s、86.256559 M READ/s。

本轮没有使用NPU4–7，没有复位。四个自有Host池和四个测试进程已停止。原始目录：`/home/bob/kvio-gather-fourcard-hit95-rte4o8sn`。脚本重跑必须使用新目录，避免已有barrier文件；需要现有canonical native库、binding、CANN环境及四台Host的SSH/共享目录。`run.py`确认NPU0–3空闲、启动池、执行测试并在finally停止池；`summarize.py`仅CPU汇总。

仓库完整原始数据和复现脚本：`benchmarks/ubc_fuse/gather_fourcard_hit95_20261120/`。Python语法/JSON解析、逐lane计数和字节/ready校验通过；全仓format.sh ci因缺pre-commit仍不可运行。
