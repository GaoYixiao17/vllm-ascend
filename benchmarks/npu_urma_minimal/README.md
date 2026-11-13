# Minimal cross-host NPU single-sided READ/WRITE

The independent path has passed a 576-byte WRITE and READ from A5 AIV to a
second machine's registered Host DRAM, with exact payload and guard checks.
It does not link or invoke NIDS. The optional 4096-IO batch benchmark measures
the same independent path. It does not validate KVGather integration, Graph
or GLM Decode.

## Components

- `ra_probe.cpp`: CANN TSD/RDMA_V2 initialization, EID selection, token and
  USER_CTL SQ/CQ creation; optional end-to-end invocation.
- `client.cpp`: remote MR/jetty import, 4 KiB or 16 MiB NPU buffer registration, native
  runtime AIVEC loading, device checks, WRITE/READ and byte verification.
- `kernel.cpp`: independent AIV kernels; MTE DataCopy for SQ/CQ and st_dev for
  doorbells, following the installed HCOMM AIV URMA implementation.
- `wire.hpp`, `wire_test.cpp`: fixed one-SGE RMA encoding and CQE decoding,
  with CPU tests for fields, limits and owner wraparound.
- `ra_audit.cpp`: optional observer for public RA calls; used only to inspect
  bootstrap parameters. It is not loaded by the independent client.
- `../ub_kvio_minimal/host_server.c`: passive native URMA Host-memory exporter.
  It never posts a CPU READ/WRITE WR. TCP carries commands and replies only.

## Build without executing NPU kernels

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash build.sh /usr/local/Ascend/cann-9.1.0 /tmp/npu-urma-minimal/build
```

This runs the wire-contract test and builds the Host executable and A5
`dav-c310-vec` kernel. It requires the installed CANN pkg_inc RA/TSD/runtime
headers plus native URMA types. A build alone does not validate hardware.

## Run on the verified pair

NPU client: 116.63.188.7 (192.168.0.60), Docker context kvio-build, container
test, device 0. Host DRAM server: 116.63.178.251 (192.168.0.214).

On the Host server, copy `host_server.c` into a dedicated directory, then:

```bash
umask 077
gcc -O2 -Wall -Wextra -I/usr/include/ub/umdk/urma host_server.c \
    -L/usr/lib64 -lurma -o host_server
./host_server udmac0d1e2 192.168.0.214 29763 endpoint.yaml
```

Wait for READY. Copy the newly generated `endpoint.yaml` into the NPU container
at `/tmp/npu-urma-minimal/endpoint.yaml` while the exporter remains running.
Registrations and jetty IDs belong to that live process; regenerate and copy
metadata on every run. Keep the endpoint file private.

Inside the NPU container:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
timeout 55 /tmp/npu-urma-minimal/build/ra_probe \
    0 udmac0d1e2 18 1 \
    /tmp/npu-urma-minimal/build/kernel.o \
    /tmp/npu-urma-minimal/endpoint.yaml 192.168.0.214 29763 17
```

Arguments are device ordinal, URMA name, HDC service type, network mode,
kernel image, live endpoint file, control IP, port and optional seed offset.
Omit the final five arguments to run only resource creation. The Host exporter
accepts one client and exits on QUIT. Restart it and copy fresh metadata for
another round. No Docker restart or device reset is needed by this workflow.

## Proof and memory boundaries

Each run first executes an ordinary-HBM AIV smoke test, then reads the fresh
CQ from AIV. Only after both pass does it post a WRITE followed by a READ.
Both require CQE status/substatus zero, exact 576-byte payload, unchanged local
4 KiB guards and correct entire 32 MiB remote registration, including guards.
WRITE and READ use different seeds; the optional seed offset changes later
runs. Source initialization and verification use CPU/ACL copies; the tested
cross-host payload movement is submitted by the AIV kernel through SQ and
st_dev. No CPU payload WR API or TCP payload fallback exists in the client.

Explicit NPU payload allocations are 4 KiB in single-IO mode or 16 MiB in
batch mode, plus parameter/result buffers. In this pinned RA configuration,
SQ has 16384 WQEBBs of 64 bytes (4096 depth items times four); each of two CQs has 16384 entries of
64 bytes, in addition to runtime/HCCP resources. These sizes do not measure
whole-process HBM usage. The remote Host registration is 32 MiB.

The default mode serializes two requests per fresh queue. Optional batch mode
uses one AIV and bounded submission windows; see below for measurement scope.
CCU execution, cancellation, and model execution remain unvalidated.
Do not infer hardware capabilities from CPU contract tests.

## Important implementation details

- Start the dedicated HCCP child with the installed TsdProcessOpen declaration
  and --hdcType=18; close only its PID.
- The EID list contains repeated names. The verified device-0 endpoint is the
  first udmac0d1e2 entry (::840:200:10:0:df20:1100); never silently choose the last.
- HCOMM's AIV USER_CTL CQ path supplies no CPU event channel. Use the matching
  QP/token configuration and correct lifetime, not assumed default queue sizes.
- The successful small HBM registration uses flags 0x29c9, including cacheable,
  tokenIdValid and nonPin. Keep memory alive until QP destruction succeeds.
- RMA target object is the remote MR hardware TID (token_id >> 8), not jetty ID.
  The installed driver confirms UDMA_TID_SHIFT=8. Remote EID is encoded in the
  provider's little-endian 128-bit order. Token policy follows the actual MR.
- SQ/CQ are device-side addresses. Do not dereference them on Host or pass them
  to an unverified Host-side memcpy. The AIV implementation uses MTE DataCopy.
- A5 native launch registers RT_DEV_BINARY_MAGIC_ELF_AIVEC explicitly using
  rtDevBinaryRegister/rtFunctionRegister. rtKernelLaunch takes Host argument
  bytes. This differs from aclrtLaunchKernel, which requires a Device argument
  block; confusing these conventions caused an earlier failed check.
- Stop/destroy the QP before unregistering memory or releasing the remote
  exporter. Failed-stop resources are retained for context/process teardown.

## HCOMM references

Installed SDK source used for the AIV data-plane reference:

`/usr/local/Ascend/cann-9.1.0/aarch64-linux/asc/impl/adv_api/detail/hcomm/impl/platform_v310/hcomm_aiv_urma.h`

The public interface is `asc/include/adv_api/hcomm/hcomm.h` (WriteNbi, ReadNbi,
Commit and Drain). Internal headers are reference material, not a stable ABI
or a dependency of this independent implementation.

Pinned HCOMM control-plane reference:
https://github.com/hicann/hcomm/blob/e3a2e775471f78959916e9bb3df311658bb63518/src/legacy/ascend950/unified_platform/external_system/orion_adapter_hccp.cc

Pinned AIV resource-context reference:
https://github.com/hicann/hcomm/blob/e3a2e775471f78959916e9bb3df311658bb63518/src/legacy/ascend950/unified_platform/resource/connection/dev_ub_connection.cc

Upstream source is not assumed binary-identical to the installed SDK. The
actual configuration and execution were checked on the stated A5 environment.

## 4096 IO 批量测试

在原有客户端参数后追加 `BATCH_WINDOW REPEATS`，例如：

```bash
# B 端每次重新启动 host_server，复制本次新生成的 endpoint.yaml 后执行。
# 在 A 端 test 容器内运行；构建方式同上。
source /usr/local/Ascend/ascend-toolkit/set_env.sh
timeout 300 /tmp/npu-urma-batch-20261112/build/ra_probe \
  0 udmac0d1e2 18 1 \
  /tmp/npu-urma-batch-20261112/build/kernel.o \
  /tmp/npu-urma-batch-20261112/endpoint.yaml \
  192.168.0.214 29763 300 4096 30
```

批量模式每次 kernel 处理 4096 个独立 576B READ 或 WRITE，共 2.25 MiB
有效数据。远端地址间隔 4 KiB，从注册区 +4096 开始；本地地址间隔也为
4 KiB，载荷从每页 +64 开始，本地注册 16 MiB，远端注册 32 MiB。
默认单 AIV 依次生成 WQE，每 `BATCH_WINDOW` 个请求发布一次 SQ doorbell，
然后消费该窗口全部 CQE；窗口支持 1 至 4096。追加 `AIV_COUNT` 参数可分片并行，
详见后文。

当前固定 RA 配置的 `sqDepth=4096` 是深度项数；参考 HCOMM
`DevUbConnection::SetWqInfo` / `SetSqContextInfo`，每项分配 4 个 64B
WQEBB，实际 SQ 容量为 16384 WQEBB。地址回绕及 owner 使用该容量。
这不是通用的所有硬件/配置规则，变更 RA 配置后必须重新核对。
CQ 为 16384 个 64B CQE。连续迭代保持绝对序号，覆盖 SQ/CQ 多次回绕，
且在足够迭代次数下覆盖完成索引更新接口的 16 位边界。

每个方向预热 3 次，然后正式采样 `REPEATS` 次。每次迭代更换 seed，
计时前重新初始化本地和远端数据，计时后验证本地完整注册区，以及远端
完整 32 MiB 注册区的载荷及保护区。任何完成错误、数据错误或保护区错误
均退出，不能将该进程日志纳入性能汇总。

`host_us` 从 `rtKernelLaunch` 前到 `aclrtSynchronizeStream` 返回后，
包括 kernel launch、WQE 构造、SQ doorbell、数据传输和逐项 CQ 处理；
不包括参数 H2D、结果 D2H、数据初始化/校验、TCP 控制和资源创建。
计时区域没有日志输出。`ticks` 是 `GetSystemCycle()` 差值，保留原始计数，
不在未核实计数频率时换算为时间。

汇总脚本使用线性插值计算 P95，并输出正式样本 CSV、汇总 CSV/JSON：

```bash
python benchmarks/npu_urma_minimal/summarize_batch.py \
  /path/to/final-w*.log --output /path/to/results
```

吞吐仅统计 576B 有效载荷：`4096 / p50_us` MIOPS，
`4096 * 576 / p50_us / 1000` GB/s（十进制）。结果代表指定 AIV 数量
参考实现的整体批量通路，不代表 UB 链路带宽上限或 KVGather/模型性能。


## 多 AIV 分片 READ/WRITE

在 `BATCH_WINDOW REPEATS` 后追加 `AIV_COUNT`，支持 1/2/4/8/16/32/64，且不超过运行时查询到的可用 Vector Core 数。
例如尾部参数 `300 4096 30 16` 表示 seed offset=300、最大窗口=4096、
每方向采样 30 次、16 个 AIV block。总 IO 数仍固定 4096，每个 AIV
负责连续的 `4096 / AIV_COUNT` 个 IO；每个 block 有独立 QP/SQ、收发 CQ
和 128B 对齐结果区。本地/远端载荷分片不重叠；共享同一有效 MR 和远端
目标段，不共享 SQ 生产者、CQ 消费者或 doorbell。每个分片实际窗口取
`min(BATCH_WINDOW, 4096 / AIV_COUNT)`。

一次 `rtKernelLaunch` 使用 `blockDim=AIV_COUNT`。计时直到全部 AIV
block 完成；Host 检查每个 block 的完整结果，更新各自 CI，并校验完整
本地/远端注册区。输出 `LANE` 是各 block 诊断，`BATCH` 是全部 4096 IO
的统一计时。`ticks` 在多 AIV 模式下保存所有 block 自身耗时的最大值，
不能当作公共时间轴上的严格 kernel 时长。

原有 16MiB NPU 载荷区不随 AIV 数量增长；每增加一个 AIV 会增加一套 SQ
和两个 CQ，因此还有额外队列/运行时内存。32 AIV 时采用每方向至少 70 次正式
迭代；64 AIV 时采用每方向 140 次正式迭代，加上 3 次预热，确保每个队列
跨两个方向累计超过 16384 个请求并实际回绕。
总请求量始终按全部 AIV 合计计算，不能将每个 lane 的吞吐相加后再重复
乘以 AIV 数量。

当前 SDK 有 `AscendC::ccu::Read/Write`、`HcommMemExport/Import` 和
`HcommChannelCreate` 声明，也有 `COMM_MEM_TYPE_HOST` 枚举。声明和链接
不能证明当前 Host exporter 可直接用于 CCU：本实验导出的是原生 URMA
segment/QP key，CCU 需要匹配 HCOMM 的内存描述及通道建立契约。尚未运行
CCU 到这台远端 Host Memory 的正确性或性能实验；不得把多 AIV 的结果
标成 CCU 结果。


### 64 AIV 与 32 AIV 交叉复测

64 AIV 时，每个 AIV 处理 64 个 576B IO，总计仍为 4096 IO。程序调用
`aclrtGetDeviceInfo(..., ACL_DEV_ATTR_VECTOR_CORE_NUM, ...)` 检查当前设备
可用 Vector Core 数，拒绝超出设备容量的请求。

复测采用 32→64→64→32 的运行顺序，每次重新建立独立 QP/MR，
每方向 3 次预热、140 次正式样本。64 AIV 的每个队列累计
`2 * (140 + 3) * 64 = 18304` 次 IO，覆盖 16384 槽 SQ/CQ 回绕。
32 AIV 的每个队列对应 36608 次 IO。不要将只运行几轮的小样本结果
当作已经完成回绕验证。

本轮使用的容器构建目录为 `/tmp/npu-urma-aiv64-20261112/build`。
客户端完整参数末尾为 `300 4096 140 64`（64 AIV），或
`300 4096 140 32`（同版本的 32 AIV 基线）；每轮需启动新的 Host
exporter 并复制当前有效 endpoint 描述，流程同前文。
