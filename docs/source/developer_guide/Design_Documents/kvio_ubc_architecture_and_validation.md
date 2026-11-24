# KVIO 卸载架构与 UBC 验证记录

记录日期：2026 年 11 月 15 日。代码基线：`kvio-ubc` 分支的
`0d3f49885de7986fdff99fe5db96be85a720c49f`。

历史 KV 保存在远端 Host DRAM，NPU HBM 保存热点 KV、计算工作区及未完成尾块。
设备侧 Lookup 生成缺失数据的搬运描述符，原生 UBC/URMA 执行 GET/PUT。
本轮重新编译并验证了传输、模型 Gather 和尾块写回路径；完整模型 Decode、真实 MTP 接受流程和性能验收仍未完成。

## 架构和模块职责

```text
模型 DSA TopK
    │
    ▼
NPU Lookup ── 命中 ───────────────────┐
    │ 缺失                           │
    ▼                                ▼
设备描述符 → UBC GET → HBM 缓存 → ready plan → Attention
                           ▲                    │
                           │                    ▼
远端 Host DRAM ← UBC PUT ← 完整 dirty 块 ← HBM 尾块及接受状态
```

下列代码均位于 `vllm_ascend/distributed/kv_transfer/sparse_kv_offload/`，原生实现位于 `csrc/kvio_urma/`。

| 层次 | 实现 | 职责 |
| --- | --- | --- |
| 模型管理 | `sparse_kv_offload_manager.py` | 管理层注册、HBM 预算、请求池、Lookup 状态、尾块和写回时序 |
| 存储策略 | `model_storage.py`、`urma_backend.py` | 需求 Gather、历史尾块恢复、初始 KV 上传和完整块写回 |
| 统一搬运 | `model_transfer.py`、`kvio_descriptors.py` | 将逻辑字节范围转换成运行时描述符，控制提交和 Graph 生命周期 |
| 运行时适配 | `asu_runtime.py`、`ubc_runtime.py` | 共用注册、约束和完成状态契约，分别适配 UMC 与原生 UBC |
| 原生传输 | `kvio_urma.py`、Torch companion、`runtime.cpp`、`kernel.cpp` | 注册内存、维护 RA/QP/CQ 和队列状态，由 AIV 执行单边 GET/PUT |

`native_storage.py` 是兼容导入入口，实际模型策略已统一到 `UrmaModelStorage`。
MemFabric 映射后端仍保留。UBC 和 UMC 共用模型策略及描述符提交契约，实际传输实现各自独立；本轮硬件验证使用 UBC。UMC Graph 当前明确不支持，不能从 UBC Graph 结果推断其可用。

## 数据布局和读写流程

### 逻辑地址和注册内存

模型按 layer、plane 和 block 描述 KV。逻辑地址空间紧密排列，与传输提供者解耦。
UBC 将逻辑 slot 转换为远端紧凑段偏移，UMC 适配器消费其对应的 slot 描述符。
支持分离的 K/V 或 K/RoPE plane，以及 packed byte KV 布局；本轮基础传输测试的两 plane 宽度为 576 和 64 字节。

逻辑区域不要求各自注册一个物理 MR。模型 backing buffer 打包注册，逻辑区域通过偏移定位。
本轮 79 层测试包含 159 个逻辑区域，仅注册 2 个物理 MR；该测试采用缩小容量的测试数据，不代表完整模型显存规模。

### 需求 Gather

1. DSA TopK 与 NPU Lookup 判断 HBM 命中和缺失，生成设备侧计划。
2. `UrmaModelStorage` 和 `ModelTransfer` 将缺失项转换成 GET 描述符。
3. UBC 在设备侧消费动态 IO 数量、地址和长度，将远端 KV 搬入注册的 HBM 区域。
4. 搬运完成后发布可消费的 ready plan，Attention 使用本地 KV。

搬运 payload 不经 Python/CPU 中转。初始化和内存注册在热路径之外完成；正常提交不逐次注册内存或把设备 IO 数量取回 CPU。
初始 KV 上传及局部更新通过 staging 和 PUT 路径完成，历史尾块通过描述符 GET 恢复。

### 尾块和 MTP 写回

新增 KV 先写入本地尾块，通过 tag、valid、dirty 和请求归属状态跟踪有效范围。
接受 token 数决定哪些数据已确认；满足条件的完整 dirty 块才生成 PUT。
传输完成且代次检查通过后清理 dirty 状态，避免将未接受的推测 token 发布到远端。

本轮测试覆盖历史尾块 GET 和接受数量变化下的块 PUT。
接受数量由测试夹具提供，因此不能据此认定真实模型的 MTP 草稿生成、接受率或端到端正确性已通过。

## 流顺序和资源生命周期

当前 Python 通过 `ubc_kv_ops` 和 `ubc_kvio_ext` 调用 `torch.ops.kvio_ubc`。
Torch companion 使用 `OpCommand` 接入当前 NPU 流，无 Python ctypes 传输回退。
模型路径使用调用方流；张量生命周期、提交事件和消费者等待共同保证输入与搬运的顺序。
UBC completion 的依赖绑定所属流，不能作为任意跨流 handoff 使用。

Eager 与 NPU Graph 使用同一描述符路径。初始化、绑定和工作区分配在捕获前完成，重放时允许设备侧 IO 数量变化及零 IO。
模型路径使用共享描述符实现；独立原语的 fused Gather 配置不改变该模型路径。

每个模型 worker 持有持久传输 context、队列和注册资源。
若借用 HCCL 的 RA/HDC 服务，关闭时不销毁该服务；自行创建的服务由自身管理。
超时或未知在途 DMA 会使后续操作失败，不能把 kernel 结束当作 NIC 已停止访问内存。
关闭失败会保留 context 和注册区域，供显式重试，不重置调用方设备。

当前 UBC 访问专用远端内存段。model/namespace 是框架元数据，不提供传输层隔离；调用方必须确保独占段或 arena 范围互不重叠。
ASU 描述符契约验证不等于已实现真实 ASU 对象服务。

## 本轮构建和验证环境

- 节点：node05；Ascend950DT，CANN 9.1 系列，Python 3.12，Torch/Torch NPU 2.10。
- 容器：`kvio-test`；镜像：`kvio:1115`。
- 挂载：`/home/bob` 可写、`/mnt/sfs_turbo/models` 只读，并绑定设备及驱动目录。
- 原生 UBC library、AIV kernel 和 Torch companion wheel 从上述代码基线重新构建。
- Lookup 通用自定义算子使用先前匹配的编译依赖；本轮没有重新构建整个 vLLM Ascend 算子集合。
  容器原有 binding 的 `dsa_lookup_prepare_plan` 参数数量与当前调用不匹配，不能直接用于此项测试。
- 成功的硬件测试使用物理卡 6，映射为逻辑卡 0，URMA endpoint 为 `udmac0d0e2`。
- 使用专用 32 MiB 远端测试池，测试结束后已核验归属并清理。
- PyTorch allocator fraction 限制为 `0.001`；此值不限制驱动、context 等进程总显存。

所有临时脚本、日志、缓存、依赖和编译产物均在仓库外：
`/home/bob/kvio-build-20261115/validation-20261115-204648/`。
该本地证据路径不随 Git 同步，仓库只保存代码和本记录。

## 验证结果

| 项目 | 结果 | 验证范围 |
| --- | --- | --- |
| Python 相关单元测试 | 1349 passed | 40 个目标测试文件；不是仓库全部测试 |
| C++ CPU 合约 | 6 项通过 | 注册、描述符及端点/传输布局等构建合约 |
| Ruff | 通过 | 本轮修改的 5 个测试文件，检查和格式均通过 |
| 基础 UBC 传输 | 24 项通过 | 3 个 seed；Eager/Graph PUT、动态 GET、零 IO、离散 GET 和越界保护 |
| 多层注册与 Graph | 通过 | 79 层、159 逻辑区域、2 物理 MR；动态 IO 序列为 0、1、6、0、6 |
| 双层 Lookup/Gather | 109 条通过记录 | 9 条基础记录及 100 次 Graph 复用，检查 payload 和描述符计数 |
| 历史尾块及写回 | 14 项通过 | Eager/Graph 历史尾块 GET、dirty 状态和接受数量控制 PUT |

尾块低显存测试在 GET Graph 完成后释放其 Graph 内存池，再捕获 PUT Graph。
因此该项证明分别捕获和重放的正确性，未覆盖两个 Graph 内存池同时存活时的资源需求。
上述硬件检查证明缩小测试夹具上的实际 UBC 数据搬运与策略行为，不构成完整模型数值或性能结论。

主要本地证据包括：`cpu-full.xml`、`build.log`、`lint.log`、`transport-npu-result.json`、
`registration-result.json`、`group-stress-result.json`、`tail-result.json` 和 `validation-summary.json`。

构建产物 SHA256：

```text
libkvio_urma.so
b9abcccd93ad0a01237fb7bb84c719de53c1026102d877313146cf6a0ffe30df
kernel.o
0a1f119320351344c9298b99ed874ece1e8f7f280c2270678156f15206da79b7
kvio_ubc-0.1.0-cp312-cp312-linux_aarch64.whl
e879a4a4fa8c9e51d85b7fb24a93066a7861564195912b5a3549884503a396f1
```

## 构建与复现入口

构建前需提供匹配的 Ascend 工具链、Torch/Torch NPU、可用物理卡、原生 endpoint 配置和独占远端测试池。
不要复用其他模型任务的远端数据段。

在仓库根目录可通过下列入口构建，输出目录设在仓库外：

```bash
bash csrc/kvio_urma/build.sh "$ASCEND_HOME_PATH" "$OUT/native"
python -m pip wheel --no-deps --no-build-isolation \
  ./csrc/kvio_urma/torch_extension -w "$OUT/wheels"
```

`OUT` 应指向外部实验目录。构建 Python wheel 时也应使用外部源码副本，防止 setuptools 中间产物进入同步仓库。

`build_env.sh`（与 build.sh 同目录）是带环境探测的分层包装：`--tier cpu` 可在任何装有 g++ 的
Linux 上仅运行 CPU 合约测试（无需 CANN）；native 层自动发现 CANN 根目录并校验
aarch64/bisheng/URMA devel 前置条件；`--with-wheel`/`--with-server` 顺带产出 torch 扩展
wheel 和 smoke 测试 host_server 二进制。

基础传输、Lookup/Gather 和尾块验证入口分别为：

- `benchmarks/npu_urma_minimal/validate_asu_over_ubc.py`
- `benchmarks/npu_urma_minimal/validate_native_optimizations.py`
- `benchmarks/npu_urma_minimal/validate_common_model_tail.py`

本轮 79 层注册、100 次重放及低显存 Graph 分阶段释放使用外部测试包装脚本，具体参数与结果保存在上述本地证据目录。
原生传输使用条件和生命周期说明见 [UBC README](../../../../csrc/kvio_urma/README.md)。

## 本轮测试代码修正

同步提交的 5 个单元测试文件适配当前已存在的实现：

- 缺失配置错误使用统一 runtime 配置语义。
- Gather 和写回顺序断言使用调用方流，并保留异常完成依赖检查。
- 生命周期 mock 使用 context 和 companion API，覆盖关闭失败后保留注册区域及重试。
- 逻辑缓存测试设置正确模块名，使相对导入成立。

本轮未修改生产卸载逻辑。完整相关回归通过后，对生命周期测试的最终格式调整另行执行了 4 项测试，全部通过。

## 未完成工作和后续顺序

1. 排查物理卡 5 的 `RaInit` 返回码 `128000`。此前多次失败，绑定宿主 `/dev` 后仍失败；卡 6 成功不能证明所有卡可用。
2. 取得足够 HBM 后完成完整模型 Eager Decode 和对齐参考的输出比较，再验证模型 Graph。
3. 验证真实 MTP 草稿、接受结果、跨步尾块及远端写回；本轮合成接受数量测试不能替代该验收。
4. 验证完整预取路径及其流依赖；本轮以需求 Gather 为主。
5. 补齐网络断开、未知延迟 DMA 等硬件故障和恢复测试，以及多卡长期运行验收。
6. 在正确性通过后测量实际 HBM 节省、搬运带宽、时延和模型吞吐，形成性能结论。
7. 若需要对象服务语义，单独完成真实 ASU/UMC 集成及隔离验证；当前 UBC 原生段测试不替代该工作。

## UB-G（RTP）路径改造（2026-11-23，未真机验证）

UB-G 不是独立的 profile：与 UB-C 同为 `Ubc` profile、`NETWORK_OFFLINE`、`Rm` 连接模式，
唯一分水岭是传输点类型从 CTP 改为 RTP（跨交换机链路层不保证无损，需要端到端重传）。
本轮把 `csrc/kvio_urma/` 原生传输从 CTP-only 改造为按端点声明/环境变量选择 CTP 或 RTP：

- `endpoint.hpp`：端点文件新增 `transport: UB_RTP`（或 `tp_type: 0`/`peer_tp_handle`）声明，
  多处声明必须一致；`UMC_JETTY_TP=ctp|rtp` 可覆盖但不能与显式声明矛盾（UB-G 不会隐式归一化，
  profile 仍是 Ubc，漏配会静默退回 CTP 并跨交换机挂死）；JFS priority 槽位按传输类型查表选择；
  新增 `peer_tp_handle` 解析。
- `runtime.cpp`：RTP import 一律走 `JETTY_IMPORT_MODE_EXP` 扩展路径（CANN 9.1 兼容层把普通
  import 转发为空 TP 配置的 `_ex` ioctl 被内核拒绝）；本地 TP 句柄经 `RaCtxGetTpInfoList`
  以 RTP 标志查询，local_eid 用创建后 jetty QpKey 里的 EID（非 context EID），默认选列表
  最后一项避开残留 TP，`UMC_TP_INDEX` 可指定；import 后校验 `tpn` 非零（tpn=0 意味着 TP
  未激活，后续 CQE 全被丢弃、表现为 0x3002）；PSN 双端固定 0；不在用户态设置 TP 重传参数
  （固件/内核拒绝，128100/EINVAL 为常态告警，内核默认值生效）。
- `benchmarks/ub_kvio_minimal/host_server.c`：server 侧对称支持——`UMC_JETTY_TP=rtp` +
  `UMC_PEER_EID` 启动时把 server→client 的 TP 句柄写入 endpoint 文件；控制面新增 `TP` 命令；
  IMPORT 命令在 RTP 下要求带 client TP 句柄并走 `urma_import_jetty_ex`。
- `benchmarks/ub_kvio_minimal/npu_client.py`：新增 `--jetty-tp` 透传 `UMC_JETTY_TP`。
- WQE/SQE 线格式与传输类型无关，`kernel.cpp`/`wire.hpp` 不变；token_id>>8、EID swap 等既有
  约定保持。

### 控制面 RaSocket 化（2026-11-24，未真机验证）

部署侧事实：该 fabric 上机器只以 URMA EID 互相可达（完整 IPv6 形态文本，低 32 位内嵌 IPv4，
如 `0000:0000:0048:0a80:0010:0000:0a64:0a0a` → 10.100.10.10），且该 IPv4 属于**昇腾设备自身
的网络命名空间**，宿主 TCP 无法路由——原 host TCP 控制面在此环境必然建联失败。改造：

- host_server 运行时按三层 provider 解析 RaSocket API：`libra.so`（CANN 发布的 RA 库，
  HCCL 与 shmem 生产路径所 dlopen，NPU 侧经 CANN 环境持有）或 `libhccp.so`（hcomm 构建，
  同一 ABI）；两者皆无时回落 **HAL 直连后端**——libra/libhccp 本身只是 HDC RPC 的薄封装，
  其入口（`drvHdcClientCreate`/`halHdcSend` 等 12 个符号）全部位于 `libascend_hal.so`，
  而后者是**驱动组件**，任何装有昇腾驱动的宿主都有（server 侧"有驱动、无 CANN"的实况），
  后端自行组装 `MsgHead`+opcode 报文与 AICPU rdma socket 服务对话，即生产 server
  "自封装内核接口、不走 hccp"的做法。以 `RaSocketInit(NETWORK_OFFLINE, rdev)` +
  `RaSocketListenStart`/`RaGetSockets` 建立 HCCP RaSocket 控制面（调用经 HDC 邮箱代理进
  设备命名空间，与 UMC `oob_mode=ra_socket` 同通道）；符号按 v1 驼峰（`RaSocketInit`）与
  v2 小写（`ra_socket_init`）双名解析；C ABI 镜像结构体带 `_Static_assert` 尺寸校验
  （含 HDC wire 结构：MsgHead 72B、listen/sockinfo/send 等 per-op union，逐字段对齐
  hcomm `ra_rs_comm.h`/`ra_hdc_socket.h`，union 级 phyId 恒 0 以字节对齐 hccp）。
  `UMC_OOB_MODE=tcp` 保留宿主 TCP 回退（IP 可达实验室）；`UMC_PHY_ID`（默认 0）指定
  EID 所属昇腾设备序号，与 client `ub_init` 的 `phy_id` 对应；连接 tag 双端固定
  `kvio-smoke`；HAL 后端 `UMC_HDC_TYPE=6|18`（默认 6，即 shmem 所用
  HDC_SERVICE_TYPE_RDMA；18 为多进程 V2，需 `halQueryDevpid`+`halHdcSessionConnectEx`，
  弱符号按需解析）。provider 探测顺序（launcher、server 二进制、client 三方一致）：
  `UMC_HCCP_LIB` 显式覆盖（失败即硬错，可指 libra 或 libhccp）→ 包内 lib/ 目录 →
  ldconfig 缓存 → `/usr/local/Ascend/driver` 有限深度扫描（libra 优先于 libhccp，再
  libascend_hal）；launcher 在 exec 前检索并把命中目录追加进 `LD_LIBRARY_PATH`
  （包内 lib/ 仍优先），编译机与运行机分离、或打包机无昇腾驱动时由运行机的驱动树兜底
  （运行机因 URMA/HDC 必然装有驱动；HAL 后端亦不打包 libascend_hal——驱动组件必须与
  运行机内核驱动匹配，只在运行机上解析）。启动横幅 `backend=hal-rpc|ra-lib` 标明
  实际后端。关闭路径补 `RaSocketListenStop`（符号存在时调用），避免设备侧
  监听残留导致下次启动 EADDRINUSE。
- HAL 后端协议镜像要点（源：hcomm `rdma_agent` 客户端）：HDC 会话 =
  `drvDeviceGetIndexByPhyId` → `drvHdcClientCreate(2, hdcType, 0)` →
  `drvHdcSessionConnect(peerNode=0, logicId)` → `drvHdcSetSessionReference` →
  SET_PID(1004，pid 取 `drvGetProcessSign` 的 tgid/sign)；每条 RPC =
  AllocMsg→AddMsgBuffer→`halHdcSend(flag=2,120000ms)`→ReuseMsg→
  `halHdcRecv(65536,2,120000ms)`→GetMsgBuffer→FreeMsg，响应覆写请求缓冲；
  MsgHead.ret 为设备侧 errno（负值直通，短包时按 -EACCES→-EAGAIN、
  -EPROTONOSUPPORT、-EPERM 特判，DRV_ERROR_WAIT_TIMEOUT=16 置会话损坏粘滞位）；
  LISTEN 前 GET_INTERFACE_VERSION(24) 协商，version≥2 才置 num bit31（USE_PORT，
  否则设备改用默认端口）；SEND/RECV 以 SOCKET_SEND_MAXLEN=2048 分块，wire 恒整
  union 大小（2064/16+size），realSize 负值即 errno；GET_SOCKET tx 恒全 0 fd、
  rx.num 为计数（错误走 MsgHead.ret）；错误码按 ConverReturnCode 表
  （SOCKET_OP=2、HCCP=28）映射，EAGAIN→128201 供上层轮询。
- npu_client.py 以 ctypes 镜像同一 ABI，`--oob-mode ra_socket|tcp`（默认 ra_socket，
  亦读 `UMC_OOB_MODE`）；EID 文本直接作为 `--local-ip`/`--server-ip`，控制面与 UMC 数据面
  bootstrap（static_config）互不影响。client 侧不变：CANN 的 libra 经环境
  LD_LIBRARY_PATH 命中（用户确认 client 算子侧需要 libra）。
- package_server.sh 显式打包 dlopen 的 libra/libhccp 及其依赖闭包（ldd 不可见，命中才
  打包；两者皆无则提示运行机 HAL 兜底）；build_env.sh server 编译补 `-ldl`。
- RaSocket 语义勘定：设备侧 `RsSocketListenStart` 在设备 OS 里做真实 socket/bind/listen，
  重试错误码经 `CONVER_ERROR_CODE` 映射（`SOCK_EAGAIN=128201`，已按宏展开式核算），白名单
  默认关闭；server 侧 `RaGetSockets(role=0)` 依 rdev local_ip + tag 匹配。

依据：NIDS UB-G 路径改动记录与建联/数据路径易错点清单（2026-11-23）。**本节改动仅完成代码
级实现与 CPU 合约测试更新，未做真机验证**：RTP import、TP 激活、跨交换机数据搬运及 0x3002
相关排查都待 A5 跨交换机环境实测。已知未决项与 UMC 运行时相同：用户态无法设置 RTP 重传参数，
若内核默认值不重传则需驱动/固件侧解决。
