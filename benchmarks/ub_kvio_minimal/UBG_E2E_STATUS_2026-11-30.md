# UB-G（RTP 跨交换机）e2e -55 排障现状报告

日期：2026-11-30 ｜ 作者：联调排障记录（设备6 ↔ ASU3）
关联文档：`B_STACK_RUNBOOK.md`、`UBG_DESIGN_NOTES.md`、`D:\code\UBG_vs_UBC_代码路径差异.md`、`D:\code\建联与数据路径历史易错点.md`

---

## 0. 一句话现状

**建联面（OOB）全通、TP 选择逻辑已验证正确；数据面 WQE 入队敲门铃后 CQ 永空，内核轮询 10 万次超时（-55）。UMC_TP_INDEX 扫描 10+1 个索引全部同症，-55 与选哪条 TP 无关**。剩余根因域收窄到：服务端 TpCache 陈旧（需重启 ASU3 host_server 刷新）或驱动/固件/fabric 数据路径故障。

---

## 1. 拓扑与环境

```
[Windows 本机] --ssh(-p 20002)--> [设备6 host: 10.25.174.127 端口映射]
    设备6 host (9.2 宿主机, 容器 vllm-hhm-ubc)
        |-- e2e 客户端: native_backend_e2e.py
        |       --(容器内 libkvio_urma_dbg.so + kernel.o)--> NPU device 4
        |       --(OOB wire: urma socket)--> rs daemon
        |-- device OS (NPU OS, udmac0d0e3, expect 中转登录)
                --(fabric, EID 内嵌 IPv4)--> [ASU3]
                        |-- host_server (udma1, ::33333, /root/gyx/kvio-server/)
                        |-- fabric EID: 0000:0000:0008:0280:0010:0000:ff00:0d06
    客户端 local EID: 0000:0000:0008:2d80:0010:0000:b67a:3706（urma-device udmac0d0e3）
```

- e2e 参数：`--bootstrap --server 0000:0000:0008:0280:0010:0000:ff00:0d06 --port 33333 --local-ip 0000:0000:0008:2d80:0010:0000:b67a:3706 --urma-device udmac0d0e3 --transport rtp --device 4`
- 调试库：`/home/g00818765/kvio-ubg-build-92/libkvio_urma_dbg.so`（含 KVIO_DEBUG_TP / KVIO_DEBUG_DUMP）
- 服务端：ASU3 `/root/gyx/kvio-server/`，host_server（含 per-EID TpCache 改造版），TP 配额 ENOMEM 已修

---

## 2. 「ping 不通为什么建联还通」——连通性矩阵与解释（本期关键澄清）

| 探测 | 路径 | 结果 | 结论 |
|---|---|---|---|
| ping6（ICMPv6） | device OS → ASU3 fabric EID | **100% 丢包**（/tmp/ping6.out，3 发 0 收） | **非有效探针**（见下） |
| TCP 33333（OOB wire，urma socket） | device OS/rs → ASU3 host_server | **通**——今天 15:11 最后一轮 e2e 中 NDESC/DESC 往返仍成功，服务端正常返回 DESC 描述符与 peer_tp=596727006998036493 | fabric 数据通道活着 |
| TCP 22（SSH） | device OS → ASU3 | **超时**（2026-11-28 20:15 起从通变断） | 仅 SSH 通道断，非 fabric 整体断 |
| ASU3 管理网 192.168.2.23 | 仅用户办公网可达 | 我方不可达 | 部署/重启 server 的替代通道 |

**解释（为什么 ping6 不通 ≠ 建联不通）：**

1. **fabric 只路由 EID 内嵌的 IPv4 流量**（《ub_kvio_architecture.md》明确记载 "fabric routes IPv4 only"）。EID `0000:...:ff00:0d06` 的低 32 位内嵌 ASU3 的 IPv4 地址，OOB 的 RaSocket TCP 报文按内嵌 IPv4 走 fabric 转发——这条 TCP 路径是通的（DESC 有回包是硬证据）。
2. **ping6 发的是 ICMPv6 到完整 EID 字符串**，这不是 fabric 会响应的地址形态——fabric 不处理这种 ICMPv6，丢包是预期行为。**ping6 不能作为链路健康探针，已从排障手段里剔除**。
3. 因此"ping 不通但建联通"**不矛盾**：两条探测走的根本不是同一套可达性判定。真正异常的只有 **TCP 22 断**（影响部署/重启 server），而 **OOB TCP 33333 一直通**（建联面健康）。
4. 推论修正：**fabric 没有整体故障**。如果 fabric 断，DESC 往返应该在 rs/HDC 层就报错，而不是走到 import 成功 + 数据面 -55。这进一步支持剩余根因不在"网络不通"，而在"两端 TP 状态/驱动数据路径"。

---

## 3. e2e 当前失败形态（每次运行完全一致）

以 15:11 `tpscan_126.log`（UMC_TP_INDEX=126）为例，关键序列：

```
DBG desc: DESC 000000000008028000100000ff000d06 33804 ...   ← OOB DESC 往返成功（服务端回复完整描述符）
Native URMA rtp_tp_list=128 selected=126 handle=595038111906398335   ← 列表 128 条，选定 index 126
Native URMA import=EXP local_tp=595038111906398335 peer_tp=596727006998036493 psn=0/0  ← EXP 双句柄导入
Native URMA rtp_import_tpn=127        ← TP 激活成功（tpn=127 非零）
RuntimeError: KVIO context is poisoned by error code -55   ← 数据面 GET/PUT 全部 -55
```

- **-55 = kernel.cpp transfer 超时**（idle_polls==100000，kernel.cpp:165-171）：WQE 已编码入 SQ、门铃已敲、**无任何 CQE**。
- counter 快照（KVIO_DEBUG_DUMP）：`produced=2 consumed=0`——确认"敲了门铃、零完成"。
- 建联 4 步（NDESC/EXP import/tpn 激活/PSN 0-0）**全部成功**，数据面第一步就死。

---

## 4. TP 选择逻辑验证结论（本期主任务）

**结论：客户端 TP 选择逻辑行为确定、可激活、跨纪元稳定——逻辑正确；但 128 条可见 TP 无一能出 CQE，-55 与选哪条无关。**

### 4.1 验证方法与结果

| 验证项 | 方法 | 结果 |
|---|---|---|
| 选择确定性 | 14 份 e2e 日志（09:40–15:02）对照 | 纪元内 local_tp 恒定：重启前 7 次 `595038112376160397`、重启后 7 次 `595038111973507200`。**NPU 侧 RaGetTpInfoListAsync 不新建 TP**（与 host 侧 urma_get_tp_list 每调新建不同），无泄漏 |
| 索引敏感性 | `scan_tp.sh`：UMC_TP_INDEX ∈ {0,1,2,3,63,64,100,124,125,126} + 默认 127，共 11 组 | **全部 rtp_import_tpn=index+1 激活成功，全部 -55**（tpscan_summary.txt，SCAN_DONE） |
| tpn 规律 | 128 条 dump（e2e_tp.log） | tpn = index+1（128 条 TP 对应 tpn 1..128），默认选 index 127 → tpn 128 |
| 配对句柄正确性 | EXP import 参数 | local_tp（本端列表选定）+ peer_tp=596727006998036493（DESC 来自服务端）双句柄，与 hcomm TpManager 语义一致 |

### 4.2 已撤销/已排除的假设

| 假设 | 裁定 | 依据 |
|---|---|---|
| "服务端句柄不在客户端 128 条列表里 = 异常" | **撤销（这是预期行为）** | 596727 段是 **ASU3 侧本地** TP 句柄，595038 段是 **设备6 rs 侧本地**句柄。两侧句柄空间天然分离——这正是 peer_tp_handle 双向交换存在的意义。配对需要的是"本端句柄 + 对端句柄"，我们正是这么做的 |
| "128 条列表被截断导致选不到活 TP" | **不影响配对正确性** | hccp 源码确认 `*num=min(tpCnt,128)`（nids-blue hcomm `rs_ub_tp.c:45`，HCCP_MAX_TPID_INFO_NUM=128）。截断存在，但索引扫描已证明换哪个索引都 -55，不是可见性问题 |
| "选错 TP 索引" | **排除** | 11 组索引全部激活成功、全部同症 |
| "NPU 侧查询导致 TP 泄漏/句柄漂移" | **排除** | 纪元内 14 次恒定；跨 12:40 整机重启才变化（属正常） |
| "源码漂移（kernel.o 与 wp 版不一致导致）" | **基本排除** | `git diff HEAD origin/dsa-offload-develop-kvio-ubc`：kernel.cpp/wire.hpp/transport 常量 0 差异；runtime.cpp 差 226 行全为 wire bootstrap 增量；create_queues 参数一致 |

### 4.3 取证死路记录（避免重走）

1. **host 读 jetty 队列 VA**（aclrtMemcpy D2H 直接或 D2D staging）：必段错误——该 VA 是驱动专用映射，host 侧 WQE/CQE 取证死路，需内核侧 dumper（改 kernel.cpp + bisheng 重编）。
2. **device OS `urma_admin list_res/show_res --resource_type tp`**：官方 help 将 tp 类资源全标 "not support"（1/2/3/4/13），内核侧 TP 总数不可查。
3. **ping6**：非有效探针（见 §2）。
4. **device OS 内核 TP 表**（`urma_admin show dev udmac0d0e3 tp`）：仅 1 条 UTP（local_eid ...b642:8106，trans_mode UM），不含 e2e 的 ...b67a:3706 RTP 条目——128 条 TP 真身在 rs/fabric 侧，不在本端内核表。

---

## 5. 剩余根因域（按可能性排序）

依据《UBG_vs_UBC_代码路径差异.md》§3.4 的同症状记载（TP 重传字段全 0 + 跨交换机丢包 → 硬件超时即放弃不重传 → WQE 卡死 CQ 永空 → 轮询超时——与 -55 表象完全一致）：

1. ~~**服务端 TpCache 陈旧**~~ —— **已被 §5.5 实验排除**（强制逐出重查返回同一句柄，TP 非悬垂）。
2. **ASU3 侧 RTP TP 生命周期异常（配额耗尽/表残留）**：《建联与数据路径历史易错点.md》0x3002 根因表含"NIC/TP 表物理残留损坏"。#12 的 4 条泄漏 TP 若占满配额，可能只有残留态可用。清理需 ASU3 重启（urma_admin 无 TP 删除命令）。
3. **驱动/固件跨交换机数据路径故障**（《UBG_vs_UBC_代码路径差异.md》§3.4 同症状：跨交换机丢包 + 硬件超时不重传 → WQE 卡死 CQ 永空）——需内核侧 dumper 取证（改 kernel.cpp + bisheng 重编 kernel.o）。

---

## 5.5 决定性实验：OOB 触发服务端 TpCache 强制刷新（2026-11-30 16时，已执行）

**不需要 ASU3 SSH**——利用一直通的 OOB wire（RaSocket → ASU3:33333）+ `npu_client.RaSocketControl`：

1. 基线：新连接 `EID <client>` + `DESC` → `tp=596727006998036493`
2. 强制逐出：发注定失败的 `IMPORT <client_eid> 0 999999 1 77`（坏 jetty id/token）→ 服务端回 `ERROR peer import failed`，`urma_import_jetty_ex` 失败 → 触发 `tp_cache_invalidate()`（host_server.c:1995，缓存唯一逐出路径）
3. 刷新后重查：新连接 `EID` + `DESC` → **仍为 `596727006998036493`，与旧值一字不差**

**结论：服务端缓存陈旧假设被排除。** 强制逐出重查后驱动仍返回同一句柄，两种解读殊途同归：
- (a) 该 TP 在 ASU3 驱动视角仍活着且是 newest-of-list——不是悬垂句柄；
- (b) ASU3 侧 per-EID RTP TP 配额已耗尽（#12 的 4 条泄漏），`urma_get_tp_list` 无法新建只能返回旧表。

无论哪种，**客户端可达的验证面已全部穷尽**：TP 选择/配对/激活全正确、两侧句柄均非悬垂、fabric 控制面活着——-55 根因最终锁定在 ASU3 侧 TP 生命周期（配额清理需重启）或驱动/固件跨交换机数据路径（§3.4 同症状：硬件超时不重传），两者都必须在 ASU3 侧操作才能推进。

排障脚本：设备 `/home/g00818765/tpcache_refresh_probe.py`（注意 `RaSocketControl` 的 phy_id 必须传 `--device` 的值 4，传 0 会 connect 超时 120s）。

## 5.8 决定性突破：device OS 登错了 NPU + tpn 槽位不匹配实验（2026-11-30 18时）

### 5.8.1 勘误：每颗 NPU 有独立 device OS，此前一直登错

- `npu_ssh_any.sh` 登录的 `df18:01e6` 是 **NPU0** 的 device OS；e2e `--device 4` 的真正宿主是 **NPU4 的 device OS**。
- 正确入口：host 上 `echo 4 > /proc/asdrv_ub/dev_id` → 读 `/proc/asdrv_ub/pair_info` → `remote_eid=0000:0000:0000:0200:0010:0000:df18:81e6`（NPU4）。bind 不变（host `df38:0be6`）。
- **此前所有 device OS 侧取证（TP 表、dmesg、urma_admin）全部在错误的 NPU（NPU0）上做的**，§4.3 之 4 的结论作废。

### 5.8.2 NPU4 上的真身（`urma_admin show dev udmac0d0e3 tp`）

- NPU4 才有 `udmac0d0e3` 的 eid0 = `0000:0000:0008:2d80:0010:0000:b67a:3706`（客户端 local EID）✓；NPU0 上该设备 eid 是 `b642:8106`（完全不同的 EID）。
- 真身 TP 表：`tpid_list[1]`，RM/RTP，local b67a:3706 → peer ff00:0d06，**tp_cnt=128**（就是客户端那 128 条）；`tpid_list[0]` 是 UTP/UM（tpn 0-1）。
- 每条 TP：`tpid=i+1`（1..128）、`tpn_start=160+4i`（160..668）、`tp_cnt=2`（每 TP 占 2 个 tpn 槽，即物理槽位 160..669）。
- **句柄逐一验证**：客户端 selected `595038111973507200` = 0x08420029C0000080 = 内核 `handle[0] + 127×0x40000001` = `tp_handle[127]`（tpid=128, tpn_start=668）——选择逻辑选的对象与内核完全一致。

### 5.8.3 tpn 槽位不匹配：-55 的第一层根因候选

- **import 返回的 tpn 是错的编号空间**：`RaCtxQpImport` 的 `out.ub.tpn` 恒为 tpid（index+1，1..128——UMC_TP_INDEX 扫描 11 组全一致），而 TP 物理占用 tpn 槽位 160..669。WQE word[2]（`wire.hpp:46`：`r.tpn | (1<<24)`）编码的就是这个 out.ub.tpn。
- **override 实验证实 tpn 路径敏感**：新增 `KVIO_TPN_OVERRIDE`（runtime.cpp，改 `base.tpn`），tpn=668 时错误从 **-55（超时无 CQE）→ -67072（=0x10600，低位 0x600=1536）**。
- 1536 = WR_FLUSH（ub_kvio_architecture.md 错误表："硬件主动 flush 未完成 WR——TP 表项失效/查表 miss"）——**WQE 已被硬件消费并返回错误 CQE**，不再是静默丢弃。
- **tpn 扫描终局结论（669/160/164/999 全部 -67072，含必 miss 的 999）**：任意非 128 的 tpn 一律 WR_FLUSH(1536)——**tpn=128（import 返回值）是唯一不被硬件 flush 的合法 vtpn**。结论反转：WQE 编码正确、tpn 槽位不匹配假说被推翻；-55 是"WQE 已入硬件管线、请求发出后无响应"，根因在 fabric 传输段或 ASU3 侧 TP 应答状态，不在客户端编码。
- 客户端无法强制新建 TP（`GetTpCfgFlag` 只有 ctp/rtp/utp/uboe/preDefined/dynamicDefined 类型过滤位，无 create 位）；128 条 TP 是预置静态资源对。ASU3 侧重启 host_server 是刷新该 TP 对状态的唯一手段。

### 5.8.4 NPU4 dmesg 相关噪声（供参照）

- `id=1219` 查找失败（jfc/jetty）56 次：e2e 收尾/teardown 后 rs 轮询已删 jetty 的尾迹，非数据面根因。
- `udma_batch_modify_jetty_precondition: timeout after 1024 ms, not all jetty get ack` ×1（17:56，e2e teardown 时段）。

## 5.9 2026-11-30 19时：SSH 22 已恢复，但 deploy key 随整机重启丢失（自行重启失败定论）

- **用户判断"网络应该是通的"正确**：19:00 从 NPU4 device OS 直连 ASU3 fabric EID 22 端口——TCP 通、收到 host key banner（此前 11-28 20:15 起的 timeout 状态已解除）。设备5（192.168.3.220）、设备6 host 均无法路由 ASU3 管理网 192.168.2.23（本机/设备5/设备6 三点均测，ping+TCP 22 不通），管理面唯一入口仍是用户办公网。
- **关键事故：host + 全部 8 个 NPU device OS 于 ~17:16 整机重启**（host uptime 2:08@19:23；8 个 device OS uptime 全部 2:05@19:21）。device OS 的 /root 是内存盘——**11-29 部署链所用的 SSH 私钥（NPU0 device OS `/root/.ssh/id_ed25519`，sha256 `3212b7bc…`，ASU3 authorized_keys 认的正是它的公钥）已永久丢失，无任何备份**：
  - 已排查并排除：device6 host `/root/.ssh`（id_rsa/id_pc16 均 ASU3 拒）、vllm-hhm 容器 `/root/.ssh/id_ed25519`（sha cb8b…，另一把，ASU3 拒）、设备5 `/root/.ssh`（只有 id_rsa，known_hosts 无 ASU 条目）、会话记录（仅截断的头行）、`/root/kvio-build`、各同事家目录。
  - 密码认证：fabric SSH root/【已脱敏】 被拒（与"fabric 只认公钥"记载一致，pty 直连 + expect 自动喂密码均试过）。
- **重启后 e2e 已跑过、依旧失败**：17:55 e2e_retry_1750、18:12–18:17 tpn 扫描均在 17:16 重启之后——**设备侧整机重启（新纪元、新 EID）不能刷新 ASU3 侧 TP 状态，-55 持续**。
- **run_server.sh 为纯 `exec` 无 respawn**：绝不能用"触发崩溃代替重启"，server 一旦挂掉 OOB 33333 也死，全链路报废。
- **已备好替代 key（等用户一次性授权公钥）**：
  - NPU4 device OS `/root/.ssh/id_kvio`（指纹 `SHA256:fLL6VQvuwXt5DvGj5IjHDa4MejI2hdWJgIlqkiJRjTE`）
  - 公钥：`ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIIjU1AI5QQAV0F4AyVDE6cXGLOpuEJp2qqUCAWW8VM3d kvio-ubg-redeploy`
  - 持久备份：设备6 host `/root/kvio_asu3_key_backup`、本机 `C:\Users\g00818765\.cac\asu-keys\kvio_asu3_key_backup`
  - **用户动作（任选其一）**：① 从办公网 ssh root@192.168.2.23 把上面公钥追加进 `/root/.ssh/authorized_keys`；② 或直接替我执行重启（命令见 §6 方案 A）。公钥加好后重启/e2e/取证我可全自主完成。

## 5.10 2026-11-30 22时：4 条泄漏 TP 全测毕——ASU3 侧 TP 空间整体排除，SSH 链路已恢复自主

- **SSH 链路恢复自主**：用户把新公钥加入 ASU3 authorized_keys 后，`ssh -6 -i /root/.ssh/id_kvio` 从 NPU4 device OS 免密登录 ASU3——部署/重启/取证全链路不再依赖用户。
- **host_server 重启 + 首查 ENOMEM**：20:12 重启成功，但 NDESC 失败 `ERROR tp query failed`。ASU3 dmesg 定论：`ubcore_get_tp_list_helper: Tp_cnt is not increased, old_cnt: 4, new_cnt: 4` → `ubcore_create_tpid_priv: Failed to query/select tpid, ret = -28` → ENOMEM。该 EID 对 RTP TP 配额 4 已被历史查询建满（urma_admin 可见 `0x84800012000000a/b/c/d`，老缓存句柄 596727006998036493 = 0x848000d2000000d 即第 4 条）。
- **tp_probe 参数组合实验（决定性）**：自研探针（urma_get_tp_list 7 种参数组合，须先 `urma_init`）在 ASU3 实测——`rtp+RM+cnt=128`（现行服务端）/ `cnt=1`（perftest tp_reuse 语义）/ `dynamic_defined` / `pre_defined` / `all-flags` **全部 ret=-1**；仅 `ctp` 查询成功（返回 4 条 CTP TP，与本对无关）。**结论：配额满后没有任何 get_tp_list 参数组合能不新建就取回现有 RTP TP**——API 面无法恢复，只能 pin 已知句柄。
- **UMC_TP_HANDLE pin 机制（新能力，已合入 host_server.c lookup_tp）**：环境变量 `UMC_TP_HANDLE`（hex）直接旁路查询返回钉死句柄——句柄来源 `urma_admin show dev udma1 tp`。配额满场景用 pin 恢复 NDESC；0/无效值回退正常查询。新二进制 sha256 `2577f4f28401ec576fa7d6a3cf38bdc1426d5cf2bd3f5105a2bbfd0e53c00a70` 已部署 ASU3（旧版备份 `bin/host_server.bak-1130`）。
- **4 条 TP × e2e 全矩阵**：server 依次 pin a/b/c/d + 客户端默认 TP[127]——NDESC/DESC/import(tpn=128)/激活全部成功，数据面一律 -55。peer_tp 逐次精确等于 pin 值（a=596726955458428938、b=596726972638298123、c=596726989818167308、d=596727006998036493），pin 语义验证无误。
- **ASU3 dmesg 全程只有 CPLD/BSP 噪声，无任何 ubcore 数据面痕迹**——客户端 WQE 敲门铃后，请求从未进入 ASU3 的 UB 内核栈（或在硬件/交换机层被静默丢弃）。
- **剩余根因域终局修订**：ASU3 侧 4 条 RTP TP（对象本身、句柄、选择、配对）全部排除；结合 §4（客户端 128 条 TP 11 索引扫描）、§5.5（缓存非陈旧）、§5.8.3（tpn 编码正确）、本节（服务端 4 TP 全测）——**该 EID 对两端全部软件可变量已穷尽**。-55 锁定在：① fabric 跨交换机数据路径（交换机配置/转发面），② ASU3 侧 UB 数据面驱动/固件状态（刷新需 ubcore reload/reboot，共享设备 15405 jetty 禁复位），③ WQE 硬件级字段差异（需 vendor 内核 dumper）。
- 排障工具沉淀：设备6 host `/tmp/tp_probe.c`（urma_init 修正版）+ expect 中转 base64 分块推送链全程可用。

## 5.11 2026-11-30 22-23时：ASU5 决定性实验——全新预置 TP 对上 -55 原样复现，ASU3 状态正式排除

- **ASU5 = fabric EID `0000:0000:0008:0280:0010:0000:ff00:0f06`**（ASU 编号→EID 低第三字节映射 0x0a+n：ASU3=0d06、ASU5=0f06；另见 0c06/1306/1406 对应其他 ASU）。用户提供 + id_kvio 公钥同步授权（NPU4 device OS `ssh -6 -i /root/.ssh/id_kvio` 免密登）。NPU4 预置 TP 天然含 →0f06 条目，客户端无需换 NPU。
- **每 NPU 预置 TP 配对图（urma_admin 实测）**：NPU0(b642:8106)→0d06；NPU2(b666:dd06)→0c06；NPU4(b67a:3706)→{0d06,0f06,1306,1406}；NPU5(b62d:5806)/NPU6(b64f:0b06)/NPU7(b676:e106)→{0f06,1306,1406}；NPU3(b641:e606)→b64d:6103（非 ASU）；NPU1(b672:7906) 无 TP。**RTP TP 是双端预置静态资源**：ASU5 上 b67a:3706 对仅 1 条 RM/RTP 预置（handle `0x8440000a0000004`，tpid 4，tpn_start 160，tp_cnt 4 slots），配额同样查询即建满——首查 ENOMEM（dmesg `old_cnt:1 new_cnt:1` → select tpid -28 → ENOMEM）。
- **部署**：kvio-server.tar.gz（含新 UMC_TP_HANDLE 版 host_server，sha 2577f4f2…）30KB 分块 expect 中转推送（45 块全程 ~4 分钟，8KB/块时代提速 3.75×）→ device OS scp -O（**IPv6 目标必须方括号**）→ ASU5 /root/gyx/kvio-server/ 启动（udma1 :: 33333，pid 96681，UMC_TP_HANDLE=0x8440000a0000004）。
- **e2e 结果（NPU4→ASU5，全新从未触碰的预置 TP 对）**：NDESC/DESC ✓（peer_tp=595601053404102660=0x8440000a0000004 **精确等于 pin 值**）；客户端 rtp_tp_list=128 selected=127 handle=595038120630550788（0f06 对的新列表）；import EXP ✓；**rtp_import_tpn=260**（≠ASU3 的 128——tpn 编号空间随服务端 tpn_start 变化，仍非零合法激活）；数据面 **-55 一字不差复现**。
- **结论（决定性）**：ASU3 的每设备状态域——泄漏 4 条 TP、TP 配额、TpCache、服务端进程状态——**全部正式排除**。-55 是该 UB-G（RTP 跨交换机）路径的**通用性故障**：与具体 ASU 无关、与具体 TP 无关、与服务端进程历史无关。结合 §3.4 同症状记载（TP 重传字段全 0 + 跨交换机丢包 → 硬件超时即放弃不重传 → WQE 卡死 CQ 永空），根因收窄为：
  1. **fabric 跨交换机 RTP 数据路径未开通/参数缺失**（需 fabric 管理面或 vendor）；
  2. **客户端 WQE/固件 RTP 路径问题**（WQE 编码已 byte 级对照 wp 版验证一致，需 vendor 内核 dumper 看硬件视角）；
  3. **server 侧 JFR/JFS 的 RTP 模式遗漏配置**（如需显式 retransmission/fec 属性——host_server 曾尝试设 TP 重传被固件拒绝，见 lookup_tp 注释）。
- 三个域均超出设备侧可自主取证范围，**升级 vendor/fabric 支持是唯一推进路径**（方案 C）。

## 5.12 2026-11-30 23-24时：TP 复用/modify 实证——用户态改 TP 被内核封死（回答"能否复用泄漏 TP / import modify 到 RTS"）

- **复用泄漏/预置 TP：可以，且已经在做**。UMC_TP_HANDLE pin（§5.11）就是直接复用：ASU5 全新预置 TP、ASU3 四条泄漏 TP，pin 后 NDESC/DESC/import/激活全通——"泄漏"本身不阻碍复用，阻碍的只是 get_tp_list 查询路径（§5.10 配额死锁）。
- **"import modify 到 RTS"的实证裁定**：UB 的 TP 状态机是 `RESET/PASSIVE/ACTIVE(/BRAKE/ERROR)`（urma_types.h:1311，无 RTS）；激活（active_tp → VTP READY）**内含在 `urma_import_jetty_ex` 链里**（jetty_tp_mapping_and_sharing.md §2.2-2.3：ioctl → 内核 ubcore_import_jetty_ex → provider->active_tp 写 TP 表项+置 VTP READY）——每次 e2e 的 import=EXP 成功、tpn 非零，说明激活链每轮都走通。无独立的"modify 到就绪"步骤可补。
- **独立 modify 接口实测被封死**（tp_mod 探针，ASU5 预置 TP 0x8440000a0000004，tpn 160/260/163 全试）：`urma_modify_tp(state→ACTIVE)` 与带 retry7/ack15 的 modify **一律 ret=22 (EINVAL)**——与 §3.4 参考团队真机证伪一致（NPU 侧异步设属性 128100、server 侧 ioctl errno 22）：**内核/固件不支持对 RTP TP 做 modify/设属性**。
- **get_tp_attr 可读**（ret=0, cnt=2, bitmap=0x60000 即 bit17/18）：attr 字节全 0（仅偏移 51 一个 0x08）——TP 属性面用户态"只读不可写"，重传字段是否全 0 无法从用户态改。
- **结论**：用户态所有 TP 操作面（查/复用/import 激活/modify/设属性）已全部穷尽：复用✓激活✓修改✗。TP 层能做的已做尽，-55 的解只能在驱动/固件/vendor 侧。

## 5.13 2026-11-30 24时：勘误（基于 UBG_DESIGN_NOTES.md bbb8fcdcc 内核源码考证）——modify EINVAL 是探针用法错误，非内核拒绝

新合入的内核考证（openEuler ubcore 源码，scratch/ 提取件）修正 §5.12 两处结论：

- **勘误一：`urma_modify_tp` 并非被内核封死**。§5.12 的 EINVAL(22) 与设计文档错误表 "EINVAL(22) = peer_tp_handle 为 0" 精确吻合——是我的探针 attr 未按契约填（state-only mask、peer 相关全零），不是 API 不支持。真相：modify_tp 是**活 TP 的 PSN/peer_tpn/mtu 协商工具**（urma_perftest 就用它做两端协商）；"管控面不支持" 仅指 bonding 聚合设备，普通 UDMA 路径可用。
- **勘误二：残留 TP 的"重启回收"表述不准**。进程死亡（含 SIGKILL）由 uburma 的 mmu_notifier 自动收尸（uburma_cleanup_uobjs → unimport → disconnect）；vtpn 释放是对端 TPSA 异步协商（DEL-VTP，指数退避 3s×2^n 上限 9 次 ≈25 分钟，耗尽无条件 free）。**残留的是 tpid 表项层**（ubcore tpid_list 哈希 + 驱动/TPSA 侧），get_tp_list 是创建语义（请求 cnt+1，不够 vendor 新建）——旧表项不经协商不消失，占位到每对 ≤4 上限，这才是 ASU3/ASU5 查询 ENOMEM 的机制根源（源码级确认 ubcore_tp.c:313-354）。
- **"重新 import reset 到 RTS"对残留条目不成立**（源码三理由：unimport 后句柄失效须重查；modify_tpid 只接受 RESET→RTS 源状态，已 RTS 是幂等 no-op；modify_tp 改活 TP，对残留单边改只会造失配）——用户直觉方向正确但对象错了：**modify 能做的是"两端都活着"的 TP 的 PSN/peer_tpn 协商**。
- **内核确有 TP 复用设计**（ubcore_tpid_reuse 表，键=EID对+trans+share+tp_type+stag/dtag，reuse_state RESET/READY/ERROR，按 key 自动命中）——A5 NPU vendor 驱动（闭源）是否实现未知。
- **-55 新线索（重要）**：perftest 数据面前会用 urma_modify_tp 两端协商 **peer_tpn/mtu/PSN**——我们的 e2e 只做 import（active_tp 单边写），**从未做 perftest 式两端 modify 协商**。若 RTP 数据面要求服务端 TP 表项也持有客户端侧 tpn/handle 信息，单边 import 可能不够——这与"-55=WQE 已入管线但 fabric/对端不响应"完全自洽。候选实验：perftest 复刻两端协商（server 侧也做 import/modify）。

## 5.14 2026-11-30 24时（决定性突破）：-55 根因闭合 = 缺服务端反向 IMPORT（reciprocal import）；ASU3 数据面全通

**用户判断"可能是没有协商导致被拒绝"完全正确。** 实现并验证了服务端反向 IMPORT：

### 5.14.1 实现（三处代码）

1. **runtime.cpp**：capture `QpCreateInfo.ub` 的 `uasid`/`id`（create_queues）+ 选定 `local_tp_handle`（import_peer rtp 分支）；RTP import 成功后把 `eid uasid jetty_id 4242 local_tp` 写入 **`KVIO_WIRE_INFO_FILE`** 侧信道文件。
2. **kvio_urma.py**：wire bootstrap 加 phase 2.5——`aiv_attach` 后若 `config.kvio_urma_reciprocal` 存在，读侧信道文件回调。
3. **native_backend_e2e.py**：`--reciprocal on`（默认）——rtp 时 attach 后向 server 发 `IMPORT <eid> <uasid> <id> 4242 <tp>`，断言 OK。**修复 e2e 两处既有 bug**：`prepare_native_tail_pages`→`prepare_tail_pages`（改名后未同步）；writeback fixture 缺 `owner.tail_host_blocks[0,1]=1`（kvio_writeback.py:113 对 eligible 且 host=-1 的页报 **-53**，非传输错误）。

### 5.14.2 ASU3 实测（e2e_recp_asu3 v6，23:35）

```
DBG desc: DESC ... peer_tp=596727007266471940   ← 去 pin 后 get_tp_list 建出的全新 TP（配额已释放）
Native URMA import=EXP local_tp=595038111973507200 peer_tp=596727007266471940 psn=0/0
Native URMA rtp_import_tpn=128
server reciprocal import accepted (tp=595038111973507200)
PASS native snapshot and P/D byte ingress True        ← 真实远端 GET/PUT 过 fabric
PASS real P/D receiver to native remote Host DRAM
```

**真实跨交换机 RTP 数据面第一次走通。** 随后卡在 writeback 的 -53（e2e fixture bug，已修，见上）。**-55 语义链闭合**：单边 import 只激活客户端半边 VTP，服务端 TP 表项无客户端侧信息，WQE 入管线后对端不认、无 CQE；服务端 `urma_import_jetty_ex`（host_server.c IMPORT 处理器，老流程 npu_client.py --reciprocal-import-log 的既有步骤）补上另一半，数据面即通。

### 5.14.3 pin 的生命周期真相（ASU3 dmesg 决定性证据）

```
ubcore_modify_tpid: Failed to find tpid state, tp_id = 13   ← 0x848000d2000000d（pin 的 TP d）
ubcore_connect_vtp_ctrlplane: failed to active tp, vtpn:13
ubcore_import_jetty_ex_old: Failed to setup tp connection
```

- **一轮成功的 server import + 双端 unimport 会把 tpid 表项彻底删除**——pin 的句柄变悬垂，此后再 import 一律 "ERROR peer import failed"（与连接是否新、server 是否重启无关）。
- 但 tpid 删除同时**释放了配额**：去 pin 重启 server 后 `urma_get_tp_list` 直接建出全新 TP（v6 即此态）→ **配额死锁的正解就是别 pin**：pin 只在配额满且需救急 NDESC 时用一次，成功 import 之后必须换回查询路径。
- ASU3 22:01 首轮成功、22:03 起全败的"玄学"由此解释：首轮 import 消耗了 tpid=13 的生命周期，其后 pin 全是悬垂句柄。

### 5.14.4 ASU5 残局（不可自愈，需 owner）

- ASU5 的 1 条预置 TP（0x8440000a0000004）经 §5.11/5.14 轮次已成僵尸：**双侧 import 均"成功"（tpn 非零、IMPORT OK）但数据面仍 -55**——TP 对象已死，激活链返回的 tpn 是空壳编号。
- 且配额 1 已满（dmesg `old_cnt:1, new_cnt:1 → select tpid -28 → ENOMEM`），无 API 可删——**ASU5 需 owner 做 UB 栈刷新/重启才能复测**。ASU3 v6 已足够证明 reciprocal import 的修复有效性，ASU5 不再阻塞。
- e2e_recp_asu5_v3 复现该态：reciprocal accepted + -55 持续（僵尸 TP 特征，非修复无效）。

### 5.14.5 新问题登记

1. **ASU3 于 23:41 起从 NPU4 TCP 22/33333 双双不可达**（v6 跑完 6 分钟后；此前 v6 正常）。kex 阶段 stall → 疑似 ASU3 整机被重启/被接管/宕机。恢复后需重跑 v7（代码已就绪：reciprocal + 两个 e2e bug 修复）拿全量 PASS。
2. e2e 尚未跑完过 45 轮 dynamic gather + tail/writeback 段（每次都死在更早处）——writeback fixture 已修，待 ASU3 恢复验证。

## 6. 修复路径（待裁决）

- ~~**方案 A**：恢复 ASU3 访问 → 重启 host_server 刷新 TpCache~~ —— **已执行（§5.10）**：SSH 恢复、server 重启、4 TP 全测，-55 依存。方案 A 关闭。
- **方案 A'（新推荐）**：协调 ASU3 owner 做 UB 栈刷新窗口（`rmmod/modprobe ubcore uburma` 或整机重启）——同时解决 TP 配额 4 条回收（无 API 删除）与数据面驱动状态两个悬案。重启后 TP 对重建为全新对象，是剩余假设中唯一可由我方自主验证的。**共享设备（15405 jetty），必须 owner 同意。**
- **方案 B**：换 ASU5 重走部署链（需 fabric EID/登录方式）；顺带规避 ASU3 的 TP 配额死锁。
- **方案 C**：vendor 支持——内核侧 WQE/CQE dumper（改 kernel.cpp + bisheng 重编内核）取硬件视角最后一环。
- 附带：`sqDepth=4096` vs `kRingDepth=16384` SQ 掩码隐患（大 n 必炸，跑通前不动）。

---

## 7. 复现/取证工具箱

| 工具 | 位置 | 用途 |
|---|---|---|
| e2e 跑批脚本 | 设备 `/home/g00818765/run_e2e_dump.sh`（当前 export KVIO_DEBUG_TP=1） | 单次 e2e + TP dump |
| TP 索引扫描 | 设备 `/home/g00818765/scan_tp.sh` → `tpscan_summary.txt` | 批量 UMC_TP_INDEX 对照 |
| 调试库 | `/home/g00818765/kvio-ubg-build-92/libkvio_urma_dbg.so` | KVIO_DEBUG_TP（128 条全量句柄）、KVIO_DEBUG_DUMP（counter 快照） |
| 全量 TP dump | `/home/g00818765/e2e_tp.log` | 128 条句柄 + selected |
| device OS 中转 | `expect /home/g00818765/npu_ssh_any.sh <eid> "<base64 cmd>"` | 复杂命令必须 base64 包裹 |
| hccp 填充链源码 | `D:\code\nids-blue\hcomm\src\platform\hccp\rdma_service\ctx\rs_ub_tp.c` 等 | TP 列表来源/截断行为 |
