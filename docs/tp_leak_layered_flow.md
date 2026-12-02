# TP 泄漏分层调用流程（NPU4 ↔ ASU5，2026-12-02 实测案例）

> **修订版（12-02 晚，含下午全部实验证据）**：初版把 "128" 定位在 ASU 侧 ubcore tpid_list，
> 并断言"重启 host_server 无效"——两条均被下午实验**推翻/修正**，详见 §6 修订记录。
>
> 起因：ASU5 压测初始化失败 `server reciprocal IMPORT failed: ERROR peer import failed`，
> ASU5 `server.log`: `TP query FAILED ret=-1 cnt=128 ...`。
> 三个问题：
> 1. "128" 这个数字堆在哪一层？（→ **NPU4 device OS 侧**，修正）
> 2. TP 泄漏到底能不能回收？（→ **ASU5 侧能：重启 server 进程即回收**，修正）
> 3. 回收的操作面在哪？（→ 分层而异，见 §3）

## 0. 证据强度分层（先读这个，避免过度归因）

| 结论 | 强度 | 说明 |
|---|---|---|
| NPU4 device OS 侧该 pair 有 **128 个 TP 节点** | **直接实测** | `urma_admin show dev udmac0d0e3 tp` → tpid_list[26] `tp_cnt: 128 node(s)`，128 条 handle 可逐条列出 |
| ASU5 侧表干净（仅 1 UTP + 1 tpreuse UTP READY） | **直接实测** | 同期 `urma_admin` 于 ASU5 udma1 |
| server.log 里 `cnt=128` | 非表项数 | 是我们 host_server.c `MAX_TP_LIST=128U` 的**请求缓冲区大小**，失败时内核不回写。与 NPU4 侧恰好 128 撞数，纯属巧合 |
| 128 = vendor 对级上限 | **推断（旁证）** | 翻转点恰在计数 128 处；无 vendor 文档证实；也可能是 urma_admin 显示截断值 |
| "NPU4 侧满表挡住新建 TP" | **排除法推断** | ASU5 侧干净 + 换 NPU5 立即成功 + 唯一残余差异=NPU4 侧表。vendor 拒绝为静默 -1 零日志，未直接抓到拒绝理由 |
| ASU5 整机重启后 NPU4 对仍卡死 | **⚠️ 未验证** | 重启后只复测了 NPU5 对（PASS）。**这是当前最大缺口**，环境恢复后须补测 |

## 1. 分层软件调用流程图

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ① NPU 宿主机 (device 6, vllm-hhm-ubc 容器)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  native_backend_e2e.py (每轮 e2e = 一个新进程)
      │  KVIOPrimitiveURMA(kvio_urma.py) ── reciprocal IMPORT(-55修复)
      ▼
  libkvio_urma_dbg.so  (runtime.cpp)
      │  RaInit / RaCtxQpCreate ×8 lane (每 lane 一个 jetty, sqDepth=4096)
      │  get_tp_list → IMPORT(peer TP)
      │  ★【本次泄漏的真凶在此层】ModelTransfer.close() 见 sticky error
      │    latch≠0 直接 raise → aiv_destroy 整条拆除链被跳过 → 每轮 100% 泄漏
      │    （12-02 已修复: model_transfer.py:214-229, 拆除照做、异常后抛）
      ▼
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ② NPU device OS (AI CPU)                      ★ 128 个 TP 节点堆在这里 ★
  hccp_service (闭源 vendor RA/HCCP TP 管理)     （tpid_list[26], 该 EID 对
      │  TPSA 查表/建 TP / DEL-VTP 协商           实测 tp_cnt=128，修正：
      ▼                                          不在 ASU 侧）
  NPU vendor 栈 tpid_list (键=EID对+trans+type)
  ~~~ vendor 闭源边界: 回收语义只能黑盒 ~~~
      │
      │  UB fabric (RTP 数据面: WQE/CQE)
      │  RaSocket TCP :33333 (控制面)  ←──── host_server "IMPORT/EXPORT/QUIT" 命令
      ▼
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 ③ ASU5 (vendor 栈——非 openEuler！实测 dmesg/messages 零 ubcore 日志)
  host_server (自部署 /root/gyx/kvio-server, 常驻, 无自启动)
      │  liburma uverbs: import/unimport ◄──── 服务端 reciprocal import
      │  ★ server 进程内状态会劣化: 失败建联累积 → urma_get_tp_list
      │    静默 ret=-1 → 重启进程即恢复（14:46 实测 NPU5 对全 PASS）
      ▼
  ASU5 vendor 栈 TP 管理（闭源；实测表只 1 UTP，干净）
      │
  TPSA daemon ◄──(DEL-VTP 协商对端)──► NPU 侧 TPSA
      ▼
  UDMA 驱动 / NIC
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 2. 泄漏机制（12-02 下午闭环，替代初版"DEL-VTP 等不到回应"假说）

初版把泄漏归因为"客户端异常死亡 → NPU vendor 不发 DEL-VTP → ASU 表项占位"。
实测的真凶更简单、且 100% 确定性复现：

```
每轮 e2e = 双向各建 TP:
  客户端 IMPORT(服务端TP) + 服务端 reciprocal IMPORT(客户端TP)
         │
         ├─ 收尾时 e2e 的 sticky_error 测试【故意置位】error latch
         │
         ├─【旧代码】ModelTransfer.close() 见 latch≠0 直接 raise
         │    → runtime.close()/aiv_destroy 整条拆除链被跳过    ← 真凶
         │    → TP/jetty 每轮留脏（不是"崩溃才泄漏"，是每轮必漏）
         │
         └─ 级联（与晨间 server.log 时间线逐条吻合）：
             下轮复用脏 TP → "peer import failed"
             → server 进程内失败建联继续累积 → 进程劣化
             → urma_get_tp_list 静默 ret=-1 → "tp query failed"
             → 全天所有建联挂死
修复（12-02 已部署本地+device 6）: model_transfer.py:214-229
  latch≠0 仍强制 runtime.close()+super().close()（先置 _closed，teardown 后再抛原异常）
验证: 修复后 NPU5→ASU5 e2e 全 PASS（45 gathers/tail/PUT/sticky 全绿）×3 轮
```

NPU4 侧 128 节点：是这条泄漏链跑了两天（v3~v8 + 自动轮 + 晨间压测）在 **NPU4
device OS vendor 栈**里的累积结果，不是根因本身。

## 3. 关键结论（修订版）

1. **TP 泄漏可以回收，但分三层、手段各异**：
   - **ASU5 server 进程内 TP/状态**：重启 host_server 进程即回收（14:46 实测，
     NPU5 对秒级恢复全 PASS）。初版"重启无效"结论**错误**——那是 openEuler 内核态
     表项的推导，而 ASU5 实测跑 vendor 栈，状态在进程/用户态上下文里。
   - **ASU5 整机**：重启回收一切 ASU5 侧状态（15:11 重启后 NPU5 对恢复）。
   - **NPU device OS 侧表项（如 NPU4 的 128/128）**：**无用户态回收手段**
     （umdk 无 delete API、urma_admin 仅 SHOW、genl 无删除），只能 device OS
     重启/驱动重载。是否随 ASU5 整机重启解除**未验证**（见 §0 缺口）。
2. **ASU5 跑的是 vendor 栈，不是 openEuler**：dmesg/messages 零 ubcore 日志
   （对照 ASU3=openEuler 栈有日志）。本文 §4 的 openEuler 源码锚点仅作**机制参照**，
   不能当作 ASU5 的行为依据。
3. **重启 ASU 侧 host_server 有效**（修正初版结论 3）：14:46、15:24 两次实测，
   进程重启后建联全通。排障时应优先重启 server 进程；但 ASU5 整机重启会把
   host_server 带走（无自启动），重启后必须手动拉起：
   `cd /root/gyx/kvio-server && nohup ./bin/host_server udma1 :: 33333 ./config.yaml >> server.log 2>&1 &`
4. **回收操作面在 NPU 侧（② 层）**的结论不变：NPU vendor 侧表项（128/128）
   闭源无口子。换 EID 对/NPU 可立即绕过（NPU5 实证）。
5. 客户端缓解（已做）：per-EID TP 缓存复用 + **ModelTransfer 拆除链修复**
   （本次新增，根治"每轮必漏"）。

## 4. 内核证据锚点（openEuler 源码，机制参照——注意 ASU5 并非此栈）

| 机制 | 锚点 |
|---|---|
| 进程死自动收尸 | `uburma_dev_ops.c:35` `uburma_mmu_release` → `uburma_cleanup_uobjs(REMOVE_CLOSE)` |
| DEL-VTP 异步协商 | `ubcore_vtp.c:1805` `ubcore_disconnect_vtp`，指数退避 `2^n × 3s`，9 次 ≈25min，耗尽无条件 free |
| get_tp_list 创建语义（req_cnt=旧+1，要求严格增长） | `ubcore_tp.c:311-354` |
| openEuler 每对配额 ≤4 → ENOMEM | `ubcore_get_tp_list_helper`（**注意：vendor 实测是 128 量级，不同栈不同配额**） |
| TP 复用表 | `ubcore_tpid_reuse`（键=EID对+trans+share+tp_type+stag，state RESET/READY/ERROR） |
| 用户态无 TP 删除 API | `urma_api.h` 仅 modify/get_tp_list/set/get_tp_attr；urma_admin(genl) 仅 SHOW |

## 5. 现场时间线（12-02，合并人为操作后定稿）

| 时间 | 事件 |
|---|---|
| 06:07:58 | 压测第一级 NDESC 成功（新 TP 0x8440000c000000a）→ 紧接 IMPORT 失败——由盛转衰拐点 |
| 06:07~14:4x | 所有建联 `tp query failed ret=-1` 静默失败（stress ladder 四级全挂、13:33/14:28/14:43 复测均复现，含全新 NPU5 对 → server 进程劣化实证） |
| ~14:56 | **重启 #1**（同事发现建连不通后重启 ASU，人为） |
| 14:45 | （重启 #1 前）重启 host_server → 14:46 NPU5 对全 PASS——首次证明进程重启可恢复 |
| 14:50 | 部署 model_transfer.py 拆除链修复 → 14:52 修复后全 PASS |
| ~15:19 | **重启 #2**（用户杀掉我们的 host_server、同事再重启 ASU，人为） |
| 15:24 | 手动拉起 host_server（PID 9065）→ **15:28 NPU5 对全 PASS**（重启后健康度最好的一段） |
| ~15:55 | **重启 #3**（来源待确认：接手方操作或又一轮排障） |
| 16:05 | ASU5 移交他人使用，全部测试停止，只观察 |
| 待办 | ① ASU5 整机重启后**复测 NPU4 对**（补 §0 最大缺口）② NPU5 对加法实验验证 128 上限假说 ③ #18 压测待环境归还 |

同日补充事实：
- ASU5 侧表全程干净（1 UTP + 1 tpreuse UTP READY），NPU4 侧 tpid_list[26] 128/128（103 条目/230 TP 全设备）
- ASU5 RTC 时钟坏（每次开机回 1970，`last reboot` 全是假时间戳，判重启只能靠 uptime 单调性）
- ASU5 上 host_server 无自启动，每次整机重启后必须手动拉起

## 6. 修订记录（初版 → 本版）

| 初版论断 | 修正 | 依据 |
|---|---|---|
| "★128 堆在 ASU5 ③ 层 ubcore tpid_list★" | **改为堆在 ② 层 NPU4 device OS tpid_list[26]** | 双侧 urma_admin 实测：ASU5 干净、NPU4 侧 128/128 |
| "ASU5 是 openEuler 全开源可考证" | **ASU5 跑 vendor 栈**（零 ubcore 日志） | openEuler 锚点降级为机制参照 |
| "重启 ASU 侧 host_server 无效，不应优先重启" | **有效，应优先重启** | 14:46 / 15:28 两次实测进程重启后全 PASS |
| "泄漏源=客户端异常退出 vendor 不发 DEL-VTP" | **真凶=close() sticky latch 跳过拆除链，每轮必漏**（已修复） | 修复后多轮全 PASS；旧机制降为次要因素 |
| "每对 EID 配额 4 条" | openEuler 是 4；**vendor 实测 128 量级**；且 cnt=128 是请求缓冲区大小非配额 | host_server.c:28 MAX_TP_LIST 与 NPU4 实测 |
| 未提证据强度 | 新增 §0：直接实测/推断/未验证分层 | NPU4 对在整机重启后未复测（最大缺口） |
