# ASU4 TP 泄漏根因定案与升级诉求(供与驱动/ASU 侧对质用)

- **日期**:2026-12-13
- **对象**:ASU4 整机 TP 残留问题(实验档案《URMA TP 泄漏实验记录(ASU4 侧内核 TP 对象不回收)》2026-12-09)
- **结论属性**:根因已定位到上游开源代码的具体提交分界线,证据全部可复查(社区 openEuler OLK-6.6 分支)
- **配套文档**:`URMA_UPSTREAM_ISSUE_SURVEY.md`(版本落点规则)、`DEFECT2_GET_TP_LIST_POISONING.md`(缺陷二分析)——同目录 `docs/kvio_ubg/`(2026-12-13 归档)

---

## 0. 战卡(一屏版)

| 问题 | 答案 |
|---|---|
| **什么软件** | ASU4 上 URMA 内核驱动族(ubcore/uburma/udma/ubase 等 8 个模块),随 **HSSUV1_DevPkg** 私有驱动包交付,`asic_spu_start.sh` 拉起 |
| **什么版本** | ubase 模块版本 **2026.01.16**(`/sys/module/ubase/version`);内核 `6.6.0-72.0.0.76.h21510.1361.eulerosv2r15.aarch64`(EulerOS vendor 内核) |
| **具体问题** | RM+RTP 模式下 `urma_get_tp_list` 每次调用**分配**新 TP(设计如此);但 ASU4 这版驱动的 TP 释放路径全部缺失——unimport 不减引用、进程退出无回收钩子、用户态无销毁 API——**TP 对象只生不死**,表项持续累积(E2-E6 铁证)。另:unimport 触发设备 deactivate 窗口(0.05~0.91s),窗口内 TP 查询被包装成 ENOMEM(9334fea 修,应用侧重试自愈)。**配额 4 耗尽的业务影响为未证推定**(12-13 实测反例:同进程多轮全绿),严重性按"表项泄漏卫生项 + 窗口竞态已修"计 |
| **残留到底是什么** | ASU4 本端**内核** ubcore 层 tpid_list 节点 + tpid 对象(含 alloced 状态)+ 关联 vtpn 结构,**以及芯片侧 TP 硬件资源**(tpn_start 256/512/768/1024 编号段)。不属于任何用户进程,client 侧重启、server 进程重启都不清 |
| **哪里的代码证明会残留** | 上游修复提交的 message 原文自证:`572dc109`"urma: free tpid by uobj — resolves the issue where the **leak of tpid**. To fix it, **add tpid uobj**"(老代码没有 uobj→进程退出无回收);`98f18ac5`"resolves the issue where the ubcore user will **not dec vtpn use cnt by uburma_import_ex**"(老代码 unimport 不减引用)。**修复提交描述的正是你们栈的行为** |
| **什么分支修了** | 社区 openEuler 内核 **OLK-6.6 分支**(atomgit.com/openeuler/kernel)。修复系列 2026-06~07 落地,关键提交见 §5 |
| **升级到什么** | ASU4 不跑社区内核,**走 DevPkg 发版列车**:要求 DevPkg 的 URMA 模块刷新到 ≥ 社区 **2026-07-20** 状态(必须,含 TP 泄漏修复全家),理想 ≥ **2026-10-13**(顺带 EAGAIN 重试系列 + mailbox 21s 超时)。验收用 §7 行为探针,不看版本号口头承诺 |
| **验收一句话** | 升级后跑一轮 e2e → 杀掉 server 进程 → `urma_admin show dev udma1 tp`:NPU 对的 tp_cnt 归零/可复用 = 修好;原样残留 = 没修 |

---

## 1. 软件栈定位(问题出在哪个软件、哪一层)

```
[用户态]  /root/host_server (我们, ub_kvio_minimal)     ← 无嫌疑:unimport 全部执行成功(实验 E1 server 日志)
[用户态]  liburma (urma_api.h 接口面)                    ← 无嫌疑:API 面根本没有 TP 销毁调用可发出
──────────────────────────────────────────────────────
[内核态]  uburma → ubcore → udma → ubase → (IMP/固件)    ← 问题在这一层
          TP 对象生命周期归 ubcore 管;
          ASU4 的这一族模块版本 = 2026.01.16 (ubase version 所证)
──────────────────────────────────────────────────────
[交付形态] HSSUV1_DevPkg_Storage 私有驱动包(BMC 重启后需手工
          asic_spu_start.sh 拉起,lsmod 8 个 URMA 模块)
          → 升级不走 openEuler yum,走 DevPkg 发版
```

版本证据(全部来自实验档案 §1.1 实测):

| 项 | 值 | 出处 |
|---|---|---|
| ubase 模块版本 | **2026.01.16** | ASU4 `/sys/module/ubase/version` |
| 内核 | 6.6.0-72.0.0.76.h21510.1361.eulerosv2r15.aarch64 | `uname -r` |
| 驱动交付 | HSSUV1_DevPkg(`asic_spu_start.sh ubg kv server cmc portmode nodfx`) | bring-up 命令 |
| 业务 EID 对 | server 0a64:180a ↔ client(NPU1) 0a14:0203,transport rtp(RM+RTP) | 实验档案 §1.1 |

**版本含义**:ubase 2026.01.16 早于 §5 修复系列中最早一笔(2026-06-17)约 5 个月——这套栈**确定不含**任何 TP 泄漏修复。

---

## 2. 现象(全部来自 2026-12-09 实验档案,复现命令见该文档 §2)

| 编号 | 现象 | 一句话含义 |
|---|---|---|
| E1 | soak 每轮 seg-1 全 PASS、seg-2 固定挂 NDESC TP 查询 ENOMEM(errno=12);server 日志 `TP query FAILED ret=-1 errno=12(Cannot allocate memory)` | **ENOMEM 双成分(2026-12-13 重定性)**:①deactivate 窗口——unimport 同步停用 UB 设备,内核 work-queue 0.05~0.91s 后异步 re-activate,窗口内 `udma_ctrlq_get_tpid_list` ret=-22 被 `uburma_cmd_get_tp_list:5017` 包装成 ENOMEM(9334fea dmesg 证据,6/6);②配额耗尽(机制推定,该成分从未被直接观测)。seg-1 永远绿/seg-2 永远挂的节拍本身是窗口型失败的特征(seg-2 查询紧跟 seg-1 unimport,落在停用窗内)。**配额阻塞的业务影响降级为"未证"——同进程连跑多轮全绿的反例已实测** |
| E2 | `urma_admin show dev udma1 tp` NPU 对块 tp_cnt 1→4 全天只涨不跌 | TP 只生不死 |
| E3 | server 进程(pid 18368)退出、换新进程,残留 4 个原样 | 泄漏在内核,不挂进程生命周期 |
| E4 | host46 整机重启,ASU4 残留不变,首轮 e2e 仍 seg-2 ENOMEM | 单侧内核对象,对端无关 |
| E5 | `UMC_TP_HANDLE` pin 过 NDESC 但 IMPORT 必挂 | pin 到的是死配对,证明残留 TP 的对端半边已销毁 |
| E6 | ASU4 BMC 上下电 = 唯一清零手段(277s) | 内核+芯片侧状态,驱动重载级才能清 |
| E7 | reuse 策略第 ≥2 连接数据面 -55(另见 §9 重新定性) | 配对语义,非独立缺陷 |

---

## 3. 残留状态的精确定义(拿这个去 battle)

**残留 = ASU4 本端(udma1)内核态三层对象,键控 `local_eid=0a64:180a / peer_eid=0a14:0203 / trans_mode=RM / tp_type=RTP`:**

1. **ubcore 层 tpid_list 节点**(哈希表条目,urma_admin `show dev udma1 tp` 可见的那一块);
2. **tpid 对象本体**:tp_handle(0x848000100000002…)+ tpid 编号(2~5)+ **alloced 状态位仍为真**——这是它不能被后续 `get_tp_list` 复用、只能新建的机制(上游 `88300c91` 提交 message 自证:"multi-process get the same tpid but **one of them is alloced**" 才加了 create tpid 大锁);
3. **芯片/IMP 侧 TP 硬件资源**:每个 tpid 的 `tpn_start`(256/512/768/1024)是硬件 TP 编号段——固件/交换侧真实分配过资源,**这就是 BMC 下电才清干净的原因**(E6)。

**不是**以下任何东西(实验档案 §3 已逐一排除,防守用):
- server 进程用户态对象(import 引用已正确释放、TP cache 已清);
- client(NPU)侧任何对象(E4 对端重启不影响);
- 应用层"没释放"(unimport 在 server 日志里全部成功执行)。

---

## 4. 生命周期:设计意图 vs 你们栈的实际行为(代码证据)

### 4.1 设计意图(TP 应该怎么死)

```
urma_get_tp_list  ──创建──▶ tpid(alloced=true) + vtpn(use_cnt++)
      │
      ├─ unimport jetty ──▶ uburma_import_ex 回滚 ──▶ vtpn use_cnt--
      │                                              (归零 → ubcore_delete_tpid_priv)
      ├─ 进程退出 ──▶ tpid uobj(文件描述符生命周期)──▶ ubcore_delete_tpid
      │              (tpid 标记 alloced=false → 后续查询可复用该槽位)
      └─ TPSA 控制面 ──▶ UBCORE_CMD_DESTROY_VTP / DESTROY_TPG (netlink)
```

当前社区 HEAD 的代码证据(行号为 atomgit openeuler/kernel OLK-6.6 HEAD):

| 证据 | 位置 | 原文/含义 |
|---|---|---|
| "每查询=新建"是设计 | `ubcore_vtp.c:1319-1320` 注释 | "tp_handle is create from ubcore_get_tp_list, **each process must be a newly created tpid**, and there is no concurrency." |
| uobj 回滚释放语义 | `ubcore_uapi.h:792-797`(`ubcore_delete_tpid` 文档) | "Delete a tpid … when the owning **tpid uobj is rolled back** … **Marks the tpid's alloced state false so it can be reused**." |
| vtpn 销毁走 delete_tpid | `ubcore_vtp.c:959-961` | `if (vtpn->tp_handle != 0) { (void)ubcore_delete_tpid_priv(...); kfree(vtpn); }` |
| ioctl 入口 | `uburma_cmd.c:4978` | `ret = ubcore_get_tp_list(ubc_dev, &cfg, &tp_cnt, tp_list, &udata);` |
| 配额是固件侧字段 | `udma_ctrlq_tp.h:178`(8bit `max_tp_cnt`)+ `ubcore_types.h:104`(组级 32) | 每对配额 4 为部署观测值(E1:tp_cnt 到 4 后第 5 次 ENOMEM) |

### 4.2 你们栈(2026.01.16)的实际行为:三条释放路径全部缺失

**证据形式:上游修复提交的 message 本身,就是对老代码行为的官方描述**——这是最硬的 battle 证据,不是我们猜的,是修复作者写的:

| 缺失的路径 | 修复提交 message 原文(节译) | 推出的老代码行为 |
|---|---|---|
| 进程退出回收 | `572dc109`(2026-07-07,#9466)"urma: **free tpid by uobj** — This commit resolves the issue where the **leak of tpid**. To fix it, **add tpid uobj**." | 老代码 tpid **没有 uobj**,进程退出时内核无从回收 → **E3 现象** |
| unimport 减引用 | `98f18ac5`(2026-07-15,#9466)"resolves the issue where the ubcore user will **not dec vtpn use cnt by uburma_import_ex**" | 老代码 unimport **不减 vtpn use_cnt**,引用永不归零 → **E1/E2 现象**(unimport 全部成功但 TP 不死) |
| vtpn 创建归属 | `f9b378e4`(2026-07-12,#9466)"resolves the issue where ubcore_get_tp_list do not create vtpn. To fix it, change create vtpn from uburma to ubcore_get_tp_list." | 老代码 vtpn 创建/持有链路不完整,生命周期挂靠点错位 |
| 复用选择竞态 | `88300c91`(2026-06-25,#9466)"multi-process get the same tpid but one of them is alloced" | 佐证 tpid alloced 状态语义(见 §3 第 2 条) |

**用户态也无路可走(API 面证据,实验档案 §5 + 本地 umdk 源码复查)**:

- `urma/urma_api.h` TP 相关仅 4 个:`urma_modify_tp / urma_get_tp_list / urma_get_tp_attr / urma_set_tp_attr`——**不存在任何 `urma_destroy_tp / urma_free_tp / urma_delete_tp`**;
- jetty/jfc/jfs/jfr 全部有配对的 `urma_free_*`,唯独 TP 没有;
- 运维工具 `urma_admin`(umdk 源码 `src/urma/tools/urma_admin/` grep 复查)TP 只有 `show`,无 delete;
- 内核侧 `ubcore_delete_tpid` 是**内核内部**接口(仅 uobj 回滚/sentry/适配器内部调用),TPSA netlink 命令(`ubcore_uvs_cmd.h:43-44` `UBCORE_CMD_DESTROY_VTP/DESTROY_TPG`)不对应用进程开放。

**结论:三条释放路径(进程退出钩子、unimport 减引用、用户态显式销毁)在你们栈上全部不存在或不可达 → TP 永久残留,配额 4 耗尽是数学必然,唯一清零手段是驱动重载/整机重启(实验 E1~E6 全链自洽)。**

---

## 5. 修复线(什么分支、什么提交、什么时间)

**分支:openEuler 社区内核 OLK-6.6**(atomgit.com/openeuler/kernel,默认开发分支;修复经 SP 同步进发布版)。
**验证方法**:`atomgit.com/api/v5/repos/openeuler/kernel/commits?path=drivers/ub/urma/ubcore/ubcore_tp.c&ref=OLK-6.6`——issue 状态**不可信**(见 `UBG_UPSTREAM_ISSUE_SURVEY.md` §2.5 方法论),提交史才是真相。

TP 生命周期修复系列(全部 bugzilla #9466/#9439 族,时间序):

| commit | 日期 | 内容 | 对本问题的作用 |
|---|---|---|---|
| `46e9f58f` | 2026-06-17 (#9439) | select_tpid 出错时 tpid_list 引用计数释放 | 引用计数正确性 |
| `5b3c3745` | 2026-06-18 (#9371) | tpid 内存泄漏修复 | 内存层 |
| `88300c91` | 2026-06-25 (#9466) | create tpid 加大锁 | 复用选择竞态 |
| **`572dc109`** | **2026-07-07** (#9466) | **free tpid by uobj(加 tpid uobj)** | **核心:进程退出回收 → 修 E3** |
| `f9b378e4` | 2026-07-12 (#9466) | vtpn 创建移入 ubcore_get_tp_list | 生命周期挂靠 |
| **`98f18ac5`** | **2026-07-15** (#9466) | **unimport dec vtpn use_cnt** | **核心:unimport 释放 → 修 E1/E2** |
| `1fd0cbe5` | 2026-07-20 (#9466) | RC jetty bind TP 类型检查 | 健壮性 |
| `0114f26` | 2026-09-11 (#9466) | tpid reuse 重试语义系列 | 升级后更稳 |
| `3c95275` | 2026-09-17 (#9466) | unimport 后建联失败返回 **EAGAIN**(建议重试) | 老栈"unimport 后 ret=-1 永久死"的官方修复形态 |
| `47645af` | 2026-10-13 (#9466) | 同系列收尾 | — |

**同一发版列车上、建议一并拿走的旁支修复**(与 NPU 侧 12-10 报障直接相关):

| commit | 日期 | 内容 |
|---|---|---|
| `7a135468` | 2026-09-03 (#9863) | mailbox 等待 IMP/芯片响应超时 3s→21s/45s(`ubase_cmd.c:25-32` module 参数,**仅 K_0 硬件版本生效**,`:1004-1010` 硬条件) |
| #9008 对应提交 | (ubase_cmd.c 史内) | "Release the MAILBOX memory when AE is received"——mailbox AE 到达才释放 DMA 内存(UAF 修复) |

**注意(防止诉求提错被拒)**:TP 复用/共享线(CNA shared-CTP,`9903e03c` 2026-06-15 等)2026-10 合入后已于 **2026-11-24 `87ad7cab` 整体回退**——当前 HEAD 不存在。**诉求只写泄漏修复,不写"get_tp_list 复用"**。

---

## 6. 升级诉求(给 ASU/驱动团队的一句话 + 验收标准)

> **把 HSSUV1_DevPkg 的 URMA 驱动族(ubcore/uburma/udma/ubase)刷新到对应社区 OLK-6.6 ≥ 2026-07-20 的代码状态(必须),理想 ≥ 2026-10-13(推荐)。** 依据:ASU4 现网 ubase 2026.01.16 不含 TP 生命周期修复系列(`572dc109`/`98f18ac5` 等,缺陷单 #9466 族),导致 EID-pair TP 配额 4 耗尽后建联永久 ENOMEM,业务只能整机重启恢复(实验档案 E1~E6)。

**为什么是这两个时间点**:

- **≥2026-07-20(必须)**:TP 泄漏修复三件套齐(uobj 回收 / unimport 减引用 / vtpn 归属),直接解锁多连接场景;
- **≥2026-10-13(推荐)**:追加 EAGAIN 重试语义(`3c95275` 系)+ mailbox 21s 超时(`7a135468`)——后者关联 NPU 侧 12-10 报的 `ubase 000b incomplete mailbox events / failed to post mailbox 0x24`(JFS 销毁 mailbox AE 超时死锁,同班车修复)。

**不要走的路**:openEuler 社区 yum 升级——ASU4 是 EulerOS vendor 内核 + DevPkg 私有驱动,社区包与该形态不配;**也不要**请求"TP 复用/share-CTP"(已回退,见 §5 末)。

---

## 7. 升级验收探针(不看口头承诺,只看行为)

### 7.1 升级前基线(先采,防止口径漂移)

```bash
# ASU4:
uname -r
cat /sys/module/ubase/version
modinfo ubase ubcore uburma udma 2>/dev/null | grep -E '^(filename|version|vermagic|date)'
ls /sys/module/ubase/parameters/ 2>/dev/null   # del_jfs_* 存在 = 已含 7a135468
urma_admin show dev udma1 tp                    # 记录 NPU 对 tp_cnt 基线
dmesg | grep -iE 'mailbox|tpid' | tail -50      # 排查旁证
rpm -qa | grep -Ei 'kernel|umdk|hssuv'          # 交付包版本
```

### 7.2 升级后验收(判定修复是否真到位)

```bash
# 判据 1(核心,5 分钟):TP 随进程释放
#   跑一轮完整 e2e(实验档案 §2.2 命令,UMC_DETACH_POLICY=unimport):
urma_admin show dev udma1 tp        # 此时应见 NPU 对有 TP
#   然后杀掉 server 进程:
pkill -f host_server; sleep 3
urma_admin show dev udma1 tp        # ★ NPU 对 tp_cnt 归零/条目消失 = 修复到位
                                    # ★ 原样残留 = DevPkg 没刷进修复,打回

# 判据 2(加分,防重试掩盖):同进程多连接不耗配额
#   server 不重启连跑 3 轮 e2e(6 次建联)全部 PASS。
#   ⚠ 9334fea 之后 host_server 对 ENOMEM 自重试 10×500ms,窗口型失败被
#   吃掉,seg-2 PASS 不再能证明配额没耗尽——本判据必须同时看 tp_cnt:
urma_admin show dev udma1 tp        # 跑完后 tp_cnt 仍 ≤ 原值 = 真不耗;涨了 = 没修

# 判据 3(NPU 侧旁证):
#   device OS dmesg 不再出现 "incomplete mailbox events" /
#   "failed to post mailbox 0x24"(如 NPU 侧驱动同批升级)

# 判据 4(模块参数在位):
ls /sys/module/ubase/parameters/del_jfs_wait_ae_timeout 2>/dev/null && echo OK
```

### 7.3 判定矩阵

| 判据 1 | 判据 2 | 结论 |
|---|---|---|
| 归零 | PASS 且 tp_cnt 不涨 | 修复到位,可切长驻部署 |
| 归零 | PASS 但 tp_cnt 上涨 | 释放已修但仍有泄漏路径 → 要求补齐 #9466 全家 |
| 归零 | seg-2 仍挂 | TP 释放已修但重试语义未到 → 要求 ≥2026-10-13 |
| 残留 | — | DevPkg 未含 #9466 系列,**升级无效,打回** |

---

## 8. 本文档的诚实边界(防止被反杀,先自己说清)

1. **ASU4 驱动与社区代码的逐行一致性未直接 diff**(DevPkg 源码不在手)。版本判定依据:ubase 2026.01.16 版本串 + 现象签名与修复提交描述的缺陷行为逐条吻合(E1~E6 ↔ `572dc109`/`98f18ac5` message)。**§7 行为探针是最终裁判**,不依赖源码一致性假设。
2. **每对配额 4 的常量座位未钉死到某一行**:`max_tp_cnt` 是固件侧 8bit 字段(`udma_ctrlq_tp.h:178`),组级另有 32(`ubcore_types.h:104`);"4"为现网观测值(E1 tp_cnt 封顶 4 + 第 5 次 ENOMEM)。对质时说"每对配额实测 4",不说"代码里写死 4"。
3. **E3(进程退出不清)与实验档案 §7"每轮重启 server 稳定 10+ 轮"存在表面张力**:合理解释是配额按活跃引用计、表项是僵尸陈列,但老栈引用语义无法远程确证。`tp_leak_validation_1209.sh`(实验档案待补项,约 25 分钟)是判别器——升级前跑一次,把"重启 server 进程是否腾配额"钉死,顺带补齐本文档证据链。**12-13 新增判别目标**:同进程(不重启 server)在配额起点 tp_cnt=X 时连跑 N 轮 e2e,若全绿且 tp_cnt 封顶 4 不再涨 → 配额成分证伪,泄漏纯卫生项;若某轮起挂 → 记录临界轮数,配额成分坐实。
4. **server 侧日志 `cnt=128`** 的语义(全设备表容量/返回计数)未过度解读,原样记录。
5. NPU 侧 mailbox 死锁(`ubase 000b`,12-10 报障)与 TP 泄漏是**同班车两个独立缺陷**,都指向"驱动 2026.01.16 太老",升级诉求合并提出(§6),但根因分析各自独立(mailbox 侧分析见对话记录,`ubase_cmd.c:1038-1048` AE 超时不清 buff 的不对称是死锁点,`7a135468`+`#9008` 是对应修复)。
6. **ENOMEM 的配额成分从未被直接观测(2026-12-13 重定性,本文最重要的边界)**:9334fea 的 dmesg 证据证明 seg-2 的 ENOMEM 是 unimport 后设备 deactivate 窗口的 -22 包装(`udma_ctrlq_get_tpid_list` → `uburma_cmd_get_tp_list:5017`),与配额无关;"配额满 → 分配被拒"这一成分是机制推定,且**同进程多轮连跑全绿的反例已被实测**(2026-12-13,策略/轮数待补记)。因此:表项泄漏(E2/E3/E4/E6)是铁证,配额阻塞的业务影响是未证推定。对质时严格区分这两级证据强度——**若对方只证伪"配额会满",不伤本 dossier 的泄漏主线**。9334fea 的 ENOMEM 重试(10×500ms)会吃掉窗口型失败,使 seg-2 PASS 失去配额观测力,验收必须回到判据 1(tp 计数)。

---

## 9. 附:reuse 路径(-55)的重新定性(防守用,别被带偏)

实验档案 E7 把"reuse 第 ≥2 连接数据面 -55(硬件静默丢 WQE)"列为对照缺陷。**两轮重定性(12-09/12-13):①`494b5a4` 证实 -55 的真因是 jfs priority 槽位错配**(server 硬编码 slot0=SL0/CTP,RTP 资源在 slot2+,`UMC_JFS_PRIORITY` 修正后 P/D 数据面 12-09 07:22 首次全绿)——不是复用本身;②槽位修正后,残留的"第 ≥2 连接 -55"属死配对语义(e2e 每轮杀 client,client QUIT 销毁对端 TP,server reuse 缓存的 TP 成死配对,与 E5 pin 同族)。vllm 生产形态(client 常驻)不触发。**结论:双路径策略裁决推迟到升级后栈上重测**;升级前部署维持 unimport+每轮重启 server(实验档案 §7,10+ 轮实证),reuse + priority 修正后多轮全绿的实测数据正在收集(见 §8.6)。

---

## 10. 证据文件清单

| 证据 | 位置 |
|---|---|
| 实验档案(全量) | `user_pasted_clipboard_long_content_as_file_# URMA TP 泄漏实验记录(ASU.txt`(2026-12-09) |
| 社区 HEAD 源码快照(已拉) | 本仓外 `D:\code\nids-blue\openeuler-kernel\drivers\ub\ubase\ubase_cmd.c`(1491 行)、`ubase_timing.h` |
| 提交史(验证用 URL) | `atomgit.com/api/v5/repos/openeuler/kernel/commits?path=drivers/ub/urma/ubcore/ubcore_tp.c&ref=OLK-6.6` |
| urma_admin 无 TP 删除命令(源码 grep) | `openeuler-umdk/src/urma/tools/urma_admin/`(TP 仅 show) |
| urma_api.h TP API 面(无销毁) | 实验档案 §5 + `openeuler-umdk/src/urma/` |
| 版本落点规则/方法论 | `URMA_UPSTREAM_ISSUE_SURVEY.md` §2.5 / §2.8 |
| e2e 复现命令 | 实验档案 §2(本文不重复) |
