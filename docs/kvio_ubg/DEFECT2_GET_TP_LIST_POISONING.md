# 缺陷二根因分析:上游证据链与诊断决策树

> **⚠ 2026-12-13 状态更新(重要,读本文前先看)**:
> 1. **机器侧证据改写了问题定性**:9334fea 的 dmesg 证据(unimport → ubase
>    同步 deactivate 设备 → work-queue 0.05~0.91s 后 re-activate → 窗口内
>    TP 查询 `udma_ctrlq_get_tpid_list` ret=-22 → 包装成 ENOMEM)说明
>    "unimport 后查询失败"存在**已观测的窗口机制**;ASU4 上"永久 ret=-1"
>    与"窗口失败"的边界尚待判别(老栈 re-activate 是否亚秒级未知)。
>    本文的 C1/C2/C3 候选模型仍成立,但 C1 的实证形态已从"假说"升级为
>    "同族机制已被 dmesg 观测,仅时长未定"。
> 2. **同进程多轮连跑全绿的反例(12-13 实测)**:在有 9334fea ENOMEM
>    重试(10×500ms)的 host_server 上,unimport 策略同进程多轮 e2e
>    不再复现 seg-2 必挂——窗口型失败被应用侧吸收。原始 P0 复现(无重试、
>    零 IO probe)不受影响。
> 3. 相关文档已归档改名:本文 = 原 UBG_DEFECT2_ROOT_CAUSE_ANALYSIS.md;
>    上游调查 = URMA_UPSTREAM_ISSUE_SURVEY.md;ASU4 泄漏对质文档 =
>    ASU4_TP_LEAK_DOSSIER.md(均在 docs/kvio_ubg/)。
> 4. 本文档保留原始分析框架(证据链、决策树、升级实验规则),作为
>    机理档案;**当前状态与验收以 ASU4_TP_LEAK_DOSSIER 为准**。

日期:2026-12-13。依据:URMA_UPSTREAM_ISSUE_SURVEY.md(同日 commit
历史二次核实版)中的上游事实。本文只做一件事——把"缺陷二"放进上游
证据链,给出可执行的诊断路径。上游事实已逐笔核实(commit 为准),
本文的推断部分全部标注【推断】。

## 1. 问题陈述

**缺陷二(P0 裁决,4/4 设备,零 IO 复现,确定性)**:协同握手第一轮
干净(TD_ACK 正常),但活进程内执行 `urma_unimport_jetty` 后,
同进程对该 EID 的 `urma_get_tp_list` **永久 ret=-1**,仅服务器进程
重启可恢复。

三个必须回答的子问题:

- Q1:这是已知的上游缺陷吗?——部分是(见 §3)。
- Q2:升级 liburma + 内核模块能治好吗?——取决于机器内核构建日
  (见 §5 决策树)。
- Q3:治不好怎么办?——reuse 路径本来就是答案(见 §7)。

## 2. 上游事实底座(全部经 commit 历史核实,2026-12-13)

| 事实 | 证据 | 日期 |
|---|---|---|
| F1 unimport 后立即 reuse 失败是官方确认缺陷;修复=回 EAGAIN 劝重试 | `3c95275`(ubcore_jetty.c,bugzilla #9466):"first tpid unimport when reuse tpid unlock, causing reuse tpid failure. To fix it, add EAGAIN error code to user to advice retry." | 2026-09-17 |
| F2 同系列另两笔:import 失败悬挂(vtpn 双实体管理)与多进程重复释放 vtpn | `0114f26` 2026-09-11(移 tpid uobj detach 到 import 前并加回滚);`47645af` 2026-10-13(仅第一个进程释放) | 2026-09~10 |
| F3 JETTY 的 unimport 失败路径 UAF 至今未修(JFR 版有 mutex_init 回滚,JETTY 版没有) | #9907(open,报告于 2026-09-10)+ jetty.c 9 月后 5 笔 commit 无一相关;源码对照佐证(证据注意:contents API 取样被截断,JFR 失败路径的 mutex_init 回滚已在样本中见到,JETTY 版的缺失由 issue 描述 + 样本负证佐证,非全文逐行) | 未修 |
| F4 get_tp_list 异常分支泄漏内核引用已修 | #9439(closed,2026-06-17) | 2026-06-17 |
| F5 get_tp_list 慢回调告警已修;旧内核对"查询异常阻塞"完全静默 | `4f6175b`(ubcore_tp.c,#10271) | 2026-11-06 |
| F6 TP 复用是官方特性路线(动机:TP 占用内存大必须复用) | `7a5fb4d` 2026-04-14(#8875,share TP for RM mode);CNA 复用 2026-10 合入后 2026-11-24 又整撤(`87ad7cab`) | 2026-04~11 |
| F7 修复全合 OLK-6.6 dev 线,发布靠 SP sync(SP4/SP3 2026-12-07 仍在收 urma 修复) | branches API + SP 分支 tip commit | 持续 |

issue 状态不可信的教训(实证 #9466:open 但修了三笔)——本文所有
"修没修"以
`atomgit.com/api/v5/repos/openeuler/kernel/commits?path=<文件>`
为准。

## 3. 缺陷二的根因候选模型排序

| 候选 | 机制 | 与我们的复现吻合度 | 状态 |
|---|---|---|---|
| **C1:#9466 交互缺陷(F1/F2)** | unimport 使 tpid 的锁/引用进入坏状态,后续 reuse/查询路径碰撞 | 部分吻合:同进程、unimport 后、查询/建联失败、重启恢复。**不吻合点:我们观测的是 get_tp_list 枚举死,F1 描述的是 reuse 失败(import/bind 层)** | 仅老内核(2026-09-17 前)成立;修复后应表现为 EAGAIN |
| **C2:#9907 JETTY UAF(F3)** | unimport 失败路径 tjetty 半死(锁已毁对象仍在),后续操作碰死锁 | **不吻合点:我们的 unimport 是成功的(TD_ACK 发出去了)**;该缺陷走失败路径。但注意:用户态看到成功≠内核 hw 层完全干净,【推断】半失败(unimport 返回 0 但底层资源未全清)可能同型 | 任何当前版本(未修) |
| **C3:设计语义(枚举依赖活 import 上下文)** | get_tp_list 的实现按当前进程的 import 关系过滤/授权,拆掉即查不到——不是 bug 是规格 | 完全吻合确定性+重启恢复+无内核报错。与 F5 呼应:旧内核查询失败本来就静默,无从分辨 | 无法从外部证伪,只能靠行为探针 |
| C4:#9439 ref 泄漏(F4) | 异常分支引用泄漏→对象永不释放 | 不解释"立即 ret=-1"(泄漏是慢性病,不是急性死) | 已修,仅作 TP 表膨胀旁因 |

【推断】C1/C2/C3 不互斥:C1 在老内核上可能是第一层死因,C3 作为
底层语义在任何版本上兜底成立。**区分它们的钥匙是错误码与内核日期**。

## 4. 错误码判别法(裁定实验的升级观测项)

F1 的修复语义是"回 EAGAIN 劝重试"。这意味着:

- **unimport 路径第二轮失败时,精确记录失败调用的返回码与 errno**
  (host_server.c 的 TP query FAILED 日志已同时带 `ret=%d` 和
  `errno=%d(%s)`,errno 在调用点捕获,防后续 clobber)。
  - **ret 或 errno 出现 EAGAIN(11)** → 内核带 F1 修复,#9466
    语义,客户端改成"收到 EAGAIN 即退避重试"就能活——unimport
    回收路径在该内核上**可用**(这是四 TP 吞吐的活路);
  - **ret=-1 且 errno 无信息(0 或与调用无关)** → 不是 #9466
    语义,落入 C2/C3:换内核侧探针(下条)。
- **透传性注意【未验证假设】**:liburma 是否把内核的 -EAGAIN 透传
  成 errno/返回码,没有公开规范背书;umdk #971(unimport 失败无
  错误码上报)证明这条链的错误码上报曾被打断过。所以判据是
  "ret 与 errno **任一**出现 EAGAIN 即算 C1 信号",两者都哑 →
  不能下结论,靠 dmesg 兜底。
- 补充观测:`dmesg` 里查 `ubcore_log` 关键字。判读规则:**失败
  时刻有内核 err 日志** → 拒绝发生在内核层且内核知情(带日志行号
  提单,C2 方向优先);**dmesg 完全静默** → 拒绝大概率发生在
  liburma/进程上下文层(C3 倾向,枚举依赖活 import 上下文)。
  F5 合入后(内核 ≥ 2026-11-06)慢查询另有 warn_rl,静默判读
  不受影响(慢≠失败)。

## 5. 诊断决策树(按机器 `uname -r` 构建日切分)

```
采 uname -r + rpm -qa | grep -E 'kernel|umdk'
        │
        ├─ 内核构建 < 2026-09-17(不带 F1/F2,如 SP3 线 6.6.0-145.0.7.138)
        │     缺陷二第一嫌疑 = C1(#9466 交互缺陷)
        │     → 行动:当前栈跑完双路径裁定(留基线,预期 unimport 路径
        │       第二轮挂);然后升 SP4+ 重跑同一裁定
        │     → 若升级后失败变成 EAGAIN:确诊 C1,客户端加 EAGAIN
        │       退避重试,回收路径复活
        │     → 若升级后仍硬死:进入下一分支
        │
        ├─ 内核构建 ≥ 2026-09-17(带 F1/F2;F3 始终不在)
        │     (≥ 2026-11-06 的构建另带 F5 慢查询告警,不影响判读)
        │     缺陷二嫌疑 = C2(#9907 UAF)或 C3(语义)
        │     → 行动:失败时刻抓 errno/ret + dmesg(§4 判读规则);
        │       dmesg 有 err → 内核层拒绝,按日志行号提单
        │       (C2 方向优先,#9907 机制描述可用);
        │       dmesg 静默 + 错误码哑 → C3 方向,接受语义,
        │       reuse 是唯一稳态
        │
        └─ 任何分支:reuse 路径 3 轮全绿 + ref 计数稳定
              → 缺陷二在 reuse 形态下不存在,双路径裁定完成
```

注意:构建日 ≥ 合入日只是"可能在 dev 线",是否真进了你那个 SP
包要看 sync 记录(§2 F7);**最终以行为探针(errno + dmesg)为准,
不以日期为准**。

## 6. 升级实验设计(如果决定升)

1. **顺序铁律**:先当前栈基线,后升级对照——升级必须发生在当前栈
   双路径裁定完成之后,否则销毁对照证据(#9439 是否命中、unimport
   是否还配额,升完永远测不到)。
2. **同一命令回归**:升级后跑同一 `teardown_smoke --case data
   --rounds 3`(两种 `UMC_DETACH_POLICY`),逐轮记录:TP 数、
   **ref 计数**、失败 errno、dmesg。
3. **配套**:liburma(umdk-urma-lib)与内核(kmod/kernel rpm)
   **必须同批换**——接口语义在漂移(#9210/#9432 两条适配 issue
   为证),错配的崩法会污染实验。
4. **升级后的期望值管理**:kmod 重载 = TP 表清零 + 上下文重建,
   短测全绿是重置假象,不足为据;判定只看第二轮起的稳态行为。

## 7. 与双路径裁定的合并结论

- **reuse 路径地位上升**:F6 官方路线就是复用;C3 若成立,reuse
  是唯一稳态;C1 若成立(老内核),reuse 绕开交互缺陷面。三条路
  都指向 reuse。
- **unimport 路径的地位也变了**:它不再是"待处死的遗留",而是
  C1/C2/C3 的**判别探针**——errno/ret、dmesg、升级前后行为差,
  全部从它身上读出来。四 TP 吞吐若要靠逐连接回收,C1 确诊+客户端
  EAGAIN 重试是最直接的活路(F1 修复语义直接支持);前提是
  liburma 真的把 EAGAIN 透传到用户态(§4 透传性注意)。
- **多 TP 协议(P4)不受任何候选影响**:无论根因是哪个,
  DESC/IMPORT 单句柄、缓存单条目的协议改造都要做——上游修复合入
  不改变"4 TP/连接 = pair 配额全占"的算术。

## 8. 风险与未闭合项(诚实清单)

- C1 与我们的症状**不是逐字匹配**(reuse 失败 vs 枚举死),
  映射靠【推断】:同进程 unimport 后的坏状态可能同时打两条路径。
  errno 探针就是为证伪它设计的。
- **liburma 的错误码透传性未验证**(§4):若 EAGAIN 到不了
  用户态,C1 的判定信号就只剩升级前后行为差 + dmesg,判别力
  下降一档。
- C3(设计语义)无公开文档背书,只能行为排除;若成立,它没有
  issue 可报,只有绕(reuse)。
- 用户态成功 ≠ 内核 hw 层全清(C2 的半失败形态)是【推断】,
  需 dmesg 佐证。
- share_tp"合了又撤"(F6)警示:复用语义本身跨版本不稳,
  裁定结论要绑定内核版本记录,升栈必须重跑。
- 我们从未拿到验证机的 `uname -r`/rpm 清单——本文决策树的输入
  尚未采集。这是下一步第一优先级。

## 9. 引用

事实细节、检索方法、全部链接见
[URMA_UPSTREAM_ISSUE_SURVEY.md](URMA_UPSTREAM_ISSUE_SURVEY.md)(docs/kvio_ubg/,已归档改名)。
本机缺陷二原始裁决见用户侧 P0 分析文档与 UBG_DESIGN_NOTES.md 12-08 条目。
