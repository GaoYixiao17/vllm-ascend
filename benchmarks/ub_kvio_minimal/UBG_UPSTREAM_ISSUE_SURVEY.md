# UB 上游 issue 调研:get_tp_list / unimport / 设备级故障

调研日期:2026-12-13(同日二次核实:issue 状态不可信,已升级为
commit 历史核实,见 §2.5)。目的:为 KVIO UB-G 缺陷二(unimport 后
同进程 `urma_get_tp_list` 永久 ret=-1,重启才恢复)找上游佐证,并回答
"get_tp_list 出错导致整机出错"是否有公开先例。结论与裁定实验
(`UMC_DETACH_POLICY` 双路径,见 UBG_DESIGN_NOTES.md 12-08 条目)直接挂钩。

## 0. 一句话结论

**没有任何公开 issue 把 get_tp_list 失败直接连到整机故障**;但拼图成立,
且比第一版结论更强:

- get_tp_list 异常分支的引用计数泄漏已修(#9439,2026-06);
- **unimport↔reuse 交互缺陷在 dev 线修了一整轮(#9466 系列,2026-09~10
  三笔合入),其中 `3c95275` 修的正是"第一次 tpid unimport 之后 reuse
  失败"——用户当年"unimport 之后建联失败"的官方形态,修法是回
  EAGAIN 让用户态重试**;
- 仍然真没修的:#9907(unimport mutex UAF)、#9509(reuse 忙等)、
  #8971(udma get_tp_list)——经 commit 历史复核确认;
- 内核 TP 复用是 2026-04 起的特性级开发(share TP for RM mode,
  #8875),官方动机明写"TP 资源占用大,需要复用"——reuse 策略与
  官方路线同向。

## 1. 范围与方法

| 渠道 | 结果 |
|---|---|
| GitHub 全站 issues API(`ubcore_get_tp_list`/`urma_get_tp_list`/`get_ub_tp_list` 精确词) | 0 命中,华为 UB 栈不在 GitHub |
| Gitee openEuler(已迁出,残留) | 仅旧 issue(IDCSXO=AtomGit #10 等) |
| **AtomGit openeuler/kernel** | 171 条 ubcore 相关 issue,TP 系多条 |
| **AtomGit openeuler/umdk**(urma/udma 用户态) | unimport 毒物聚集地 |
| **AtomGit openeuler/ubs-comm**(UB 服务通信栈) | 317 条,多 client 场景 |

接口名澄清:kernel 层 `ubcore_get_tp_list`,urma 层 `urma_get_tp_list`,
dfx 工具 `urma_admin show dev <dev> tp`。kernel 仓默认分支是
**OLK-6.6**(master 是 2022 年 README 壳,别引用)。

## 2. 版本-时间线总览

| issue | 仓 | 报告 | 状态(issue) | commit 级核实(OLK-6.6 dev) | 报告环境 |
|---|---|---|---|---|---|
| [#9439](https://atomgit.com/openeuler/kernel/issues/9439) get_tp_list 异常分支未释放引用计数 | kernel | 2026-06-17 | closed | 已修(状态机走完,可信) | 24.03-SP4,kernel 6.6.0-156.0.0.146 |
| [#10271](https://atomgit.com/openeuler/kernel/issues/10271) TP 回调超时/失败告警不可见 | kernel | 2026-11-06 | closed | **已修,`4f6175b` 2026-11-06 合入 ubcore_tp.c** | 20.03-SP4/22.03-SP4/24.03-SP1/SP3/SP4 |
| [#9466](https://atomgit.com/openeuler/kernel/issues/9466) flushdone reset 态报错 + RC bind tpid 校验 | kernel | 2026-06-23 | **open** | **实际修了三笔:`0114f26` 2026-09-11、`3c95275` 2026-09-17、`47645af` 2026-10-13(见 §2.6)** | 24.03-SP3,kernel 6.6.0-145.0.7.138 |
| [#9907](https://atomgit.com/openeuler/kernel/issues/9907) unimport 先 mutex_destroy,hw 失败后 UAF | kernel | 2026-09-10 | open | **真没修**:jetty.c 9 月后 5 笔 commit 无一相关 | 24.03-SP4,kernel 6.6.0-159.4.1.151+64k |
| [#9509](https://atomgit.com/openeuler/kernel/issues/9509) 复用TP 等待用 usleep_range 拖慢建链 | kernel | 2026-06-30 | open | **真没修**:ubcore_tp.c 历史无 wait 重构 | 24.03-SP4,kernel 6.6.0-159.4.1.151+64k |
| [#8971](https://atomgit.com/openeuler/kernel/issues/8971) udma get tp list 驱动修复跟踪 | kernel | 2026-04-17 | open | **真没修**:hw/udma 目录历史(至 2026-12-02 #10493)无关联 | 涉及 drivers/ub/urma/hw/udma |
| [#9432](https://atomgit.com/openeuler/kernel/issues/9432) get_tp_list dfx 查不到链表 | kernel | ~2026-06 | 未核 | — | 24.03-SP4,kernel 6.6.0-157.0.7.147 |
| [#9210](https://atomgit.com/openeuler/kernel/issues/9210) 适配 ubcore_get_tp_list 接口变更 | kernel | ~2026-06 | 未核 | — | 24.03-SP4 |
| [umdk #219](https://atomgit.com/openeuler/umdk/issues/219) unimport_jetty 过程 core(JETTY_GROUP) | umdk | 2026-03-25 | closed(2026-07-06) | — | 24.03-SP3,kernel 6.6.0-142,B051 |
| [umdk #298](https://atomgit.com/openeuler/umdk/issues/298) 漏 unimport→引用不平衡→delete_ctx 必现 4096 | umdk | 2026-04-16 | closed(同日) | — | 24.03-SP3,kernel 6.6.0-145,umdk 25.12.0-rel_0415 |
| [umdk #329](https://atomgit.com/openeuler/umdk/issues/329) unimport 后 poll jfc 重传 coredump | umdk | 2026-04-23 | closed(2026-07-04) | — | VesselOS 2.0-SP3,kernel 6.6.0-145,umdk 25.12.0-rel_0420 |
| [umdk #971](https://atomgit.com/openeuler/umdk/issues/971) umq 删链 unimport 失败不返回错误码 | umdk | 2026-09-18 | closed(同日) | — | 24.03-SP3,kernel 6.6.0-145.3.18.909(64k) |
| ubs-comm [#10](https://atomgit.com/openeuler/ubs-comm/issues/10)(gitee IDCSXO)/[#7](https://atomgit.com/openeuler/ubs-comm/issues/7) 多 client 发送失败 | ubs-comm | 2025-12-13 | closed(B005 回归 2025-12-17) | — | 24.03-SP2,kernel 6.6.0-128,Kunpeng DC 25.3.T101.B004 |

### 2.5 方法论修正:issue 状态不可信,commit 历史才是事实源

openEuler 的 issue 关闭要靠 PR 描述关联编号触发;**内部修复直接合
commit 时经常不关 issue**。实证:#9466 状态 open/待办/DEFECT-UNFIXED,
但 `ubcore_jetty.c` 提交历史里三笔修复明确引用它(9~10 月)。因此本
文档所有"修没修"结论一律以
`/api/v5/repos/openeuler/kernel/commits?path=<文件>` 的提交历史为准;
issue 状态只当线索。另一个含义:搜索"关联 PR"找不到 ≠ 没修(PR 搜索
不索引数字引用,已验证)。

### 2.6 #9466 系列:unimport↔reuse 交互的官方修复链(本项目最相关)

三笔都在 `ubcore_jetty.c`,合入 OLK-6.6 dev 线:

- **`0114f26`(2026-09-11,#9466)**:tpid uobj 的 detach 原先发生在
  `import_jetty_ex` **之后**,导致 vtpn 生命周期被两个实体管理;
  import 失败时状态悬挂。修法:移到 import 前并加失败回滚。
- **`3c95275`(2026-09-17,#9466)**:commit 原文——*"first tpid
  unimport when reuse tpid unlock, causing reuse tpid failure. To
  fix it, add EAGAIN error code to user to advice retry."*——
  **unimport 之后立即 reuse 会失败,官方确认;修法是回 EAGAIN 让
  用户态重试**。这就是"unimport 之后下次建联 import 出错"的内核
  侧官方形态:老内核没有这个修复时,表现就是硬失败。
- **`47645af`(2026-10-13,#9466)**:多进程 reuse vtpn 时每个进程都
  释放 vtpn 导致失败;修法:只有第一个进程释放。

对齐我们的问题:用户历史痛点(“unimport 之后建联失败”)在内核侧
2026-09 才修;**缺陷二(unimport 后同进程枚举永久 ret=-1)如果机器
内核早于 2026-09,可能部分就是这个交互缺陷的另一种投影;如果晚于
2026-09,那就是另一层问题(候选:#9907 的 UAF,未修)**。

### 2.7 share TP 特性线(官方复用路线的直接证据)

- `7a5fb4d`(2026-04-14,#8875)"urma: implement share TP for RM
  mode":官方动机原话——芯片 TP 资源占用大量内存,**TP 必须复用**,
  以 EID 对粒度共享。
- `8c11f152`(2026-06-03,#9319):get_tp_list 改哈希表实现 +
  tpid reuse 结构(ubcore_tp.c 建立的由来)。
- `59333a4f`(2026-06-11,#9374):修 reuse 引用计数错误。
- `623cc08`(2026-10-13,#10119):share_tp 门控 + CNA 共享合入;
  **`87ad7cab`(2026-11-24,#10425)又把 10 月版本整撤**("does not
  belong to this branch")——复用特性还在反复,别假设语义跨版本稳定。
- 结论:`UMC_DETACH_POLICY=reuse` 与内核特性演进同向;但 share_tp
  的"合了又撤"说明内核版本行为差异大,升栈前后都要重测。

### 2.8 版本落地规则("修复在哪个版本里")

修复合入的是 **OLK-6.6 dev 线**;进发布版本靠向 `openEuler-24.03-LTS-*`
分支的 sync(SP4/SP3 分支 2026-12-07 还在收 urma 修复,如
`!31972 SP4: urma: fix ipourma...`,即 9~11 月的 dev 修复正在 12 月初
陆续进 SP4)。判断规则:

1. 先采 `uname -r` + `rpm -qa | grep -E 'kernel|umdk'`;
2. 你的内核构建日期 < 修复合入日期 → 必不带(如 SP3 线 2026-06 构建
   的 6.6.0-145.0.7.138 不带 9~11 月任何一笔);
3. ≥ 合入日期也只表示"可能进 dev 线",是否进你那个 SP 分支要看
   sync 记录——最可靠的还是用行为探针(见 §6)。

## 3. get_tp_list 组详解(kernel)

- **#9439(已修,2026-06-17)**:`urma_admin show dev <dev> tp` 观测到
  异常场景 ref 一直增加——get_tp_list 异常分支泄漏内核引用,TP 对象
  永不释放。叠加"每查分配新 TP、无删除 API",TP 表只涨不消有了内核级
  机制解释。**这是裁定实验要逐轮记录 ref 计数(不只 TP 条数)的依据**。
- **#10271(已修,`4f6175b` 2026-11-06)**:get_tp_list 回调原先无耗时
  记录、异常阻塞无告警——解释我们 ret=-1 时观测面为何是空的;修复后
  (新内核)慢查询会出 warn_rl。
- **#9509(commit 复核:未修)**:官方 issue 直接证实
  `ubcore_reuse_tpid` 复用路径存在且在被优化(usleep_range 换 wait
  机制)。**reuse 策略与内核演进同向**;顺带说明官方也承认建链期
  TP 状态切换存在等待窗(老内核里这个窗是忙等,建链吞吐受影响)。
- **#8971(commit 复核:未修)**:udma 驱动 get_tp_list 修复跟踪单
  (交付团队 qinwei61 等),hw/udma 提交历史至 2026-12 仍无对应
  修复——SP4 线上 get_tp_list 驱动层修复尚未闭环。
- #9432/#9210:dfx 查询与接口语义随版本漂移,tp 链表查询行为不能假设
  跨版本稳定。

## 4. unimport 组详解(缺陷二的候选机制)

- **kernel #9907(commit 复核:未修,2026-09-10 报)**:
  `ubcore_unimport_jetty` 在可失败的 hw unimport 调用**之前**执行
  `mutex_destroy`;hw 失败后 tjetty/uobj 残留但锁已毁,后续重试或
  bind 会操作已销毁互斥锁(UAF)。对照源码:JFR 版
  (`ubcore_unimport_jfr`)失败路径**有 `mutex_init` 回滚补偿**,JETTY
  版(#9907 对象)没有——形态上"JFR 修了 JETTY 没修"。这是"unimport
  后对象半死、后续枚举碰坏对象"的官方确认形态——**缺陷二最强候选
  内核机制之一**;报告环境就是 24.03-SP4。走内核路径,足以把节点打
  死——形态上贴近我们 §2.4 未闭合的 ASU3 整机丢失事件。
- **#9466 系列(已修,见 §2.6)**:unimport↔reuse 交互——**缺陷二
  的另一候选机制,且修复窗口(2026-09)明确**:机器内核早于该窗口,
  "unimport 后建联失败"就是官方缺陷 #9466;晚于该窗口仍失败,才是
  真正的 #9907/未知层。
- **umdk #298(已修)**:聚合设备漏 unimport 物理设备 → 引用计数永不
  平衡 → `delete_ctx` **必现失败 status:4096**(urma_perftest 即可
  复现)。官方同样承认"不拆=引用永久不平衡"——与我们"残留表+进程
  退出统一扫"的取舍互为对照:要么拆干净,要么接受对象活到
  delete_ctx。
- **umdk #219(已修,2026-07-06)**:JETTY_GROUP 建链打流后 unimport
  过程必现 core——"unimport 资源阶段"本身曾是崩溃点。
- **umdk #329(已修,2026-07-04)**:unimport 后 poll jfc 触发重传
  coredump——**unimport 之后对象仍被引用**是反复出现的模式;我们的
  "modify→ERROR→drain 后才 unimport"的次序红线与此同源。
- **umdk #971(已修,2026-09-18)**:umq 删链 `urma_unimport_jetty`
  失败**没有错误码上报**——与我们 `1c84b97`(失败回 ERR DETACH、
  绝不假 ACK)同型,官方也在补这个洞。

## 5. 应用层(ubs-comm)

- **#10/#7(已修,B005)**:多 client 场景 bind/get_tp_list 日志全
  成功,挂在 brpc sync 层,应用层修复——排除"多 client=驱动层炸"。
- #205(TP 传输资源端口重复)、#105(link down 超时缺定位指导,
  2026-06-04):旁证,均已关闭。
- 最近(2026-11)还有 #308(UBSocketV2 coredump)、#313(hcom tls
  停进程 coredump):应用层崩溃仍活跃,但都不是 get_tp_list/整机级。

## 6. 对本项目的行动映射

1. **验证机先自定位**(升级前必做):`uname -r` +
   `rpm -qa | grep -E 'kernel|umdk'`,对照 §2.8 规则。分界线就一条:
   **内核构建日是否 ≥ 2026-09-17(#9466 系列)**。早于它 → 用户当年
   的 import 失败 + 我们缺陷二的第一嫌疑就是 #9466 交互缺陷,升级到
   带该修复的版本后 unimport 路径值得重测(新语义是回 EAGAIN,重试
   即可,冒烟脚本如遇 EAGAIN 应识别为可重试错误)。
2. **裁定实验加观测项**:`urma_admin show dev <dev> tp` 逐轮记录
   **ref 计数**。reuse 路径若 ref 单调上涨 → 撞 #9439 家族泄漏,
   升级为报内核缺陷而不是绕;unimport 路径第二轮 NDESC 失败 →
   内核晚于 2026-09 时用 #9907 机制提单(半死 tjetty + 枚举途经),
   早于 2026-09 时先升栈再复测(可能就是 #9466)。
3. **reuse 的官方背书**:#9509/#8875/share-TP 特性线证明 TP 复用是
   内核真实机制和官方路线,`UMC_DETACH_POLICY=reuse` 不是权宜而是
   同向;但 share_tp"合了又撤"(§2.7)告诫:跨内核版本重跑裁定。
4. **次序红线的外部印证**:umdk #329/#219 证明"unimport 后对象还在
   被碰"是真实崩溃模式——drain-后-unimport、TD_ACK 完整性两条
   红线继续无条件保留。
5. **ASU3 整机事件**:无公开 UB 先例;#9907(内核 UAF 可打死节点)
   是最接近的形态假说,拿 dmesg/kdump 才能定论。
6. **升级决策**(对应 12-13 讨论):升级 = 换实验条件而非修问题;
   但若当前内核早于 2026-09-17,**升到 SP4(带 #9466 系列)后重跑
   unimport 路径是值得的**——那可能是"缺陷二在你们机器上是否有救"
   的决定性实验。顺序:先在当前栈跑完双路径裁定留基线 → 再升级用同
   一裁定做回归对比。

## 7. 检索备忘(可复现)

- GitHub:`api.github.com/search/issues?q="ubcore_get_tp_list"`(0)
- AtomGit 全局:`atomgit.com/search?q=<kw>&type=issue`,kw ∈
  {ubcore, tp_list, urma unimport, get_tp_list 失败, udma 复位,
  整机复位};注意 WAF 会拦部分组合(如 `ubcore+ELR`),换词绕。
- 仓 issue API(gitee 兼容):
  `atomgit.com/api/v5/repos/openeuler/{kernel,umdk,ubs-comm}/issues?state=all&per_page=100&page=N`
- **commit 历史核实(修没修的最终依据)**:
  `atomgit.com/api/v5/repos/openeuler/kernel/commits?path=drivers/ub/urma/ubcore/ubcore_jetty.c&per_page=50`
  (同理 ubcore_tp.c、hw/udma 目录;commit message 的 bugzilla 行
  带 issue 号)
- 分支与 sync:`.../branches?per_page=100`(默认 OLK-6.6,SP 线
  `openEuler-24.03-LTS-SP4` 等);raw 文件被 WAF/登录挡,contents
  API 大文件会被截断,大文件取证走 commit diff 更可靠。
- 本文件所有时间/状态取自 issue JSON 与 commits API(2026-12-13
  两次抓取);"~"标记为列表页推断,未逐条核验。
