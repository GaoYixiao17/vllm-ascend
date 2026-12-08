# UB 上游 issue 调研:get_tp_list / unimport / 设备级故障

调研日期:2026-12-13。目的:为 KVIO UB-G 缺陷二(unimport 后同进程
`urma_get_tp_list` 永久 ret=-1,重启才恢复)找上游佐证,并回答
"get_tp_list 出错导致整机出错"是否有公开先例。结论与裁定实验
(`UMC_DETACH_POLICY` 双路径,见 UBG_DESIGN_NOTES.md 12-08 条目)直接挂钩。

## 0. 一句话结论

**没有任何公开 issue 把 get_tp_list 失败直接连到整机故障**;但拼图成立:
get_tp_list 异常分支有已确认的内核引用计数泄漏修复史(#9439),
unimport 失败路径有一条**至今未修**的内核 UAF(#9907),内核侧 TP 复用
(`ubcore_reuse_tpid`)有官方 issue 证实存在(#9509)——reuse 策略站在
官方演进方向上,unimport 路径的毒有官方形态对得上。

## 1. 范围与方法

| 渠道 | 结果 |
|---|---|
| GitHub 全站 issues API(`ubcore_get_tp_list`/`urma_get_tp_list`/`get_ub_tp_list` 精确词) | 0 命中,华为 UB 栈不在 GitHub |
| Gitee openEuler(已迁出,残留) | 仅旧 issue(IDCSXO=AtomGit #10 等) |
| **AtomGit openeuler/kernel** | 171 条 ubcore 相关 issue,TP 系多条 |
| **AtomGit openeuler/umdk**(urma/udma 用户态) | unimport 毒物聚集地 |
| **AtomGit openeuler/ubs-comm**(UB 服务通信栈) | 317 条,多 client 场景 |

接口名澄清:kernel 层 `ubcore_get_tp_list`,urma 层 `urma_get_tp_list`,
dfx 工具 `urma_admin show dev <dev> tp`。

## 2. 版本-时间线总览(核心 12 条)

| issue | 仓 | 报告 | 修复关闭 | 状态 | 报告环境 |
|---|---|---|---|---|---|
| [#9439](https://atomgit.com/openeuler/kernel/issues/9439) get_tp_list 异常分支未释放引用计数 | kernel | 2026-06-17 | 2026-06-17 | **已修** | 24.03-SP4,kernel 6.6.0-156.0.0.146 |
| [#10271](https://atomgit.com/openeuler/kernel/issues/10271) TP 回调超时/失败告警不可见 | kernel | 2026-11-06 | 2026-11-07 | **已修** | 20.03-SP4/22.03-SP4/24.03-SP1/SP3/SP4 |
| [#8971](https://atomgit.com/openeuler/kernel/issues/8971) udma get tp list 驱动修复跟踪 | kernel | 2026-04-17 | — | **open/UNFIXED** | 涉及 drivers/ub/urma/hw/udma |
| [#9509](https://atomgit.com/openeuler/kernel/issues/9509) 复用TP 等待用 usleep_range 拖慢建链 | kernel | 2026-06-30 | — | **open/UNFIXED** | 24.03-SP4,kernel 6.6.0-159.4.1.151+64k |
| [#9907](https://atomgit.com/openeuler/kernel/issues/9907) unimport 先 mutex_destroy,hw 失败后 UAF | kernel | 2026-09-10 | — | **open/UNFIXED** | 24.03-SP4,kernel 6.6.0-159.4.1.151+64k |
| [#9432](https://atomgit.com/openeuler/kernel/issues/9432) get_tp_list dfx 查不到链表 | kernel | ~2026-06 | 未核 | — | 24.03-SP4,kernel 6.6.0-157.0.7.147 |
| [#9210](https://atomgit.com/openeuler/kernel/issues/9210) 适配 ubcore_get_tp_list 接口变更 | kernel | ~2026-06 | 未核 | — | 24.03-SP4 |
| [umdk #219](https://atomgit.com/openeuler/umdk/issues/219) unimport_jetty 过程 core(JETTY_GROUP) | umdk | 2026-03-25 | 2026-07-06 | **已修** | 24.03-SP3,kernel 6.6.0-142,版本 B051 |
| [umdk #298](https://atomgit.com/openeuler/umdk/issues/298) 漏 unimport→引用不平衡→delete_ctx 必现 4096 | umdk | 2026-04-16 | 2026-04-16 | **已修** | 24.03-SP3,kernel 6.6.0-145,umdk 25.12.0-rel_0415 |
| [umdk #329](https://atomgit.com/openeuler/umdk/issues/329) unimport 后 poll jfc 重传 coredump | umdk | 2026-04-23 | 2026-07-04 | **已修** | VesselOS 2.0-SP3,kernel 6.6.0-145,umdk 25.12.0-rel_0420 |
| [umdk #971](https://atomgit.com/openeuler/umdk/issues/971) umq 删链 unimport 失败不返回错误码 | umdk | 2026-09-18 | 2026-09-18 | **已修** | 24.03-SP3,kernel 6.6.0-145.3.18.909(64k) |
| ubs-comm [#10](https://atomgit.com/openeuler/ubs-comm/issues/10)(gitee IDCSXO)/[#7](https://atomgit.com/openeuler/ubs-comm/issues/7) 多 client 发送失败 | ubs-comm | 2025-12-13 | 2025-12-17(B005 回归通过) | **已修** | 24.03-SP2,kernel 6.6.0-128,Kunpeng DC 25.3.T101.B004 |

版本线速读:kernel 报告环境跨 24.03-SP2(6.6.0-128,2025-12)→ SP3
(142/145,2026-03~04)→ SP4(156/157/159.4.1.151,2026-06 起);umdk 统一
25.12.0 线(_0415/_0420 为 2026-04 构建);ubs-comm 走 Kunpeng DC
Solution 25.3.T101.B004→B005。

**"修复在哪个版本里"的公开信息边界**:issue 只公开"报告环境版本 +
关闭时间(=当时该仓 dev 线已合)";精确到哪个 SP/rpm 携带修复不在
issue 里,需用自家 `uname -r` / `rpm -qa | grep -E 'kernel|umdk'`
对上表时间线自查。判断规则:修复关闭日 ≤ 你的构建日,才有机会带上。

## 3. get_tp_list 组详解(kernel)

- **#9439(已修,2026-06-17)**:`urma_admin show dev <dev> tp` 观测到
  异常场景 ref 一直增加——get_tp_list 异常分支泄漏内核引用,TP 对象
  永不释放。叠加"每查分配新 TP、无删除 API",TP 表只涨不消有了内核级
  机制解释。**这是裁定实验要逐轮记录 ref 计数(不只 TP 条数)的依据**。
- **#10271(已修,2026-11-07)**:get_tp_list 回调原先无耗时记录、异常
  阻塞无告警——解释我们 ret=-1 时观测面为何是空的;修复后(新内核)
  慢查询会出 warn_rl。
- **#9509(open,2026-06-30 起)**:官方 issue 直接证实
  `ubcore_connect_adaptor.c` 的 `ubcore_reuse_tpid` 复用路径存在且在
  被优化(busy-wait 换 wait 机制)。**reuse 策略与内核演进同向**;顺带
  说明官方也承认建链期 TP 状态切换存在等待窗。
- **#8971(open,2026-04-17 起)**:udma 驱动 get_tp_list 修复的跟踪单
  (交付团队 qinwei61 等),至今待办——SP4 线上 get_tp_list 驱动层
  修复尚未闭环。
- #9432/#9210:dfx 查询与接口语义随版本漂移,tp 链表查询行为不能假设
  跨版本稳定。

## 4. unimport 组详解(缺陷二的候选机制)

- **kernel #9907(open/DEFECT-UNFIXED,2026-09-10 报)**:
  `ubcore_unimport_jetty` 在可失败的 hw unimport 调用**之前**执行
  `mutex_destroy`;hw 失败后 tjetty/uobj 残留但锁已毁,后续重试或
  bind 会操作已销毁互斥锁(UAF)。这是"unimport 后对象半死、后续
  枚举碰坏对象"的官方确认形态——**缺陷二最强候选内核机制**:unimport
  失败(哪怕一次)之后,同进程后续 import/bind/get_tp_list 途经坏
  对象,ret=-1 直到重启,与我们 4/4 设备零 IO 复现完全自洽。报告环境
  就是 24.03-SP4(6.6.0-159.4.1.151+64k)。另一层推论:这条 UAF 走
  内核路径,足以把节点打死——形态上贴近我们 §2.4 未闭合的 ASU3
  整机丢失事件。
- **umdk #298(已修)**:聚合设备漏 unimport 物理设备 → 引用计数永不
  平衡 → `delete_ctx` **必现失败 status:4096**(urma_perftest 即可
  复现)。官方世界同样承认"不拆=引用永久不平衡"——与我们"残留表+
  进程退出统一扫"的取舍互为对照:要么拆干净,要么接受对象活到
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

1. **验证机先自定位**:跑裁定前 `uname -r` + `rpm -qa | grep -E
   'kernel|umdk'`,对照 §2 时间线。若内核是 24.03-SP4 且早于
   2026-11,#9439 的 ref 泄漏修复和 #10271 的告警都未必在;#9907
   的 UAF 大概率在(至今未修)。
2. **裁定实验加观测项**:`urma_admin show dev <dev> tp` 逐轮记录
   **ref 计数**。reuse 路径若 ref 单调上涨 → 撞 #9439 家族泄漏,
   升级为报内核缺陷而不是绕;unimport 路径第二轮 NDESC 失败 →
   用 #9907 的机制描述提单(半死 tjetty + 枚举途经)。
3. **reuse 的官方背书**:#9509 证明 `ubcore_reuse_tpid` 是内核真实
   机制,`UMC_DETACH_POLICY=reuse` 不是权宜而是同向。
4. **次序红线的外部印证**:umdk #329/#219 证明"unimport 后对象还在
   被碰"是真实崩溃模式——drain-后-unimport、TD_ACK 完整性两条
   红线继续无条件保留。
5. **ASU3 整机事件**:无公开 UB 先例;#9907(内核 UAF 可打死节点)
   是最接近的形态假说,拿 dmesg/kdump 才能定论。

## 7. 检索备忘(可复现)

- GitHub:`api.github.com/search/issues?q="ubcore_get_tp_list"`(0)
- AtomGit 全局:`atomgit.com/search?q=<kw>&type=issue`,kw ∈
  {ubcore, tp_list, urma unimport, get_tp_list 失败, udma 复位,
  整机复位};注意 WAF 会拦部分组合(如 `ubcore+ELR`),换词绕。
- 仓 issue API(gitee 兼容):
  `atomgit.com/api/v5/repos/openeuler/{kernel,umdk,ubs-comm}/issues?state=all&per_page=100&page=N`
- 本文件所有时间/状态取自 issue JSON 的 created_at/finished_at/state
  字段(2026-12-13 抓取);"~"标记为列表页推断,未逐条核验。
