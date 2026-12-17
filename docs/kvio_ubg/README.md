# KVIO UB-G 驱动侧问题分析档案(docs/kvio_ubg/)

> 归档日期:2026-12-13。本目录集中存放"UB-G 联调过程中产出的驱动侧/上游侧
> 分析文档",从 `benchmarks/ub_kvio_minimal/` 迁入并改名(该目录今后只保留
> 工具链自身的活文档:README/RUNBOOK/DESIGN_NOTES/状态日志/夜记)。
> **当前有效结论以各文档头部的"状态更新"为准**——多处结论在 2026-12-09~
> 13 被机器侧新证据改写过,旧定性已就地标注,不删历史。

## 文档索引(按"拿去用"的优先级)

| 文档 | 是什么 | 什么时候用 |
|---|---|---|
| **ASU4_TP_LEAK_DOSSIER.md** | ASU4 内核 TP 对象泄漏的根因定案 + 对质战卡 + 升级诉求 + 行为验收探针。表项泄漏(E2-E6)为铁证;ENOMEM 的配额成分为未证推定(12-13 重定性,§8.6) | **给驱动/ASU 团队提升级诉求、验收升级效果** |
| **HCCP_CLOSED_COMPONENT_ECOSYSTEM_MAP.md** | **HCCP 闭源组件生态地图**:SVM/UB 段注册(libascend_hal.so)、NDA(libibv_extend.so)、GDR(libhns/hrn-rdmav 三代)每样东西的开源状态(只有 hcomm 一个单提交快照仓,627f3d1)、dlopen 加载链全景、**vendor 头文件深读——含新发现的 GDR 通道**(verbs_exp.h 的 gdr_enable/共享 SQ 128 深 WQE 64B/peer_ops.h 照抄 NVIDIA GPUDirect RDMA)与两代直通对比(GDR=数据面直通 vs NDA=队列直通);附机器上 .so 考古命令(nm/strings) | **查"这些东西在哪个仓哪个分支"**、理解闭源边界、给 .so 做版本考古 |
| **HCCP_NDA_UB_DIRECT_QUEUE_CODE_ANALYSIS.md** | **NDA 通道(RoCE 队列直通 NPU 内存)**:libibv_extend.so 私有 verbs 扩展全解——零基础原理(doorbell/DMA/verbs 模型/用户态内核态切换)、QBUF_DMA_MODE_INDEP_UB + DB_MAP_MODE_UB_RES + 回调注入分配器三旋钮、**SVM 兄弟绑定**(DlHalMemBindSibling host↔AICPU)与 **UB 段注册**(DlHalMemRegUbSegment)内存底座、vendor 0x19E5 分岔、CQ 创建链、三张时序图(初始化/CQ 创建/数据面 host 零参与);含经典 verbs/NDA/B 栈三方对照 | **学驱动/体系结构基础**、理解 NDA 直通原理、B 栈未来设备内存队列设计参考 |
| **HCCP_HCOMM_UBOE_A5_ROCE_CODE_ANALYSIS.md** | **A5(950 代)上 RoCE 网口跑 UB 协议的建联代码**:UBOE(UB Over Ethernet)三套枚举、网络层级(UBOE/UBG 同层 scale-out)、RmaConnManager 工厂分岔(UBOE vs verbs ROCE)、DevUbUboeConnection 状态机、**UBOE 专属 TP 属性写读(IPv4 sip/dip + SMAC/DMAC)**、IPv4→EID 桥、flag.uboe TP 查询、urma RoCE 拥塞控制(DCQCN/LDCP);含 verbs vs UBOE 对照与 B 栈同构表 | **查"A5 走 RoCE 但用 UB 而非 PCIe verbs"的官方实现**、跨 RoCE 口 UB-G 设计参考 |
| **HCCP_HCOMM_SUPERPOD_UBC_CODE_ANALYSIS.md** | 开源 LingquLab/hcomm(master 627f3d1)的 SuperPod + UB-C 建联代码分析:1825 实名(A3/910_93/950)、rank table `super_pod_list` 解析校验、TpMgr 查 TP(RaGetTpInfoListAsync 异步轮询+引用计数)、jetty 创建/import 状态机(ccu_conn)、HCCP rs_ub URMA 全家桶、协议选择(UB_CTP/UB_TP/RTP);含与我们 KVIO UB-G 的同构对照表 | 评估 1825+RoCE/UB-C 生态、对标我们建联层、TP 生命周期设计参考 |
| **CODE_CALL_FLOW.md** | **代码调用流程专项(调用栈级)**:以 MiniMax 开源代码为基准,把 MFlashKV CUDA / Ascend 与我们自己的 NPU 算子侧 + umdk/HCCP 驱动侧的调用栈逐层画出(mermaid + 缩进式调用栈,全部标注 `文件:行`);含三方对照表和代码位置速查 | 追"谁调用谁"、代码评审、给新人讲实现路径 |
| **MFLASHKV_VS_KVIO_UBG_PROTOCOL_ANALYSIS.md** | 外部参照 MiniMax-AI/MFlashKV(HEAD d9abc9d)与 KVIO UB-G B 栈的协议栈流程对照:双方分层/数据流 mermaid+ASCII 图、AIV 手写 WQE 传输驱动、预取与 overlap 专项分析(CQ-first + ready 位图分组取页)、可落地建议。真实图像版见 `figures/*.svg|*.png`;**可编辑 PPTX 版**(原生形状,可拖拽修改)见 `figures/kvio-protocol-flow.pptx`;**draw.io 可编辑矢量版**见 `figures/kvio-protocol-flow.drawio`(用 diagrams.net 或桌面 draw.io 打开,方块/箭头/文字全部可拖改),源工程在 `figures/kvio-flow-pptd/`(PPTD v2,改 `.page` 后 `pptd_check`/`pptd_render` 重新出片) | 架构评审、向外部解释我方方案、预取优化设计参考、**需要二次改图时用 PPTX 或 drawio** |
| DEFECT2_GET_TP_LIST_POISONING.md | 缺陷二(unimport 后同进程 get_tp_list 毒化)的上游证据链、C1/C2/C3 候选模型、errno/dmesg 判别决策树、升级实验规则。头部有 12-13 状态更新(deactivate 窗口机制、反例实测) | 机理档案;诊断"unimport 后查询失败"类问题时先读头部更新 |
| URMA_UPSTREAM_ISSUE_SURVEY.md | openEuler UB 生态(urma/ubase/ubcore)上游 issue/commit 调查:12 个 issue 的版本/时间线表、**issue 状态不可信/commit 历史为准的方法论**(§2.5)、版本落点规则(§2.8)、share-TP 线已回退的警示 | 查上游修复状态、评估版本落点、给提单找先例 |
| FIX_TICKET_1208_DISPOSITION.md | 12-08 机器侧修复单两项(dsa_kv_gather 签名断档恢复、host_server 编译错)的处置留痕与复验命令 | 修复单闭环追溯 |

## 历史改名对照

| 旧名(benchmarks/ub_kvio_minimal/) | 新名(本目录) |
|---|---|
| UBG_UPSTREAM_ISSUE_SURVEY.md | URMA_UPSTREAM_ISSUE_SURVEY.md |
| UBG_DEFECT2_ROOT_CAUSE_ANALYSIS.md | DEFECT2_GET_TP_LIST_POISONING.md |
| UBG_ASU4_TP_LEAK_ROOT_CAUSE_AND_UPGRADE_ASK.md | ASU4_TP_LEAK_DOSSIER.md |
| UBG_FIX_TICKET_1208_DISPOSITION.md | FIX_TICKET_1208_DISPOSITION.md |

## 结论时效速查(截至 2026-12-13 晚)

- **TP 表项泄漏**(unimport 不减引用/进程退出无回收/仅 BMC 下电清):**铁证**,升级 DevPkg ≥社区 2026-07-20 解决(验收:杀 server 后 `urma_admin` tp 计数归零)。
- **ENOMEM=配额满**:已降级为**未证推定**——seg-2 的 ENOMEM 实为 unimport 后设备 deactivate 窗口的 -22 包装(9334fea dmesg);同进程多轮全绿反例已实测。
- **reuse 路径 -55**:两轮翻案——真因是 jfs priority 槽位错配(494b5a4 修),残留部分是 e2e 杀 client 形态下的死配对语义,非独立缺陷。
- **share-TP/get_tp_list 复用线**:上游 2026-11-24 整体回退,当前 HEAD 不存在——提诉求别写这个。
- **NPU 侧 mailbox 死锁**(ubase 000b):独立缺陷,同班车(7a135468/#9008),与 TP 泄漏合并进升级诉求。
