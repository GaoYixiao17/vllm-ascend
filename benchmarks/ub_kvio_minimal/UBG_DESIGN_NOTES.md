# UB-G wire bootstrap 设计思路与参考代码索引

> 交接文档:给后续接手本工具链的 agent / 工程师。
> **怎么跑**看 [B_STACK_RUNBOOK.md](B_STACK_RUNBOOK.md);本文讲**为什么这么设计、硬契约是什么、代码在哪、参考什么仓**。
> 分支 `dsa-offload-develop-kvio-ubg`。改动纪律:**UB-C 路径一行不动,全部增量加在 UB-G**。

---

## 1. 任务与拓扑

A5 NPU 客户端 ↔ ASU 纯 CPU UB 服务器,EID fabric,**UB-G(RTP,跨交换机)**目标:

- 数据面:URMA 单边 IO,AIV 直驱(server 不搬数据)
- 控制面:plain TCP 到 server 宿主 IPv4(交换机只路由 IPv4;plain TCP/IPv6 的 MR 发布会被丢)
- 冒烟目标:client import → GET/PUT → CRC 校验 PASS

## 2. 栈的取舍(历史结论,别走回头路)

| 栈 | 内容 | 状态 |
|---|---|---|
| A 栈 | `nids_container_e2e` 预编译 UMC 包(commit 93cfae2,另一个 NIDS 源码树) | **废弃**。过时;但它的 RaSocket wire 帧格式是我们兼容协议的出处 |
| B 栈 | 本仓 native `csrc/kvio_urma`(UB-C 已真机验证) | **正道**。队列/WQE 引擎传输无关,UB-G 只加 RTP import + TP 句柄交换 |

**B 栈与 HCCP/TSD 的真实边界(数据面走、协议面绕,代码为证):**

- **走的**:数据面整套就是 HCCP 的 RA 层——`runtime.cpp` include `<hccp.h>`/`<hccp_ctx.h>`,链接 `-lra`,所有原语都是 `RaCtx*`(Qp/Cq/Import/Rmem/GetTpInfoList)。RA 服务起法与 HCCL 宿主进程同款:借不到就 `TsdProcessOpen(procType=TSD_SUB_PROC_HCCP, extParam "--hdcType=18")` 让 **TSD** 拉起设备侧 HCCP 子服务(18 = `HDC_SERVICE_TYPE_RDMA_V2`,"support multiple processes",与 ping_mesh 生产 UB 路径同一类型),再进程内 `RaInit`(nicPosition=1 = NETWORK_OFFLINE,host 正常模式,非 PEER in-process listener)。
- **借用的**:runtime.cpp:150-153——HCCL 等进程已拥有进程级 RA/HDC 服务时(再 RaInit 会 EEXIST),探测 `RaGetDevEidInfoNum` 直接**借用**,不重 init、不动它的 TSD child、不 RaDeinit;stderr 打 `RA ownership=caller/worker`。
- **绕开的**:HCCP 的连接协议层——RaSocket 建链、白名单/`a5a5a` 握手、HCCL communicator/link establishment 一概不用,控制面是我们自己的 plain TCP + 手工帧。一个可见后果:自起的 hccp_service 只传了 `--hdcType` 没传 `--whiteListStatus`,它默认白名单 ENABLE——无所谓,那扇门挂在它的 RaSocket listener 上,而没人连它。
- **ASU 侧完全另一世界**:无 NPU、无 TSD、无 libra;server 只链接 liburma(umdk)+ `-ldl`,TP 查询走本机 TPSA/urmad 栈。

hccp/RA 链路保持:client 链接 CANN 自带 `-lascendcl -lruntime -lra -ltsdclient`,直接调 `RaCtx*` API。A 栈只是同一批 API 的包装壳。

## 3. 关键设计决策(决策 → 依据 → 违反的后果)

1. **两阶段 bootstrap(create_wire → OOB → attach_wire)**
   依据:**TP 只在客户端创建本端 jetty/QP 之后才存在于内核**("client 建本端 jetty/QP 时驱动自动建")。server 在 client 起来之前查不到任何 TP。
   违反后果:startup 时"完整的 endpoint 文件"在 UB-G 上**不可能存在**;import 早于本端 jetty 建立必然失败。
2. **静态预填 + OOB 动态**
   静态三要素:server IP/port、本端设备名。动态事实(jettyId/qpKey/memKey/remoteAddr/peer_tp_handle)全部从 wire 拿(DESC 答复)。
   依据:免配置负担、免文件回拷(ASU→A5 不拷任何文件);P→D 重启场景下动态事实本来就会变。
3. **本端 EID 从 QpKey 读回(`kvio_urma_local_eid`),不让用户填**
   依据:announce 的 EID 必须与 TP 查询键一致——驱动建 jetty 时写进 QpKey 的 EID 就是唯一真值。用户手填必错。
4. **server 按 EID 跟踪客户端,多连接 select 循环**
   依据:worker:NPU:EID = 1:1:1,一个 A5 host ≤16 NPU = 16 个不同 EID。按 host 跟踪会混。
5. **P→D 实例置换:同 EID 新连接 = 旧实例死、新实例起**
   语义:重查 TP 列表、取**最新条目**,旧 handle **永不复用**(旧 TP 的 PSN 已前进,复用 → 0x3002)。
   实现:host_server 的 `g_eid_registry` 同 EID 换连接即失效旧条目。
6. **ras_tcp wire 兼容:连接后先发 256B RaSocket 帧**
   格式:192B tag(`kvio-smoke`,NUL 填充)+ 64B 十进制 phyId(NUL 填充)。server 吞帧不答复(对齐 rs_socket.c `RsSocketTagSync` + 生产 server wlistEnable==0 行为)。
   依据:纯 CPU UB 主机自动选 ras_tcp;这也让冒烟 client 说的是生产 wire 协议(端局 UCM 的第一块砖)。
   注意:`UMC_OOB_MODE=tcp` 显式配置的 server 要用 MSG_PEEK 探 tag 容忍帧(驱动无条件发)。
7. **NDESC 合并 announce+描述请求为一次往返**
   依据:少一个 RTT;且强制 announce 在 phase 1 之后(server 查 TP 时 client jetty 必须已存在)。
8. **transport 一致性校验(open_wire 内)**
   phase 1 的 transport 决定了 JFS 优先级槽位;DESC 答复的 transport 若不一致(比如中途 server 重启换了 `UMC_JETTY_TP`),槽位与 import 不匹配 → 空 CQ + 0x3002。直接拒绝,错误消息写明。
9. **QUIT 断连语义分模式**
   TCP 模式:QUIT 只断该连接,server 常驻(支持多客户端、连续多轮)。ra_socket 旧模式(默认 NPU 主机):单连接,QUIT 即退——**原行为,不许改**。
10. **teardown 顺序:先 conn_drop(含 unimport)再销毁 ctx**
    对齐生产 server 的 `ReleaseAllClients` 先于 ctx destroy,否则 "already in use" 泄漏。

## 4. 真机已验证的硬契约(不可协商,来自实机教训)

- **import 一律走 `_ex` 扩展接口 + 显式 TP 配置**。CANN 9.1 兼容层把普通 import 转发成 _ex ioctl 但 TP 配置全零 → EPERM(errno 1,cmd 48)。
- **PSN 两端固定 0**。发布值与导入值不会发散。
- **trans_mode 枚举两套,必须显式映射**:NIDS Rc=0/Rm=1;URMA/HCCP **RM=1/RC=2**。透传 NIDS 枚举 → 传 0(非法)→ HCCP 拒 TP 查询 528101(历史事故)。
- **JFS 优先级槽位必须匹配真实 tpType**。槽位绑定只能"预测"(配置+env 推导),import 后要做一致性校验。
- **tpn 非零是 TP 激活的唯一权威指标**:import 后查 `peer.out.ub.tpn`,为 0 立即拒绝(所有 WQE 会被丢,空 CQ)。
- **local_eid 用新建 jfs/jetty 的 EID 查 TP,不是 ctx EID**。
- **TP attr 重传参数:已被真机证伪,不要实现**。固件拒绝(RaSetTpAttr → 128100/EINVAL),内核默认值生效。
- TP 缓存:同 EID 对 ≤4 条(CTP 与 RTP 同);选**列表最后一条**(最新,跳过异常退出残留);`UMC_TP_INDEX` 可覆盖用于分诊。
- **TP 生命周期与残留回收(内核源码考证,openEuler ubcore)**:正常/异常退出**都不是只能重启**,但"残留"确实存在,分层看:  - **进程死亡自动收尸**:uburma 给每个 ucontext 挂 `mmu_notifier`(uburma_dev_ops.c:35 `uburma_mmu_release`)——进程地址空间销毁(含 SIGKILL)即触发 `uburma_cleanup_uobjs(REMOVE_CLOSE)`,fd close 同样触发;uobject 按 destroy_order 全量走 unimport → disconnect。
  - **内核态感知用户"不走 unimport 就残留"的补救(按代价升序,均免重启)**:① **代码正确化(唯一根治)**:内核模块保存 tp_handle,退出/错误路径调 `ubcore_delete_tpid_for_uobj(dev, tp_handle)`(ubcore_tp.c:795,EXPORT_SYMBOL 专为善后导出)+ unimport/unbind——文档约束本质是"没人替内核态用户收,得自己收";② **等自愈(零操作)**:残留为 key 型有界,同 key 新 import 取"最新条目",旧条目占位至 4 条上限,对端新实例功能无损;③ **urma_admin 只能看不能删**:`show dev <dev> tp/tpreuse` 定位,但 admin 命令集只有 add/del_eid、set_eid_mode/ns/dev_ns、show/stats/res——**没有 delete-TP 命令**,运维命令删不掉;④ **设备级复位(生产可用的"软重启")**:泄漏表项全挂在 `struct ubcore_device`(vtpn 哈希表+tpid 表),`ubcore_unregister_device`(ubcore_device.c:1436-1482)drain 工作队列+flush vtp work+`uninit_ubcore_device` **连表带条目整体销毁**——unbind/rebind UB 驱动或 rmmod/modprobe udma 即清零,不动整机;代价=该设备所有连接重建;⑤ 整机重启仅在驱动卸不掉/硬件挂死时需要。**A5 vendor 栈闭源,以上不适用**:已知手段只有重启 NPU 服务/驱动,黑盒对待。
  - **正常/异常退出分层回收结论**:内核内存层不漏(mmu_notifier 链+有界重试兜底);TP 表项层残留有界(key 复用+4 条上限);真收不回来的例外:挂死 ioctl 持锁(驱动自注释佐证:uburma_uobj.c:1338)、内核态用户漏流程(文档盖章)、TPSA 死(靠对端/上限)、panic。A5 vendor 栈无任何代码级保证,"泄漏要重启"folklore 源于此。
  - **释放是异步协商**:vtpn 引用计数归零后,`ubcore_disconnect_vtp`(ubcore_vtp.c:1805)摘哈希、向**对端 TPSA 发 DEL-VTP 请求**、状态转 WAIT_DESTROY;对端无应答则 `ubcore_queue_destroy_vtp_task` 挂延迟工作,**指数退避重试(3s 起,`timeout = 2^n × DESTROY_VTP_INI_INTERVAL`,上限 9 次 ≈25 分钟),耗尽后无条件 free**(vtp.c:2432/2451)。返回 `-ENOENT`(对端早已没有此 VTP)也直接 free。即:本地内核内存最终必释放,不依赖对端存活。
  - **残留的是什么**:不是内核内存,是 **TP 表项层**——ubcore `tpid_list`(内核哈希,键=EID对+trans_mode+share_mode+tp_type+link_type)与驱动/TPSA 侧表项。`ubcore_get_tp_list` 是**创建语义**(请求 cnt+1 条,不够则 vendor 新建,ubcore_tp.c:313-354),旧条目不经协商不消失;这就是"异常退出残留 ≤4 条、选最新"的机制根源。对端死了→协商无对象→表项占位到硬上限。
  - **"重新 import 把 TP reset 到 RTS"不成立**,三个代码理由:① API Guide §1.3.1:unimport 后 tpid 资源已释放、旧句柄失效,**必须重新 get_tp_list 拿新句柄**(感知用户不允许 unimport→直接 import);② `ubcore_modify_tpid` 的 RTS 转换只接受 RESET 源状态,**已是 RTS 则幂等 no-op 返回 0,不重置 PSN 不清对端**(ubcore_tp.c:820-851);③ 真正的 PSN 重置工具是 `urma_modify_tp`(attr_mask 带 `tx_psn/rx_psn`,注释"modify both rx/tx psn when restore tp";urma_perftest 就用它跨端协商 peer_tpn/mtu/PSN)——但它改的是**两端都活着**的 TP,对残留条目单边改只会造 0x3002 式失配。注意"当前管控面不支持此能力"仅指 **bonding 聚合设备**(User Guide §6.2 表),普通 UDMA 路径可用。
  - **内核确有 TP 复用设计**:`ubcore_tpid_reuse` 表(键=EID对+trans+share+tp_type+stag/dtag,存 tp_handle/peer_tp_handle/tx_psn,reuse_state RESET/READY/ERROR)——新 import 按 key 命中可复用旧 TP 并恢复 PSN。按 key 自动发生,非手工 reset;A5 侧 NPU vendor 驱动是否实现未知(闭源)。
  - **边界**:以上是 openEuler ubcore/UDMA(ASU 侧、Kunpeng UB 主机)的机制;**A5 客户端走 NPU vendor 的 RA/HCCP TP 管理(闭源),其回收语义只能黑盒观察**——NIDS 笔记的"异常退出残留"实测即该层行为。运维手段:ASU 侧 `urma_admin show dev <dev> tp [tp_id] / tpreuse` 可查残留;让对端**优雅退出**(QUIT teardown 顺序)触发协商删除;新实例拿最新条目即可用,旧条目在 4 条上限内只是占位。
- **urma_admin show --whole 能力参数的来源(修正版,内核源码逐层考证)**:输出字段全部读自 `/sys/class/ub/ubdev*/`(admin_cmd_show.c:187-228),而 sysfs 值是 **udma 驱动 probe 时四路合成**:
  ① **芯片控制面固件(ubase mailbox 查询,probe 期)**:ubase init 表(ubase_dev.c:951-1029)"query dev res / query chip info / query controller_info / init qos" 一连串 mailbox 命令——jfs/jfr/jfc/jetty 的 max_cnt/depth/start_idx、ceq_cnt、SL/priority 表。改它 = 刷芯片固件(厂商动作)。
  ② **设备固件查询(udma 自己的通道)**:`udma_cmd_query_hw_resource`(udma_cmd.c:109,`UDMA_CMD_QUERY_UE_RES` 经 comdev 命令队列)——sge/rsge/inline、max_read/write/cas/fetch_and_add、atomic_feat、jetty_grp_num、seid 表、port_num、feature 位。
  ③ **BIOS 的 UBRT ACPI 表(真正的"平台固件"来源)**:`ubfi` 驱动启动读**自定义 ACPI 表 UBRT**(ub_fi.c:15/37;DT 系统走 `/chosen/linux,ubios-information-table`)→ UBC 子表 → `ubc_feature`(ubc.c:664)→ `ubase_get_ub_feature()`(ubase_ubus.c:670)→ **rm_tp/rc_tp/um_tp 能力位**(udma_main.c:765-771)+ CNA/EID 范围/UB 控制器拓扑。**同一颗芯片,不同 BIOS 镜像可以报出不同 TP 能力位**。改它 = BIOS/UBIOS 升级(厂商;个别项未必在 setup 菜单开放)。
  ④ **驱动常量**:`max_msg_len=0x10000`(udma_main.c:942)、`jetty_in_grp`(:997)、cqe_size。
  **判读规则(两环境差异)**:TP 能力位(rm_tp/rc_tp)不同 → **BIOS UBRT 不同**(硅片可能一样);数量/深度/SL 表不同 → 芯片控制面固件(资源划分策略/固件版本);尺寸/atomic 不同 → 设备固件或硬件版本;chip_id/hw_ver 不同 → 真硬件不同;port state/active_mtu/speed 是**运行时链路协商**(线缆/交换机,每次可变)。运行期均不可改(urma_admin 无 set-caps;sysfs 可写子集仅 eid/ns/SL)。
  **对工具链**:RTP(UB-G)可用性=③ 的 rm_tp 位 + ① 的 RTP SL 槽;若某环境缺,**不是运行时开关能开的**——要么 BIOS 层没提供(刷 BIOS/换机),要么芯片固件没使能(厂商刷固件)。
- **拆除必先排干(改动八,2026-12-05 落地;2026-12-07 连接级策略被协同握手取代,见下条)**:ASU3 整机失联链 = unbind/unimport 时在途 WR 撞已拆 TP → 固件报 TP_UNEXPECTED_OPCODE(tpn=0)而非 TPID_FLUSH_DONE → 驱动无条件整卡 ELR → skip-activate 窗口打死不可重启 daemon。进程级配方仍在 host_server.c teardown 标签:`urma_modify_jetty(→URMA_JETTY_STATE_ERROR)`(失败不中断)→ `drain_jfc(cq, 1)` 等待 `URMA_CR_WR_FLUSH_ERR_DONE`(batch 16/retry 100×10ms,**只计空转轮询**,CQE 流动重置计数)→ unregister/delete;成功日志 "teardown: flush-done CQE received, TP quiesced",超时 "drained best-effort"。RM+UB 全程不 bind/unbind(只 import_ex/unimport)——unbind 正是内核 `udma_close_ue_rx` 放大器的入口(单 TP 去激活升级设备级 deactivate)。**原连接级补救(conn_drop 内 drain(0)+unimport)机制上无效已被删除**:FLUSH_ERR_DONE 只有 jetty 置 ERROR 才产生(共享 jetty 不能按连接置 ERROR);炸的 WR 是客户端→server 方向,不经过 server 的 JFC——server 既看不见也拦不住。
- **拆除链协同握手(2026-12-07 落地,拆除链修复规格书缺陷一;同日 review 修订 P1/P3;**其中 live 路径 unimport 策略已被 12-08 缺陷二裁决废弃,见下条**)**:unimport 安全的前提是**两侧都排空**——这个条件可以建立,但**必须协议化**,因为信息不对称:客户端的"排空"是本地可证明事实(RM 模式 PUT 的 CQE=对端硬件已 ACK,最后一次 check_step 返回 ⇒ fabric 上该连接 WR 数为零),server 的"排空"永远无法自证(单边写绕过 server CPU)。故契约:**客户端建连即 `HELLO 1`(承诺协同语义)→ 每生命周期:quiesce(可证明)→ 发 TEARDOWN(声明静默)→ server `peer_detach`:drain_jfc(0) 非阻塞收一把已完成 CQE(review P3:共享 jetty 未置 ERROR,FLUSH_ERR_DONE 不可能出现,阻塞等=每次白耗满预算;置 ERROR 被禁止)→ unimport → `tp_cache_invalidate()` 主动失效(不等到 import 失败才发现悬垂)→ 回 TD_ACK → 客户端收到 TD_ACK 才 aiv_destroy(自己的 TP 对)**。顺序红线:server unimport 必须在客户端 TP 对销毁**之前**(TD_ACK 即该顺序保证);反序(客户端先拆、server 对死 TP unimport)是缺陷二僵尸态的疑似入口。**能力协商(review P1)**:旧客户端的 QUIT 到达时其 TP 对已销毁(旧顺序=close 后才 QUIT)——QUIT 时刻线上流量无法区分新旧协议,server 永远猜不出来,所以承诺必须由客户端**预先声明**:`c->coop` 置位于 HELLO 1;未协商连接的 QUIT **只回 OK 不 detach**(import 留给进程 teardown 清扫,泄漏策略同 conn_drop——单端升级新 server 时,旧客户端行为不劣于修复前,不会把偶发竞态变成必现反序);未协商连接发 TEARDOWN 回 `ERR NOTNEG` 拒绝。更高版本号回 `ERR VER`,降级为旧语义(泄漏,不崩)。配套:① **conn_drop 永不 unimport**——TCP close 是不可信时序,没发 TEARDOWN 就断=对端不可信=让它残留(有界泄漏:TP reuse 同 key 4 条上限、最新条目赢;进程 teardown 兜底);宁泄漏不崩溃:泄漏代价一个槽位,崩溃代价整张卡。② **进程 teardown 加残留清扫**:modify→ERROR→drain 之后遍历 slot 对残余 `c->peer` 补 unimport(此时 flush 已落地、jetty 将毁,安全);被 accept 复用覆盖掉的句柄留驱动层由 `urma_delete_context` 收。③ **QUIT 语义(随 P1 修订)**:协商过的连接 QUIT 时 peer_detach 先于回 OK(防御性:漏发 TEARDOWN 的新客户端也能拿到"OK 即 import 已拆"的保证);未协商的连接 QUIT 仅回 OK。**e2e 侧**:建连即 HELLO 1(旧 server 回 ERROR 只打 NOTE,后续 TEARDOWN 的 ack 校验自动落入"不销毁"安全路径——比旧顺序更安全,不是更不安全);每 storage 生命周期(packed/unpacked/P-reupload 轮共用一条控制连接)各发一次 TEARDOWN,P 轮 SNAPSHOT 移入握手内(quiesce→SNAPSHOT→TEARDOWN→TD_ACK→close);**TD_ACK 等不到(超时/旧 server 回 ERROR/ERR NOTNEG)则不销毁**,上下文留给进程退出收——"等不下去就硬拆"等于假声明静默,竞态原样回来。**缺陷二(同进程二次建连 get_tp_list 僵尸)按实测裁定**:协同拆除消除反序假说后大概率自愈,若仍失败,收 `urma_admin show dev <dev> tp` 双端快照+dmesg 反馈定位,**不许重启 server 掩盖**。裁决标准:① p 轮日志出现 HELLO/TEARDOWN/TD_ACK 且 watch 日志零 crash 签名+server 活;② 同一 server 进程不重启,第二轮 d bootstrap 成功;③ 数据面中途 kill -9 客户端,server 活、下轮建连成功(泄漏路径);④ 旧客户端(或退化为 `--legacy-order`)对新 server QUIT,**日志确认零 `urma_unimport_jetty` 调用**。
- **拆除策略双路径(2026-12-08,用户指令)**:吞吐要求**单连接 4 条 TP**,而 pair 配额恰好 4——一次用满,"回收或复用"是硬前提;哪条路驱动层真支持**未裁定**,故两路径共存,`UMC_DETACH_POLICY` 切换:**`reuse`(默认)**=活进程永不 unimport(12-08 P0 裁决:4/4 设备确定性复现,零 IO 也复现——协同握手全链路干净,但 unimport 后同进程 `urma_get_tp_list` 对该 EID 永久 ret=-1,重启才恢复;已排除 TP 配额/数据面/server crash;"排序假说"被 1c84b97 证伪——毒不在顺序在动作本身:unimport 摘掉本进程该 EID 的 urma 上下文,枚举依赖此上下文,摘后无进程内重建路径;perftest 从未踩过此路径,其 unimport 是进程退出事件)。句柄 retired 进 `g_residual_imports[]`(64 条,溢出留驱动层由 delete_context 收),**TP 缓存保留**——重宣布同 EID 复用活 TP(get_tp_list 每次分配新 TP);缓存句柄失效时 import 失败→仅清该条目→重查自愈,前提恰是"从未 unimport 所以枚举活着"。**`unimport`**=1c84b97 行为:TEARDOWN 后 unimport+清缓存(失败回 `ERR DETACH` 不假 ACK)。保留理由:若驱动在 unimport 时释放 TP 配额,单连接 4-TP 吞吐+重连的算术只有逐连接回收能撑——这就是裁定实验本身(teardown_smoke --rounds 3 + `urma_admin show tp` 逐轮监控);机上已知代价(枚举死亡)即切回信号,非回归。**两路共同不变式**:conn_drop 永不 unimport(TCP close 不可信时序;两策略下都只 residual_track);唯一 unimport 点=进程 teardown(reuse 下是唯一,modify→ERROR→drain 后残留表+活跃 slot 全扫——perftest 配方语义成立的唯一场合);客户端都在 ACK 后才销毁;TD_ACK 语义随路径(reuse=静默已确认+连接作用域释放+对象常驻待复用,退役 import 是被动的——server 指向对端的 WR 只存在于活跃轮内;unimport=import 真已拆)。**裁定矩阵**:reuse 路径若同进程 ≥3 轮建连全 PASS→缺陷二闭合;unimport 路径若第二轮建连仍 PASS 且 `urma_admin show tp` 显示配额归还→TP 回收可行,吞吐形态走 unimport;若 unimport 后第二轮 NDESC 即 `ERROR tp query failed`→1c84b97 裁决在贵环境同样成立,锁死 reuse。**多 TP(4 条/连接)是后续协议工作**:当前 DESC/IMPORT 只传单 tp_handle,缓存单条目;吞吐形态需要 per-EID 多条目缓存+协议带 TP 集合,挂 P4 一并改。**附:§2.4 未闭合项**——第二次 idle TEARDOWN 后观测到 ASU3 整机失联约 50 分钟(历史第 3 次),dmesg 未取证;若证实非人为,unimport 的设备级副作用同样被 reuse 稳态路径移除。
- **TP 缓存单条目(review P4,登记不改;12-08 后升级为吞吐阻塞项)**:`g_tp_cache` 全局一条,不分 EID。12-08 双路径落地后 reuse 路径已不再主动失效缓存(只剩 import 失败清条目自愈),但单条目意味着多 EID 交替必 miss → 每次 miss 走 `urma_get_tp_list` → 每次查询分配新 TP(无删除 API、pair 上限 4)——**而吞吐要求单连接 4 条 TP:当前协议(DESC/IMPORT 单 tp_handle)+单条目缓存根本装不下,多 TP 支持必须连同本项一起改**:缓存按 EID 分键且每 EID 数条(挂 `g_eid_registry`),协议带 TP 集合。多客户端并发(8-NPU P&D)下既是互踩缓存又是 TP 表位(128)消耗放大器。**P&D 并发化/多 TP 吞吐之前必改**。当前单客户端冒烟无影响。
- **IMPORT 确认行带 tp 回显(改动四收尾)**:RTP 反向 import 成功后 server 回 `OK <client_tp>`(回显收到的五元组 tp),客户端(e2e reciprocal 回调)校验回显与发送一致——串话/损坏在建联期暴露,不拖到数据面 -55。CTP 路径回复保持 `OK`(无 tp 概念)。
- **P/D 分离镜像复用(2026-12-06 落地)**:一次性建联下每轮完整 P→D 后再操作 ASU 必挂(上述崩溃链),P 写是稀缺资源——server 侧把 P 所写内存**只存脏页**成镜像,D-only 轮从文件复位状态。硬契约:① **脏页检测只有指纹一条路**:单边 URMA 写是 NPU DMA 直写物理地址,server CPU/MMU 全被绕过——mprotect 页保护、/proc soft-dirty、userfaultfd 全是 CPU fault-path 语义,设备 DMA 一概不触发;响应侧 CQE 通知则要改被测协议本身,冒烟工具不能动 B-stack。故 SNAPSHOT = 全 buffer 与 0xa5 基线 memcmp(本协议干净页由 memset/CLEAR 确立),不同即脏;整页恰为 0xa5 的漏检概率 2^-32768/页,接受。② **写文件前必查磁盘**(statvfs 留 64 MiB 余量,不足拒绝并记日志,不写半个文件;`statvfs` 目标用必然存在的 endpoint YAML——快照文件首轮不存在,statvfs 需要已存在路径,同目录即同文件系统)。③ **原子落盘**:写 `.tmp` 后 rename,中断不毁上一份镜像。④ **文件格式 v1**:32 字节头(magic/版本/容量/脏字节总数/页数)+ 每页 16 字节记录(u64 off + u32 len + u32 CRC32)+ 数据页;容量不符=几何不同,拒绝;恢复逐页 CRC+回绕安全边界检查(先分侧比较再加法)。⑤ **RESTORE 失败必显式报错**:D 轮拿空白 buffer 静默跑等于浪费整轮。⑥ P 轮收尾先 `CLEAR`+重传 packed 基准再 SNAPSHOT——两轮 packed/unpacked 写路径会留下混合几何,镜像必须与 D 轮重建的校验源逐字节一致。控制面新增 `SNAPSHOT`(回 `OK <脏页数>`)/`RESTORE` 命令,server 启动 `UMC_RESTORE_IMAGE=1` 注册前自动载镜像(失败即退出);e2e `--phase p|d|full`(run_e2e.sh 经 `KVIO_E2E_PHASE` 注入)。
- 错误签名速查:

| 签名 | 根因 |
|---|---|
| EPERM(1) + cmd 48 | 普通 import 走了兼容层、TP 配置全零 |
| EINVAL(22) | peer_tp_handle 为 0 |
| tpn=0 | TP 未激活 |
| 0x3002 + 空 CQ | TP 查找/槽位不匹配(**不是** PSN) |
| 128100 | RaSetTpAttr 重传参数被拒——**正常 UB-G 噪声,忽略** |
| 528101 | trans_mode 非法值 |

## 5. 代码地图(本仓)

| 文件 | 角色 |
|---|---|
| `csrc/kvio_urma/runtime.cpp` | `NativeContext`:`open()`(UB-C,勿动)、`open_local`/`open_wire`(两阶段)、`import_peer`(RTP EXP import 契约)、TP 查询(最新条目+override);C 入口 `kvio_urma_create` / `_create_wire` / `_attach_wire` / `_local_eid` |
| `csrc/kvio_urma/endpoint.hpp` | `read_endpoint`(文件流)、`parse_desc_line`(wire DESC 行→同一 map 形态,import_peer 无差别消费)、`resolve_transport`、`peer_tp_handle`、`select_priority` |
| `csrc/kvio_urma/endpoint_test.cpp` | CPU 契约测试(含 DESC 行解析用例;g++ 直编,build_env 全 tier 跑) |
| `csrc/attention/dsa_kv_gather/urma_context.cpp` | torch custom class `Context`(`torch.classes.kvio_ubc.Context`):`initialize`(UB-C)/`initialize_wire`/`attach_wire`/`local_eid`。**编在主扩展 `vllm_ascend_C` 里**(SOC_VERSION=ascend950 时),不在 wheel——改这里必须重编 vllm-ascend 本体 |
| `csrc/kvio_urma/torch_extension/ubc_kv_ops.py` | Python 包装:`aiv_init` / `aiv_init_wire` / `aiv_attach` / `local_eid`(纯 wrapper,wheel 分发) |
| `vllm_ascend/distributed/kv_transfer/sparse_kv_offload/kvio_urma.py` | `KVIOPrimitiveURMA.__init__` 的 bootstrap 分支:phase1 → `local_eid` → `kvio_urma_bootstrap` 回调 → phase2 |
| `benchmarks/ub_kvio_minimal/host_server.c` | 冒烟 server:多连接 select、`serve_line` 命令梯(CRC/QUIT/TRANSPORT/NDESC/DESC/EID/TP/IMPORT/FILL/CLEAR/VERIFY)、EID registry、ras 帧处理 |
| `benchmarks/npu_urma_minimal/native_backend_e2e.py` | 冒烟驱动:`--bootstrap` 模式、ras 帧发送、`~/kvio-build` 自动发现 |
| `tests/ut/distributed/kv_transfer/sparse_kv_offload/test_kvio_wire_bootstrap_contract.py` | AST 契约测试:锁两阶段顺序、endpoint 文件豁免、回调校验(NPU-only 代码走 AST 路线,仓库既有模式) |
| `csrc/kvio_urma/build_env.sh` | 分层构建入口:`--tier cpu\|native`、`--with-wheel`、`--with-server`;产物固定 `~/kvio-build` |
| `benchmarks/ub_kvio_minimal/B_STACK_RUNBOOK.md` | 操作手册(编译/安装/跑/故障表) |

线协议(应用层,可扩展):`\n` 终止命令。现有:`FILL/CLEAR/VERIFY/CRC/QUIT/EID/TP/IMPORT/DESC` + 本设计新增 `TRANSPORT`(查询 server transport)、`NDESC <eid_hex>`(announce+请求描述)。DESC 答复格式:
`DESC <eid_hex32> <jetty_id> <qp_hex128> <key_hex256> <addr> <size> <tp_handle>`(tp=0 即 CTP)。

## 6. 参考代码仓与文档

**本地参考 checkout(设计期真实读过的代码,工作区 `D:\code\nids-blue\` 下):**

| 本地目录 | 代码仓 | 内容 / 本设计引用点 |
|---|---|---|
| `openeuler-umdk/` | <https://atomgit.com/openeuler/umdk> | **liburma 源头**。`src/urma/lib/urma/core/include/urma_api.h`(server 唯一链接依赖的 API 语义);TPSA/urmad(TP 管理);`build_env.sh` 的 `UMDK_ROOT` 探测路径即对准此仓布局 |
| `LingquLab-hcomm/` | <https://github.com/LingquLab/hcomm> | **HCCP 协议栈源码**。`src/platform/hccp/rdma_service/rs_socket.c` 的 `SOCK_CONN_TAG_SIZE`/`SOCK_CONN_DEV_ID_SIZE` 帧逻辑 = 我们 ras_tcp 兼容帧的出处;白名单(wlist)行为;RaSocket API 语义 |
| `openeuler-ubs-comm/` | <https://atomgit.com/openeuler/ubs-comm> | hcom 通信栈(C API 层)。HCCP 设备属性/建链结构的开源对照 |
| `openeuler-kernel/` | <https://atomgit.com/openeuler/kernel> | UB 内核侧:`drivers/ub/*`(ubcore/uburma/udma),TP/JFS/JETTY 的内核接口与 ioctl 语义 |
| `openeuler-kernel-gitee/` | <https://gitee.com/openeuler/kernel>(同上镜像) | 备用镜像 |
| `hicann-driver/driver-master/` | 无 git(GitCode zip,`.gitcode` 标记) | 驱动层源码;`host_server.c` RaSocket 第三 provider(libascend_hal.so HAL-direct 后备)的依据 |
| `hicann-runtime/runtime-master/` | 无 git(GitCode zip) | ACL runtime 层源码 |
| `lingqulab-shmem/shmem-master/` | 无 git(GitCode zip) | HCCL shmem 语义对照 |

注意 `openeuler-umdk` 是本地源码 checkout,但**线上正仓**是 AtomGit(前表 gitee 已提示迁移)——引用链接以 AtomGit 为准。

**ras wire 帧的完整协议(hcomm `rs_socket.c`,含白名单机制——后续 agent 必读):**

帧 = 192B tag(NUL 填充)+ 64B 十进制 phyId 文本(NUL 填充)。服务端 accept 后先读满 256B,然后分岔:

- `wlistEnable == 1`(白名单开,**hccp_service 守护进程的默认值**,param.c 解析失败/缺省都落 ENABLE):
  1. `rs_socket_fill_wlist_by_phyID`(rs_socket.c:116)构造期望条目:tag 取帧内 tag;若 server 绑定的是 VNIC IP(设备命名空间),TCP 源 IP 不可信,则用帧内**十进制 phyId 经 HAL `DlHalGetDeviceInfo` 反查 VNIC IP** 当作真实 remoteIp——这就是 64B phyId 字段的存在意义;
  2. `RsFindWhiteList`(按 server IP)→ `RsFindWhiteListNode`(tag+remoteIp+family 三元组匹配)→ `connLimit >= 1`;
  3. 回 6 字节应答:**`a5a5a` = 通过 / `5a5a5` = 拒绝**;通过则 `connLimit--`;
  4. 白名单条目不在配置文件里——运行时经 **HDC RPC `RA_RS_WLIST_ADD`(21)/`_V2`(40)** 注入(ra_hdc_socket.c 有 V1/V2 接口版本协商,处理器表 ra_adp.c:1562);
  5. 客户端 `RsSocketClientValidSync`(rs_socket.c:957)等这个 6 字节应答:收到 `a5a5a` → `VALID_SYNC`(建链完成);`5a5a5` 或脏数据 → 关连接重连。
- `wlistEnable == 0`(白名单关):**TAG_SYNC 即建链完成,不校验、不应答**——client 发完帧即认为连接可用(rs_socket.c:1332-1335 两分支)。
  UB 生产路径(ping_mesh 对 RDMA_V2)显式传 `--whiteListStatus=0`(ping_mesh.cc:284);PEER 模式则手动开(communicator_impl.cc:3149)。

**执法者住在哪(部署事实,代码锚点):** 校验代码跑在"拥有 listener 的那个进程"里(rs_epoll.c:91 `RsWlistCheckConnAdd` 在 accept 路径上)。生产部署下那个进程是 **hccp_service.bin,跑在每个 NPU 的 AI CPU(device OS)上**:TSD 拉起并监督它(param.c 参数全部 "from TSD",main.c 启动完成要 `SendStartUpFinishMsg` 上报 tsd.h),CMake 把它打进设备包(`generate_device_hccp_package`),listener 绑芯片 VNIC(设备网络命名空间,RoCE 网)。但注意两点权力都不在 AI CPU 自己手里:① 开关 `whiteListStatus` 是 **host 客户端起服务时经 `rtNetServiceOpen` 的 extParam 传的**(ping_mesh.cc:283 `TsdProcessOpenInit` 就在拼 `--whiteListStatus=...`),由 TSD 转传;② 白名单条目是 **host 客户端建连前经 HDC RPC 自注册**的(tag+IP)。AI CPU 侧只做比对+发 a5a5a/5a5a5——本质是"客户端先自报家门、服务端准入"的门禁,不是服务端自主的黑名单。同一段代码也可跑在 host 进程里:PEER 模式 in-process listen(ra_peer.c:152),communicator_impl.cc:3149 手动开白名单。**本工具链不涉及:冒烟 server 是纯 host 进程、白名单关;这个门只影响 UCM 端局连生产 hccp 时。**

**"自报家门"的两层语义(谁登记,agent 别搞错):** ① 发帧——**每个客户端每条连接都必须发** 256B 帧,这是 wire 协议本体(TAG_SYNC 状态),与白名单开关无关,关着也照发。② 白名单登记——**不是客户端向 server 自报,是收端预存期望名单**:hccl_socket_manager.cc:100 注释原文即"填加向本端创建链接的客户端 RANK+IP 白名单",全部 AddWhiteList 调用点都在 listener 侧(遍历 serverSocketMap_,可一次批量登记整个 rank 表,如 hccd_impl_pml.cc:686 按 userRankSize 批量);tag 两端从同一拓扑数据确定性推导,client 发帧带的与 server 预存的天然一致。客户端的帧只是"出示门禁卡"——能不能进取决于保安名单里有没有这张卡,而名单是收端按拓扑提前录入的。每条目带 `connLimit` 准入额度,过检减一。**对本工具链的含义**:KVIO 客户端不在 HCCL 拓扑里,若端局连的生产 hccp 开着白名单,没人预登记我们 → `5a5a5` 拒;所以 UCM 路径要么对接 wlist=0 的部署(UB 生产恰是),要么把"服务侧登记 KVIO 客户端"做成集成点。

**本工具链的取舍**:冒烟 host_server 只复刻 `wlistEnable==0` 分支(吞帧不校验,与生产 kv_hash_staged_server 的"只吞 256B"设计一致);冒烟 client 无条件发帧、不等 `a5a5a`。**UCM 端局客户端连生产 hccp 时必须补 ClientValidSync 逻辑**(生产 hccp 默认 wlist ENABLE,不等应答会拿到把帧当数据的服务端或被拒)。host_server 的 `peer_dev_id=` 日志只是信息回显,未做 VNIC 反查——够冒烟用。

**开源线上仓(供 agent 自行 clone):**

- **umdk(openEuler,AtomGit)**:<https://atomgit.com/openeuler/umdk> — URMA 用户态库(liburma)、TPSA(TP 管理代理)、CAM(SuperPOD 通信加速,北接 vllm/sglang)、URPC/ULOCK/USOCK。构建走 Bazel(`src/urma/urma_bazel.sh`),openEuler 内核 6.6 + ub 内核模块。
- **LingquLab/hcomm(GitHub)**:<https://github.com/LingquLab/hcomm> — HCCP 通信栈实现(rs_socket.c、白名单、RaSocket 服务)。
- **openEuler/ubs-comm(AtomGit)**:<https://atomgit.com/openeuler/ubs-comm> — hcom C API 层。
- **openEuler/kernel(AtomGit)**:<https://atomgit.com/openeuler/kernel> — UB 驱动层(drivers/ub)。
- **本仓** B 栈即 `csrc/kvio_urma`(见 §5)。
- CANN 开源范围仅算子层(`cann-ops`,gitee 已停维护迁 GitCode)。

**闭源边界(修正过的结论,别再犯同样检索错误):**

- `gitee.com/ascend/hccl` 与 `gitee.com/openeuler/hccp` 是 404,**但"搜不到 hccp 公开仓"≠ hccp 闭源**——正解是 HCCP 实现在 LingquLab/hcomm 与 openeuler/ubs-comm 两个仓(见上表,本地已验证)。查 HCCP/链路配置行为:先 grep 这两个仓,再黑盒(`strace -e trace=openat` 看文件加载顺序、`strings` 反推 schema、`ASCEND_GLOBAL_LOG_LEVEL=3` 日志)。
- `libhccl`(与 HCCP 协议栈同名的预编译库文件)本体:以本地 `LingquLab-hcomm`/`hicann-*` checkout 与 CANN 安装树为准比对产物,未逐一确认其构建出处——需要时用上述黑盒手段定位配置加载。
- `libra`:**就是 hcomm 仓的 rdma_agent**(公开 API 头即 `hccp.h`/`hccp_ctx.h` 的 `Ra*`/`RaCtx*` 函数族),源码在 LingquLab-hcomm/`src/platform/hccp/rdma_agent`;CANN 只是把它编译进 toolkit lib64。行为疑问先读那个仓。
- `libtsdclient` / `libruntime` / TSD 守护:真正闭源的 CANN 内部(`TsdProcessOpen` 协议在 hcomm test depends 里有头文件副本,本体不公开)。

**NIDS 内部设计文档(不在任何代码仓;在本工作区根目录的剪贴板文本文件,内容宝贵,接手前必读——其中结论已蒸馏进本文件 §3/§4):**

- `UB-G 路径相对 UB-C 的核心.txt` — RTP/CTP 差异、双句柄交换、trans_mode 枚举、128100 结论
- `建联与数据路径代码历史易错点清单.txt` — 错误签名全集、DevBaseAttrT 少 148 字节历史、TP 缓存规则、MR 发布被交换机丢
- `kv_hash_staged_ser.txt` — 生产 server 设计:UCM SQE/CQE 任务分发、plain-TCP 控制面、三阶段启动、teardown 顺序、P→D 检测、300s 空闲回收(该 server 的源码仓不在此工作区,文档为唯一载体)

**A 栈(废弃但 wire 协议参照):** `nids_container_e2e` 预编译包——**在本仓内**(`vllm-ascend/nids_container_e2e/`,含 libumc*.so 与其 README);其源码树(commit 93cfae2)不在此工作区。

## 7. 端局方向(未开始,前置条件:冒烟 PASS)

用户选定的终局:**native 客户端学 UCM 协议**,对接 kv_hash_staged_server 式任务分发 server(client UCM SQE → server recv slots → server 主动 urma_read/write client MR + CQE 回写)。本冒烟的 ras 帧 + NDESC/DESC wire 已是第一步。**冒烟不过不要开工**。

## 8. 本环境的坑(接手即避)

- **参考 checkout 就在本地**:工作区根 `D:\code\nids-blue\` 下有 8 个仓(umdk/hcomm/ubs-comm/kernel×2/hicann×2/shmem,见 §6 表)——查 HCCP/URMA/驱动行为**先 grep 本地**,不要先上网搜再得出"闭源"结论(本会话犯过:hccp 被误判闭源,实际 LingquLab/hcomm 就是)。
- Windows 开发机无编译器:server 侧验证 = `scratch\check_host_server_syntax.py`(须 PASS)+ 括号配平;Python = `py_compile`;C++ = 通读 + CPU 契约层在目标机跑。
- A5 推送/拉取从本机:`git -c http.sslBackend=openssl push <token-url>`(schannel 报 SEC_E_NO_CREDENTIALS;token 在 `D:\github_classic.txt`,直连失败重试 8 次)。ls-remote 验证远端头。
- A5 中转包:`git archive --format=tar.gz --prefix=vllm-ascend/ -o <path> HEAD`。
- 气离网 A5 pip 三标志:`--no-deps --no-index --no-build-isolation`(缺 `--no-deps` 的 force-reinstall 会去解析依赖 → connect timeout)。
- wheel 版本已改为源码注入(`KVIO_UBC_VERSION=0.1.0.g<sha>`);仍见 "same version installed" 就 `--force-reinstall`。
- `urma_context.cpp` 变更 → 必须重编 vllm-ascend 本体(`pip install -e .`),wheel 只是 wrapper;症状 `Context has no attribute initialize_wire`。
- 历史错误别重犯:曾把 "UMC_PEER_EID startup 完成端点" 写进 README(与 TP 时序矛盾,已改);曾让 EID announce 不更新 per-conn 状态(第二个客户端会拿到第一个的 TP,已修);驱动曾不发 ras 帧(首命令被吞,已修)。

## 9. 仓库纪律

- Conventional Commits + `-s` 签署(AGENTS.md);新功能要带测试(CPU 契约 / AST 契约 / UT);env 变量集中 `envs.py`(`UMC_*` 是 C 侧遗留命名,豁免但 README 要写)。
- 一切 UB-C 回归不可接受:改 UB-G 前先确认 `open()`、文件流、ra_socket 单连接路径行为不变。
