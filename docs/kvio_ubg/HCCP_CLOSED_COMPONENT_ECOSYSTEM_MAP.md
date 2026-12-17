# HCCP 闭源组件生态地图:SVM / libibv_extend.so / GDR 在哪、是什么、怎么验证

> 调查日期:2026-12-13。对象:LingquLab/hcomm(master `627f3d1`,2026-04-14)。
> 主题:把 HCCP 依赖的**全部闭源组件**钉死——每样东西的开源状态(哪个仓/分支)、在机器上的载体(.so)、vendor 头文件里能读出什么。
> 顺带一个新发现:**verbs 侧其实有两代"直通设备内存"通道**——老一代 GDR(照抄 NVIDIA GPUDirect RDMA 的 peer-ops 模式)、新一代 NDA(队列本体进设备内存)。
> 所有 `文件:行` 实测。

## 0. 结论先行

| 你问的东西 | 开源仓位置 | 机器上的载体 | 备注 |
|---|---|---|---|
| **SVM 绑定**(`DlHalMemBindSibling`) | ❌ 无开源实现;hcomm 只有 thin wrapper(`common/dl_hal_function.c:304-309`) | **`libascend_hal.so`**(dl_hal_function.c:243 dlopen) | 实现全在闭源 HAL |
| **UB 段注册**(`DlHalMemRegUbSegment`) | 同上,wrapper 在 dl_hal_function.c:632-637 | 同上(libascend_hal.so) | NDA 的内存注册底座 |
| **NDA 扩展**(`ibv_open_extend` 等 15 个 API) | ❌ 只有头文件 `external_depends/nda/ibv_extend.h`;wrapper 在 `dl_nda_function.c` | **`libibv_extend.so`**(dl_nda_function.c:68 dlopen) | 队列直通设备内存 |
| **GDR 扩展**(`ibv_exp_create_qp` 等) | ❌ 头文件 `external_depends/rdma-core/providers/hns/verbs_exp.h` + `peer_ops.h`;wrapper 在 dl_ibverbs_function.c:353-374 | **`libhns-rdmav17.so` / `libhns-rdmav25.so` / `libhrn0-rdmav17.so`**(三代回退探测,dl_ibverbs_function.c:300-317) | 老一代直通(数据面) |
| **海思 RoCE 主驱动** | ❌ 头文件 `external_depends/rdma-core/providers/hns/` 共 9 个 | **`libhrn3-rdmav34.so`**(dl_ibverbs_function.c:492)+ 上面三代 | rdma-core provider 风格 |
| **urma**(对照项) | ✅ **openEuler 开源**(urma/ubase/ubcore,另见 URMA_UPSTREAM_ISSUE_SURVEY.md) | `liburma.so`(机器 `/usr/lib64/`) | 唯一真开源的用户态接口族 |
| 这些在我们分析过的开源仓里有吗 | **hcomm 有头文件+wrapper;其余全部没有** | — | 闭源二进制只能上机器找 |

**一句话**:整个"UB-C 直通"用户态栈,开源的部分只有 **hcomm 一个仓**(还是单提交快照),而且它开源的只是**胶水层**——所有硬逻辑(队列布局、SVM、UB 段注册、doorbell 语义)都在 5 个闭源 .so 里。

## 1. hcomm 仓的形态:单提交快照,无历史

```
git rev-list --count HEAD  →  1
唯一 commit: 627f3d1 "fix log" (2026-04-14)
分支: master(唯一)
```

**这意味着**:
- NDA/GDR/SVM 代码是**随快照一次性出现的**,没有引入时间线、没有演进史;
- 想知道"哪个 CANN 版本开始有 NDA"这类问题,**git 考古不可行**,只能:① 盯 [LingquLab/hcomm](https://github.com/LingquLab/hcomm) 的后续 push(diff 老快照);② 上机器对 .so 做 `strings`/`nm`(§6);
- 该 org 的其他仓(hcomm/shmem/SimAI/aicb)都是同款模式(华为内部仓 squash 后镜像出来)。

## 2. 闭源 .so 家族全景与加载链

HCCP rdma_service 进程启动时的 dlopen 顺序(dl_ibverbs_function.c:536-567 `RsApiInit`):

```
RsApiInit
├─ ① libibverbs.so                 社区标准 verbs(open/pd/cq/mr)
├─ ② libhrn3-rdmav34.so            海思 RoCE 主驱动(rdma-core provider,HRN v3.4)
├─ ③ libibv_extend.so              ★NDA(队列直通设备内存)
└─ ④ [CUSTOM_INTERFACE] RoCE user so,按代回退探测(:300-317):
     libhns-rdmav17.so  → SO_TYPE_EXP(老)
     libhns-rdmav25.so  → SO_TYPE_EXT(中)
     libhrn0-rdmav17.so → SO_TYPE_EXP(新一点的 host 型)
     (提供 ibv_exp_* :GDR 通道)
另: HAL 层独立 dlopen  libascend_hal.so  (dl_hal_function.c:243,AscendHalDlopen)
```

**命名规律**(可当"考古工具"用):`hns` = 海思网络系统 NIC 家族;`hrn` = Huawei RoCE NIC;`rdmavNN` = 用户态驱动 ABI 版本;`hrn0/hns-` 前缀差异对应 host 型/设备型部署。**v17→v25→v34 的代际跨度说明这套 verbs 私有扩展已经演化了至少四代**——GDR 是老代,NDA(ibv_extend 3.1.0)是现役代。

## 3. `external_depends/` 深读:28 个 vendor 头文件,每组的情报量

### 3.1 `nda/ibv_extend.h` —— NDA(已在 NDA 专题文档里全解)

15 个 API + 三旋钮(`QBUF_DMA_MODE_INDEP_UB`/`DB_MAP_MODE_UB_RES`/能力位 NDR|NDA)。**要点**:闭源驱动通过 `ibv_extend_ops` 回调(`alloc/free/memset_s/memcpy_s/db_mmap/db_unmap`)把"内存从哪来"外包给上层——HCCP 注入 `RsNdaUbAlloc`(分配 NPU SVM 内存 + 注册 UB 段)实现直通。

### 3.2 `rdma-core/providers/hns/` —— 9 个头,藏着 GDR 通道(本文新发现)

这是海思 RoCE 用户态驱动的**完整 verbs 层头**,比 ibv_extend.h 信息量大得多。关键三件:

**(a) `verbs_exp.h` —— GDR QP 模式**:

```c
struct ibv_exp_qp_init_attr {        // :72-85
    struct ibv_qp_init_attr attr;
    int gdr_enable;                  // ← GDR 开关(rs_drv_rdma.c:906 直接 qpInitAttr.gdr_enable = qpMode)
    int lite_op_support; int mem_align; int mem_idx;
    unsigned int udp_sport; unsigned int ai_op_support;   // ← AI(NPU)专用 ops
    unsigned int qp_cstm_flag;
    unsigned int use_resv_mem; unsigned int resv_mem_pool_id;  // ← 保留内存池!
    ...
};
```

调用点(rs_drv_rdma.c:892-917 `RsDrvExpQpCreate`)证实三种 QP 模式:
- `RA_RS_OP_QP_MODE` → `dbIndex = qpResp.qpData.qp_info`(**QP 创建时驱动把 doorbell index 回给用户**);
- `RA_RS_GDR_ASYN_QP_MODE` → 同上(GDR 异步模式);
- `RA_RS_GDR_TMPL_QP_MODE` → `sqIndex = qpResp...qp_info`(**GDR 模板模式,共享 SQ 的下标**)。

**(b) `verbs_exp.h` —— 共享 SQ 结构**(:50-70):

```c
#define IBV_EXP_WQE_ENTRY_LENGTH   64      // WQE 64 字节(和我们 UB 的 WQEBB=64 一致!)
#define IBV_EXP_SHARED_SQ_DEPTH    128     // 共享 SQ 深度 128
struct ibv_exp_gdr_share_sq { int index, sq_depth, temp_depth, db_depth, dfx_depth,
                               sq_offset, ..., max_sq_num; };   // 一个池子切多 QP 用
struct ibv_exp_gdr_temp_wqe { pthread_mutex_t wqe_mutex; ..., *bitmap; };  // 临时 WQE 池,位图分配
```

**这就是"AICPU 模板 SQE + 共享 SQ"的 verbs 侧原型**——多个轻量 QP 共享一条 SQ,doorbell/DFX 各占独立段。

**(c) `peer_ops.h` —— 照抄 NVIDIA GPUDirect RDMA 的 peer-ops**(头文件里中文注释都保留着):

```c
struct ibv_exp_peer_direct_attr {         // :27-31
    uint64_t peer_id;                     // "peer id,代表每个GPU的编号"
    uint64_t (*register_va)(void *start, size_t length, uint64_t peer_id,
                             struct ibv_exp_peer_buf *pb);  // "将va地址注册到device,返回一个device ptr"
};
enum ibv_exp_peer_op { IBV_EXP_PEER_OP_DB };   // 唯一的 op:写 doorbell
struct peer_op_wr { ..., union { struct { uint64_t data, target_id; } qw;
                                  struct { uint64_t db_addr, db_val; } db; } wr; };
struct ibv_exp_peer_commit { struct peer_op_wr *storage; uint32_t entries; };
```

这套 API(名字、结构、语义)**逐字段对应 Mellanox 早年的 GPUDirect RDMA peer-ops 提案**——把 NPU 当"peer 设备"编号,host 侧库替它注册 VA、NPU 侧直接提交 doorbell 写。**这是 1825 上"NPU 敲网卡门铃"的第一代方案**。

**(d) 其余情报**:`roce_process_sign{tgid, devid, vfid, sign[49]}`(:43-48)——**跨进程 MR 注册签名**(AICPU 进程替 host 进程注册 MR 时的身份凭证,910_96 的 jetty tgid 用 aicpuPid 是同族机制);`IBV_WR_RDMA_WRITE_WITH_NOTIFY = 0x16`(verbs 没有的操作码,海思私有加的);`hns_roce_u_hw_v2_qp.h` 等硬件层头(寄存器/QP 上下文布局,研究 1825 微架构的一手材料)。

### 3.3 其他组(一句话)

`ubengine/`(urma 7 个头——真开源生态的镜像头)、`host_lite/`(轻量 RoCE:AICPU 侧不带完整 rdma-core 时的瘦身版)、`ccu/`(950 CCU 用户态接口)、`net_adapt/`(socket 适配)、`inc/log/`(hccp 日志)。

## 4. 两代直通通道对比:GDR(verbs_exp)vs NDA(ibv_extend)

| 维度 | **GDR**(老) | **NDA**(新) |
|---|---|---|
| 头文件 | rdma-core/providers/hns/verbs_exp.h + peer_ops.h | nda/ibv_extend.h |
| .so | libhns-rdmav17/25、libhrn0-rdmav17(三代) | libibv_extend.so(3.1.0) |
| 模式来源 | **复刻 NVIDIA GPUDirect RDMA peer-ops** | 原生 UB 域设计 |
| 队列(SQ/RQ/CQ) | **仍在 host 内存**(共享 SQ 池 + 临时 WQE 位图) | **进 NPU 设备内存**(QBUF_DMA_MODE_INDEP_UB + UB 段注册) |
| 数据 MR | 设备内存直通(peer register_va 返回 device ptr) | 同为设备内存(SVM + UB 段) |
| doorbell | peer commit(NPU 提交 `db_addr/db_val` 写)/ qpResp 回 dbIndex | mmap 给 aicpuPid(roce_mmap_ai_db_reg)/ UB 资源寻址(guid+res_id+offset) |
| QP 形态 | 1 池多 QP(共享 SQ,128 深,WQE 64B) | 每 QP 独立(EXP import,见 UB-C 文档) |
| 历史代际 | v17→v25→hrn0(至少三代) | v34 现役一代 |
| 开源调用点 | rs_drv_rdma.c:892-917(GDR QP 创建) | rs_nda.c:128-188(**只有 CQ**,QP 声明未实现) |

**演进叙事**:第一代把"数据缓冲"搬进设备(GDR,抄 NVIDIA);第二代把"队列本身"也搬进设备(NDA,UB 原生设计)——因为 A5 PoD 里 NIC 挂 UB-C,host 不再是自然的队列宿主。**注意 GDR 并没有被废弃**(rs_drv_rdma.c 还在走 `ibv_exp_create_qp` 建正式 QP,NDA 目前只补 CQ 直通)——两代并存,分场景用。

## 5. 代码位置速查

| 事实 | 位置 |
|---|---|
| hcomm 仓形态(单提交) | `git log`(627f3d1, 2026-04-14, master 唯一分支) |
| dlopen libascend_hal.so | `common/dl_hal_function.c:243` |
| DlHalMemBindSibling/RegUbSegment wrapper | `common/dl_hal_function.c:304-309/632-651` |
| dlopen libibv_extend.so | `rdma_service/dl_nda_function.c:64-79` |
| dlsym NDA 全套符号 | `dl_nda_function.c:33-59` |
| .so 加载顺序总入口 | `rdma_service/dl_ibverbs_function.c:536-567(RsApiInit)` |
| GDR 三代回退探测 | `dl_ibverbs_function.c:300-317(SO_TYPE_EXP/EXT)` |
| GDR exp API dlsym | `dl_ibverbs_function.c:353-374` |
| GDR QP 创建(gdr_enable=qpMode) | `rdma_service/rs_drv_rdma.c:892-917` |
| dbIndex/sqIndex 回传 | `rs_drv_rdma.c:914-916` |
| 共享 SQ/WQE 64B/深度 128 | `external_depends/rdma-core/providers/hns/verbs_exp.h:22-70` |
| peer-ops(GPUDirect 模式) | `external_depends/rdma-core/providers/hns/peer_ops.h:27-56` |
| 跨进程注册签名 roce_process_sign | `verbs_exp.h:43-48` |
| NDA 头(15 API/三旋钮) | `external_depends/nda/ibv_extend.h` |
| NDA CQ 创建 + UB 段注册 | `rdma_service/rs_nda.c:68-188` |
| SVM 兄弟绑定调用点 | `rdma_service/rs.c:578-613` |
| vendor 头文件全集 | `src/platform/hccp/external_depends/`(28 个 .h) |

## 6. 机器上验证(闭源 .so 的"考古"命令)

```bash
# ① 找齐五类 .so
find /usr/lib64 /usr/local -name 'libibv_extend*' -o -name 'libhrn3-rdmav34*' \
  -o -name 'libhns-rdmav*' -o -name 'libascend_hal*' 2>/dev/null

# ② 验证 NDA API 契约(对照 ibv_extend.h 的 15 个符号)
nm -D /path/libibv_extend.so | grep -E 'ibv_(open|create|destroy|query)_.+_extend|ibv_extend_'

# ③ 挖 NDA/NDR 全称、版本字符串(NDA 专题文档 §8 的空白就靠这个补)
strings /path/libibv_extend.so | grep -iE 'nda|ndr|extend' | head -50

# ④ GDR 代际(机器上装的是 v17/v25/hrn0 哪一代)
ls /usr/lib64/libhns-rdmav* /usr/lib64/libhrn*-rdmav* 2>/dev/null

# ⑤ HAL 里的 SVM/UB 段符号
nm -D /path/libascend_hal.so | grep -iE 'mem_bind_sibling|ub_segment|mem_get_attr'
```

## 7. 证据边界

1. **五个 .so 全部闭源**(libibv_extend / libhrn3-rdmav34 / libhns-rdmav17/25 / libhrn0-rdmav17 / libascend_hal)——本文对其内部的描述止于头文件契约 + hcomm 调用点;
2. **hcomm 是快照仓**,无 git 历史,无法回答"何时引入";
3. NDA 缩写全称、NDR 语义:仓内无使用点/无展开,`strings` 机器 .so 是唯一途径;
4. `libibv_extend.so` 与三代 hns 驱动的**关系**(独立库 or 由某代 hrn 提供符号)未验证——若机器上 `libhrn3-rdmav34.so` 也导出 `ibv_open_extend`,则 NDA 只是主驱动的一个面;
5. "LCNE" 在 GitHub/Gitee/搜索引擎均无开源仓(已检索),推测为 1825 NIC OS 内的闭源网络引擎组件。
