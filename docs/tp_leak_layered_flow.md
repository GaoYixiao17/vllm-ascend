# TP 泄漏分层调用流程（NPU4 ↔ ASU5，2026-12-02 实测案例）

> 起因：ASU5 压测初始化失败 `server reciprocal IMPORT failed: ERROR peer import failed`，
> ASU5 `server.log` 实锤：`TP query FAILED ret=-1 cnt=128 ... (EID-pair RTP TP quota is 4)`。
> 本文档用一张分层图回答三个问题：
> 1. "128" 这个数字堆在哪一层？
> 2. TP 泄漏到底能不能回收？（能，"只能重启"是错误结论）
> 3. 回收的操作面在哪？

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
      │  get_tp_list → IMPORT(peer TP) ────┐
      │                                    │ ①每轮进程退出:
      ▼                                    │   正常 QUIT teardown
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │   → unimport(优雅)
 ② NPU device OS (AI CPU)                  │   异常(kill/-55/teardown错)
  hccp_service (闭源 vendor RA/HCCP TP 管理)│   → 什么都不做(泄漏源!)
      │  TPSA 查表/建 TP / DEL-VTP 协商     │
      ▼                                    │
  NPU 内核 tpid_list (键=EID对+trans+type) │
  ~~~ vendor 闭源边界: 回收语义只能黑盒 ~~~ │
      │                                    │
      │  UB fabric (RTP 数据面: WQE/CQE)   │
      │  RaSocket TCP :33333 (控制面)  ←───┼──── host_server "IMPORT/EXPORT/QUIT" 命令
      ▼                                    │
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━  │
 ③ ASU5 (openEuler, 全开源可考证)           │
  host_server (自部署 /root/gyx/kvio-server, 常驻)
      │  liburma uverbs: import/unimport ◄─┘ ②服务端 reciprocal import
      ▼
  uburma 内核模块
      │  mmu_notifier: 进程死 → 自动收尸 (uobject 全量 unimport)
      ▼
  ubcore 内核
      ├─ VTP (连接对象): 引用计数 → 0 → DEL-VTP 异步协商(3s×2^n, ~25min) → 必释放 ✅
      ├─ tpid_list 哈希 (键=EID对+trans_mode+share_mode+tp_type+link_type)  ★ 128 堆在这里 ★
      │    - get_tp_list 是"创建语义": 不够就 vendor 新建, 旧条目不经协商不消失
      │    - 每对 EID 配额 4 条, 超配 vendor 拒建 → "peer import failed"
      └─ tpid_reuse 复用表 (key 命中可复用旧 TP + 恢复 PSN, 自动发生)
      ▼
  TPSA daemon ◄──(DEL-VTP 协商对端)──► NPU 侧 TPSA
      ▼
  UDMA 驱动 / NIC (200G X2)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

## 2. 泄漏是怎么滚到 128 的

每轮 e2e 都要做双向建 TP：**客户端 IMPORT（服务端 TP）+ 服务端 reciprocal IMPORT（客户端 TP）**。

```
每轮 e2e = 双向各建 TP:
  客户端 IMPORT(服务端TP) + 服务端 reciprocal IMPORT(客户端TP)
         │
         ├─ 正常收尾: QUIT → unimport → refcnt→0 → DEL-VTP 协商
         │   → tpid 表项删除/复用 → 残留 ≤4 条, 健康 ✅
         │
         └─ 异常收尾 (kill / -55 CQ 超时 / teardown RuntimeError):
             客户端进程死了, NPU vendor 侧(闭源)不保证发 DEL-VTP
             → 对端 ASU 的协商等不到回应 → 退避 ~25 分钟后只 free 本地 VTP
             → tpid_list 表项永久占位 ❌
             → 累计: 几十轮 e2e (v3~v8 + 自动轮 + 压测 4 级) × 每轮泄漏数 ≈ 128 条
```

## 3. 关键结论

1. **"TP 泄漏无法回收"是错误结论**——VTP 本体一定会释放（内核退避 25 分钟后无条件
   free，`ubcore_vtp.c:2432/2451`）；真正赖着不变的是 `tpid_list` 表项（哈希条目，不是内存泄漏）。
2. 表项不是没有清理路径，而是**依赖对端 TPSA 应答 DEL-VTP**——NPU 侧 vendor 实现闭源，
   客户端异常退出时它不配合，ASU 侧只能"放弃协商但保留表项"。
3. **重启 ASU 侧 host_server 无效**：表项在内核 `ubcore` 里，不在进程里；这也是为什么
   排障时不应优先重启。
4. **回收操作面在 NPU 侧（② 层）**：让 NPU 侧 TPSA/vendor 主动发删除，或找到 vendor 的
   TP reset/删除运维口子（类似 `ubcm_tool`）。A5 客户端的 RA/HCCP TP 管理闭源，回收语义
   只能黑盒观察。
5. 客户端侧缓解（已做）：per-EID TP 缓存复用 + e2e `bootstrap` 轮 "import + clean
   unimport"（PASS bootstrap-only round），保证优雅路径不新增泄漏；残余仅来自异常收尾。

## 4. 内核证据锚点（openEuler 源码，commit bbb8fcdcc 考证）

| 机制 | 锚点 |
|---|---|
| 进程死自动收尸 | `uburma_dev_ops.c:35` `uburma_mmu_release` → `uburma_cleanup_uobjs(REMOVE_CLOSE)` |
| DEL-VTP 异步协商 | `ubcore_vtp.c:1805` `ubcore_disconnect_vtp`，指数退避 `2^n × 3s`，9 次 ≈25min，耗尽无条件 free |
| tpid_list 创建语义 | `ubcore_tp.c:313-354` `ubcore_get_tp_list`（请求 cnt+1 条，不够则 vendor 新建） |
| RTS 不可重置（幂等 no-op） | `ubcore_tp.c:820-851` `ubcore_modify_tpid` |
| TP 复用表 | `ubcore_tpid_reuse`（键=EID对+trans+share+tp_type+stag，存 tp_handle/psn，state RESET/READY/ERROR） |
| PSN 重置工具（两端活着才可用） | `urma_modify_tp`(attr_mask 带 tx_psn/rx_psn) |

## 5. 现场（2026-12-02）

- ASU5 `server.log`: `TP query FAILED ret=-1 cnt=128 local_eid=…ff00:0f06 peer_eid=…b67a:3706`
- NPU4 device OS `urma_admin show dev udmac0d0e3 tp`：tpid_list 已累积 103 条（多对端累计）
- 压测四级（G=45/500/2000/8000）全部在初始化阶段同错，与拉取量级无关
- 待定：NPU 侧 vendor 回收口子（等外部结论），确认后从 ② 层清 128 条表项，压测再继续
