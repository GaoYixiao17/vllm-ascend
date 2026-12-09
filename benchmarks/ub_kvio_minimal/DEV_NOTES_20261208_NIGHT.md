# 开发留档：2026-12-08 夜班现场自改与裁定（给外包补开发用）

> 场景：路径 B（UB-G 轻量 e2e）在苏州 A5(host46, npu6) ↔ ASU4(7.246.124.204) 联调。
> 用户授权：测试途中遇错可以现场自改继续测，但必须留文档。本文即留档。
> **所有 patch 都只在 host46 的部署副本上验证过，尚未回迁 git 分支——外包确认后按本文回迁。**

## 1. 已验证有效的 patch（建议回迁）

### 1.0 ⚠️ 原 §1.1（mem_key 打满 128B）已被撤销——两栈契约冲突
- mem_key 128B 全量 patch 只满足 A 栈 umc 解析器；但 B 栈 `endpoint.hpp
  parse_desc_line` 按 DESC 行实际 hex 长度/2 定 `mem_key.size`，且
  `runtime.cpp:446` 强校验 `mem.in.key.size == sizeof(urma_seg_t)`（ASU 导出
  实测 48B）→ B 栈直接报 `attach_wire: wrong native segment ABI`。
- **B 栈契约胜出，已恢复 `for (i = 0; i < g_mem_key_size; ++i)` 原样**（保留
  详注释说明两栈契约）。A 栈 umc 解析器必须自己学会接受真实导出长度——外包回迁
  时改 A 栈，不要再动 host_server.c。
- 教训：host_server 的 DESC wire 是两个客户端栈的公共契约，改它必须两端联测。

### 1.1 native_backend_e2e.py：`raw` 变量遮蔽 socket（真 bug，必须回迁）
- 380-383/604-605 行循环局部 `raw = torch.arange(...)` 遮蔽了 195 行
  `raw = connection.makefile("rwb", buffering=0)` 的 socket 文件对象 →
  `command()` 闭包往 Tensor 里 write，报 `'Tensor' object has no attribute 'write'`。
- 修法：循环局部改名 `datum`。备份 /tmp/native_backend_e2e.py.bak。

### 1.2 vllm_ascend/ops/__init__.py：三重导入加 ImportError 守卫（必须回迁）
- 容器 stub vllm（0.23.0+empty）缺 `SituAndMul`/`flash_linear_attention`，
  `vllm_ascend.ops.__init__` 的裸 import 链（fused_moe→SituAndMul、
  layernorm→flash_linear_attention、register_custom_ops）在 stub 上崩，
  连累 27 处 `from vllm_ascend.ops...` 调用点。
- 修法：三个模块（fused_moe.fused_moe / layernorm / register_custom_ops）
  改为 importlib 循环 + try/except ImportError pass。真环境 full vllm 行为
  不变。备份 /tmp/ops_init.py.bak。
- 另给容器 stub 的 activation.py 追加 `SituAndMul = SiluAndMul` 别名
  （仅 stub 环境需要，不回迁 git）。

### 1.3 部署坑：ASU server 目录双副本
- `/root/kvio-server/host_server`（restart 实际用的）与 `/root/kvio-server/bin/host_server`
  是两份文件。tar 包更新后必须 `cp -f bin/host_server host_server`，否则重启的还是旧版。
- 已踩：md5 5e02ff(旧) vs 9a1ca3(新) 明明部署了却行为不变。建议部署脚本统一只用一份。

## 2. 已证伪的假设（patch 无效但无害，勿回迁）

### 2.1 trans_mode patch（无效）
- 现象：A 栈客户端 `RaCtxQpImport(EXP) rc=528101`。按 UBG_DESIGN_NOTES 错误签名表
  528101="trans_mode 非法值"，把 send_desc 的 qp_key transMode 字段强制置 1（HCCP RM）
  重编部署——**仍 528101**。
- 字节级取证：patch 前后客户端收到的 RmQpKey hex，transMode 字节位（[24..27]）**本来就是
  01000000**，即旧代码传的已经是 1。签名表该行对本环境不成立（或 528101 在此另有含义）。
- 现场结论：528101 真因未明，但**换用 B 栈 native 客户端后整条链路不再经过 umc 栈**，
  该问题对 B 栈不构成阻塞。A 栈 528101 留待外包/NIDS 侧继续查。

## 3. 关键裁定：客户端栈选择错误是当晚最大弯路

- `benchmarks/ub_kvio_minimal/npu_client.py` import 的 `ub_kv_ops/ub_kvio_ext/libumc`
  （nids_container_e2e 预编译包）是 **A 栈遗留**；B_STACK_RUNBOOK §0 明确 B 栈客户端
  依赖 = `native_backend_e2e.py`（benchmarks/npu_urma_minimal/）+ `libkvio_urma.so` +
  `kernel.o`（`build_e2e.sh --stage native` 产物，~/kvio-build）+ 重编过的
  `vllm_ascend_C` 主扩展。
- 我们当晚先用 npu_client.py 跑，卡 aiv_init → ImportRemoteJetty → RaCtxQpImport(EXP)
  528101，整晚都在 umc 栈内部打转。**先读 runbook §0 客户端依赖表再选客户端**。
- 附带发现：容器内生效的 `vllm_ascend_C` 是上游 v0.23.0 旧构建（Aug 17 产物，无
  `get_physical_device_id`），跑 native_backend_e2e.py 会 AttributeError → 需按
  runbook §3.2③ 重编主扩展（container_build3.sh，MAX_JOBS=64）。

## 4. 环境事实备忘（复测时直接查）

| 项 | 值 |
|---|---|
| npu6 对接平面设备 | `udmac0d1e4`（EID 0a14:0703，48:a80 平面，唯一正确）|
| npu6 默认平面设备 | `udmac0d0e2`（0200:...df06，错平面，UMC_URMA_DEVICE_NAME 不设会落这里）|
| ASU4 server | PID 476613，md5 ceadb44，`UMC_DETACH_POLICY=reuse UMC_JETTY_TP=rtp ./host_server udma1 :: 29761 endpoint.yaml` |
| 错误平面指纹 | localEid=::200:10:0:df06:c113 / RTP 槽位 tpType=0x2 / CTP query qrc=128301 poll timeout |
| ASU4 ssh | sshpass + `-o PubkeyAuthentication=no`（缺它报 Too many authentication failures）|
| md5 链 | 旧 stage3=1ae4a6 → memkeyfix=9a1ca3 → tmfix(运行版)=ceadb44 |

## 4.5 数据面 -55 诊断进展（12-09 凌晨，当前主线）

- e2e 客户端侧 Python 层障碍已全部清除：bootstrap 全链贯通
  （HELLO→TRANSPORT→NDESC→DESC→EXP import tpn=128→reciprocal IMPORT accepted），
  数据面 PUT 卡 `poisoned by error code -55`（kernel.cpp:166 idle_polls==100000，
  WQE 入 SQ 敲门铃后 CQ 永空）。
- KVIO_TPN_OVERRIDE=668/669 → -67072(=0x10600: CQE status=6
  URMA_CR_REM_UNSUPPORTED_REQ_ERR 子码0)，与 11-30 §5.8.3 终局一致：
  **tpn=128（import 返回值）是唯一不被 flush 的合法 vtpn，-55 才是真症状**。
- **双层 priority 视图完全相反（关键发现）**：
  - HCCP 视图（kvio 消费，`RaGetDevBaseAttr caps.ub.priorityInfo`，runtime.cpp:255
    → endpoint.hpp select_priority:154）：npu6 16 槽**全 RTP，无 CTP**；
    slot0-6/10-15 SL=7，slot8 SL=8、slot9 SL=9（带 utp）。→ `--transport ctp`
    在此 NPU 上不可行（直接抛 local CTP priority unavailable）。
  - sysfs/UMDK 视图（perftest、CNA 消费，/sys/class/ubcore/<dev>/priority/）：
    host46 全部 10 个 UB 设备 16 槽全 CTP（SL10/11/12），rtp=none。
  - 结论：**urma_perftest 从 CNA 跑 UMDK 栈驱动不了 NPU 设备**
    （Failed to get sl resources for tp_type=0x1 → Failed to create jetty），
    perftest 交叉验证路径不通；槽位判断必须以 HCCP 为准。
- 取证工具：ra_probe.cpp 已加 16 槽 priority 表 dump（PRIORITY slot=N SL=N rtp/ctp/
  utp/raw），运行 `ra_probe 6 udmac0d1e4 18 1`（只建资源即退出段即可看表）。
- **SL 失配嫌疑**：server 侧 host_server.c jfs_cfg.priority **硬编码 0**，ASU4
  udma1 sysfs priority0 = **SL0/CTP**，RTP 资源在 slot2+（SL1）；
  client 侧 HCCP priority0 = SL7/RTP。sysfs priority 只读（root 444）不可改。
- 已加 host_server.c `UMC_JFS_PRIORITY` env 覆盖 jfs priority 槽位（配合上面
  UMC_JETTY_TP=rtp 用），用于把 server TP 移到 SL1/slot2 做 A/B。

## 4.6 12-09 07:30-08:00 增补：P/D 贯通后的状态与 ctx 泄漏阻塞

- **P/D 数据面已贯通（07:22 首次）**：`UMC_JFS_PRIORITY=2 UMC_JETTY_TP=rtp` 重启
  ASU4 host_server(md5 0ff7bb84, PID 656391) 后，e2e 依次打出：
  `PASS native snapshot and P/D byte ingress True` 和
  `PASS real P/D receiver to native remote Host DRAM`（server 日志 CRC 校验 3 轮
  通过后正常 TEARDOWN）。**11-30 以来的 -55 空转主根因 = server jetty jfs
  priority 槽位选错**（详见 §4.5）。
- 遗留：gather（READ op6）首轮 n=0 即 -55（KVIO_E2E_GATHERS=1 验证），与 PUT
  同 base/tpn/eid，WQE 头部编码已逐字比对 hcomm 参考（word[0][1][2][3][8][10-15]
  全一致，含 sgeNum=1、op3/6），**编码无嫌疑，疑 READ op 被静默丢弃**。
- 已备两个诊断旋钮（均已编入 ~/kvio-build，等 ctx 恢复即可验证）：
  1. `KVIO_GATHER_AS_WRITE=1`：gather 通道强制 read=0（args[0]），A/B 判定
     gather 管道 vs READ op；写反方向但 CQE 到即证明管道 OK。
  2. `KVIO_WQE_LOCAL_TOKEN` / `KVIO_WQE_REMOTE_TOKEN`：Params.reserved_config[2]
     复用为 token 注入（kernel Request.local_token/remote_token/token_enabled，
     hcomm 参考会填 tokenEn=1+rmtTokenValue，本栈恒 0 但 WRITE 能通）。默认 0
     行为不变，ABI 160 不变。
- **npu6 HCCP ctx 泄漏阻塞**：今晚多次 -55 异常退出烧光设备侧 HCCP ctx，
  新进程 `RaCtxInit rc=328000`，plog 实锤 `RaHdcCtxInit hdc message process
  failed ret[-12], phyId[6]`。设备上无残留进程（npu-smi: No process in
  device；容器/宿主均无僵尸），等待 35+ 分钟不自愈。
  - 已探索无损路线：npu6 设备 OS 可登（host46 上 `sshpass -p Huawei2012#
    ssh HwHiAiUser@npu6`，root 用 `printf 'Huawei12#$\n' | su - root`，BusyBox
    最小系统），但 HCCP ctx 在 aicpu 侧，hdcd/dmp_daemon 重启大概率无效且
    有损，未动手。
  - **chip reset 决策留给用户**：12-07 npu7 reset 后"SerDes 永久卡死"的归因
    在 12-08 已被"1213 配置奇偶错位"部分推翻（npu7 当时 down 可能本就吻合
    配置错位模式），但为稳妥仍不擅自 reset——reset 若真卡死 npu6 上行，
    只能整框冷断电救回。
- **预防（外包回迁必修）**：e2e/model_transfer 异常路径必须保证
  RaCtxDeinit/RaDeinit 执行（atexit 或 finally 兜底），否则每次 -55 退出烧
  一份设备侧 HCCP ctx，攒够即 ENOMEM。

### 4.6.1 12-09 09:30 增补：npu6 设备 OS 取证——ubase mailbox 事件队列卡死实锤

用户问"npu6↔ASU 能互通吗"后登 npu6 设备 OS（HwHiAiUser@npu6）实测：

- **EID ICMP**：npu6 ping ASU4 EID `...:0a64:180a` 100% 丢包；对照 npu1 100% 通
  （npu0/2/5/7 也不通——注意 e2e 数据面走的是另一条通路，之前 npu6 URMA 曾 PASS，
  ICMP 不通不等于数据面断，但 npu6 当前连 ICMP 都退化）。
- **dmesg 卡死指纹**（每次新进程建链尝试必现，对健康 npu1 对照 0 次）：
  ```
  ubase 0000b: (pid NNNNN) incomplete mailbox events exist, mbx stats: 1774, 0, 1, 0, 1, 1773, 0, 1769, 1768, NN
  ubase 0000b: failed to post mailbox 0x24 in event mode, ret = -16 (EBUSY)
  ubase 0000b: UDMA: <udma_post_create_jfc_mbox:299> failed to post create JFC mailbox
  URMA|ubcore|...|ubcore_create_jfc[417]|failed to create jfc, dev_name: udmac0d1e4.
  ```
  末位计数 NN 每次尝试 +1（78→77→…），mailbox 事件只进不出。
- **sysfs 对照无异常**：ue_cnt=2 / ceq_cnt=1 / trans_mode=7 两侧（npu6/npu1）完全一致；
  `fwctl port id=9` 告警两侧都刷（132 vs 185 次），是噪音非相关。
- **结论**：HCCP RaCtxInit -12 与 create_jfc -16 同源——**device 侧（aicpu/ubase 0x0b）
  mailbox 事件队列塞死不消费**，与 ASU 上"TP 异常整个设备挂掉"同类现象；
  无损手段（等待/杀进程/重启 hdcd、dmp_daemon）无效，chip reset 是唯一已知解。

## 5. 当前状态与下一步

- [x] ASU4 server 部署并跑通（控制面 + P/D 数据面全绿，priority 槽位修复）
- [x] -55(-PUT) 根因：jfs priority 槽位（§4.5），UMC_JFS_PRIORITY=2 已固化进部署流程
- [x] vllm_ascend_C 主扩展重编（0.1.dev5552+g90f387fd8）
- [ ] gather(READ op6) -55：等 npu6 HCCP ctx 恢复后先跑
      `KVIO_E2E_GATHERS=1 KVIO_GATHER_AS_WRITE=1` 的 A/B，再按结果用
      KVIO_WQE_*_TOKEN 二分
- [ ] 阻塞：npu6 HCCP ctx ENOMEM（§4.6）——用户裁定是否 chip reset -i 6
- npu_client.py 上遗留调试 patch（yaml 拷贝到 /tmp/last_endpoint_debug.yaml），外包
  回迁时顺手清理。
