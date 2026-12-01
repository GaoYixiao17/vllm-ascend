# B 栈(native KVIO URMA)冒烟跑法 — 从源码包到 PASS

> 适用:`dsa-offload-develop-kvio-ubg` 分支(commit `f8e5b82` 之后)。
> 场景:A5 NPU 客户端 ↔ ASU 纯 CPU UB 服务器,EID fabric,UB-G(RTP,跨交换机)。
> 本文档是唯一权威跑法;`README.md` 是设计与契约细节。

---

## 0. B 栈是什么 / 不要什么

**是**:仓库自己的 native 实现 `csrc/kvio_urma`(UB-C 已真机验证),队列/WQE 引擎传输无关,UB-G 只加 RTP import + TP 句柄交换。

**不需要**(一个都不碰):

| 不需要的东西 | 说明 |
|---|---|
| `nids_container_e2e` 预编译包 | A 栈遗留,已过时 |
| libumc / libhccp / 任何 `libumc_*.so` | B 栈链接行里没有它们 |
| `ASCEND_CUSTOM_OPP_PATH` | kernel.o 走 `rtDevBinaryRegister` 按路径注册 |
| endpoint 文件拷贝 / `UMC_PEER_EID` | 动态事实全走 OOB wire(见 §4) |
| 配置文件里的对端 EID / TP 句柄 | server 客户端连上时自己查 |

**客户端实际依赖(就这些)**:

| 层 | 依赖 | 来源 |
|---|---|---|
| Python | torch、torch_npu、vllm-ascend(含 `vllm_ascend_C` 主扩展)、kvio-ubc wheel | 环境已有 + 本文档 §3 重编 |
| native 产物 | `libkvio_urma.so`、`kernel.o` | `~/kvio-build`,驱动自动找 |
| CANN 库 | libascendcl、libruntime、libra、libtsdclient | `$ASCEND_HOME_PATH/lib64`,装了 CANN 就有 |

链接行为证:`build.sh` 里是 `-lascendcl -lruntime -lra -ltsdclient`,没有 umc/hccp。
代码里搜到的 `UMC_*` 全是**环境变量名**(`UMC_JETTY_TP` 等,我们自己的 C 代码读),与 libumc 无关。

---

## 1. 拓扑与角色

```
A5 主机(aarch64, CANN 9.1)                 ASU 主机(纯 CPU, openEuler + UB 栈)
┌────────────────────────┐                 ┌──────────────────────────┐
│ native_backend_e2e.py  │  控制面: plain TCP│ host_server(自研,无 SDK) │
│  ├ torch/torch_npu     │ ──────────────► │  ras_tcp 模式(自动)      │
│  ├ kvio_ubc wheel      │  256B 帧+行协议  │  多连接 select 循环      │
│  └ libkvio_urma.so     │                 │  按 EID 跟踪客户端       │
│         │ 数据面: URMA 单边 IO(RTP)      │ liburma                  │
│         ╰─────────────── EID fabric ──────────────────────────────►│
└────────────────────────┘                 └──────────────────────────┘
```

- 控制面端口:示例用 `29761`,ASU 侧 IPv4 可达即可
- 数据面:A5 直驱 URMA 读/写 ASU 内存,server 不参与数据搬运
- 一个 A5 host ≤16 NPU = 16 个 EID = 16 个并发客户端,server 按 EID 区分

---

## 2. ASU 侧(server)

### 2.1 拿到二进制(两种方式任选)

**方式 a:ASU 本地编**(有 gcc + URMA UMDK 头,推荐):

```bash
tar xzf kvio-src-<commit>.tar.gz && cd vllm-ascend
bash csrc/kvio_urma/build_env.sh --tier cpu --with-server
# 产物: ~/kvio-build/host_server
```

`--tier cpu` 不需要 CANN/bisheng;脚本先跑 6 个 CPU 契约测试再 gcc 单文件编译。
唯一依赖 liburma(自动发现:标准路径 → ldconfig → 有界扫描;找不到会打印修法)。

**方式 b:A5 编好打包回传**(ASU 无编译器时):

```bash
# A5 上:
bash csrc/kvio_urma/build_env.sh --tier cpu --with-server
tar czf kvio-host-server.tar.gz -C ~/kvio-build host_server
scp kvio-host-server.tar.gz <ASU用户>@<ASU-ipv4>:~/
# ASU 上:
mkdir -p ~/kvio-server && tar xzf kvio-host-server.tar.gz -C ~/kvio-server
ldd ~/kvio-server/host_server   # liburma.so.1 必须解析得到
```

> 注意:① 别把 A5 的 liburma 拷到 ASU(ASU 用自己 UB 栈配套的);
> ② `ldd` 报 `GLIBC_x.xx not found` = ASU 用户态更老 → 改走方式 a。

### 2.2 启动(一条命令,零客户端信息)

```bash
UMC_JETTY_TP=rtp ~/kvio-server/host_server udma1 :: 29761 ~/kvio-server/endpoint.yaml
```

- **不要设 `UMC_OOB_MODE`**:纯 CPU UB 主机自动选 `ras_tcp`(TCP 监听 + 每连接吞 256B RaSocket 帧)
- `udma1`:ASU 的 URMA 设备名(按实际改,`ls /dev/udma*` 或 urma 工具看)
- `endpoint.yaml`:server 自己写的快照,仅供人看,**客户端永远不读它**
- 就绪:控制台打印 exporting/jetty id/transport=UB_RTP/oob_mode=ras_tcp 即可接受连接

### 2.3 server 控制台成功标志(按序)

```
RaSocket-wire frame consumed: tag=kvio-smoke peer_dev_id=<phyId>   ← 客户端连上、帧对上
control connection <fd> open
peer EID <a5-eid> announced (conn <fd>): tp=<非零>                  ← TP 查到了(关键!)
```

`tp=0` 说明 RTP TP 没建起来 → 查 §5 故障表。

---

## 3. A5 侧(client)

### 3.1 前置

- CANN toolkit(aarch64,含 bisheng CCE 编译器),`ASCEND_HOME_PATH` 已设或标准路径
- python 环境里 torch + torch_npu 可用
- URMA UMDK devel(编 native 层要头文件;A5 上通常已有)

### 3.2 编译 + 安装(三条命令)

```bash
cd vllm-ascend

# ① native 层 + wheel(产物全进 ~/kvio-build)
bash csrc/kvio_urma/build_env.sh --tier native --with-wheel

# ② 装 wheel(离线三标志:不解析依赖、不碰 index、不隔离构建)
python -m pip install --no-deps --no-index --force-reinstall ~/kvio-build/kvio_ubc-*.whl

# ③ 重编 vllm-ascend 主扩展(必须!见下)
python -m pip install --no-deps --no-build-isolation --force-reinstall -e .
```

**③ 为什么必须**:wheel 只是 Python 包装;`Context.initialize_wire/attach_wire/local_eid`
的 C++ 本体编在主扩展 `vllm_ascend_C` 里(`csrc/attention/dsa_kv_gather/urma_context.cpp`,
SOC_VERSION=ascend950 时编译)。环境里的 vllm-ascend 若是旧源码编的,新方法不存在。

装完验证两层:

```bash
python -c "import ubc_kv_ops; print(hasattr(ubc_kv_ops, 'aiv_init_wire'))"  # True = wheel 新
python -c "import vllm_ascend.vllm_ascend_C; print('ok')"                   # ok = 主扩展可导
```

### 3.3 跑冒烟(一条命令)

```bash
python benchmarks/npu_urma_minimal/native_backend_e2e.py \
    --bootstrap --server <ASU-ipv4> --port 29761
```

- 驱动自动从 `~/kvio-build` 找 `libkvio_urma.so` 和 `kernel.o`(找不到会报错并附构建命令)
- `--urma-device` 默认 `udmac0d1e2`,按实际 NPU 网卡名覆盖
- 可选 `--transport rtp`:断言 server 答复与自己预期一致

**PASS 标志**(client stdout 最后一行 JSON):

```json
{"packed": ..., "status": "PASS", "dynamic_gathers": 45, "native_tail_get": true, "accepted_put": true, "sticky_error": true}
```

---

## 4. 全流程时序(你跑的时候实际发生了什么)

```
client                                 server
  │ TCP connect ────────────────────────►│ accept
  │ 256B RaSocket 帧(tag+phyId) ────────►│ 吞帧(打印 frame consumed)
  │ "TRANSPORT" ────────────────────────►│
  │◄───────────────── "TRANSPORT rtp" ───│
  │ [phase1] kvio_urma_create_wire:      │
  │   本端 jetty/QP + 注册(无 import)    │
  │   ← TP 在这一步之后才存在于内核!      │
  │ "NDESC <本端jetty的EID>" ───────────►│ 查 RTP TP(取最新条目)
  │                                      │ 打印 peer EID announced: tp=...
  │◄──── "DESC <eid> <jetty> <qp-key> ───│
  │       <mem-key> <addr> <size> <tp>"  │
  │ [phase2] kvio_urma_attach_wire:      │
  │   解析 DESC 行 + transport 一致性校验 │
  │   → import(扩展接口,显式 TP 配置)   │
  │   → 元数据/内核加载                  │
  │ "CLEAR"/"CRC"/PUT/GET 数据面验证 ───►│ (server 不搬数据,URMA 单边)
  │ "QUIT" ─────────────────────────────►│ 只断这条连接,server 继续活
```

要点:
- **为什么两阶段**:TP 只在客户端建了本端 jetty/QP 之后才存在("client 建本端 jetty/QP 时驱动自动建"),所以 import 必须等 NDESC 之后 —— 这也是为什么 server 启动时不需要任何客户端信息
- **EID 哪来的**:phase1 后从 QpKey 读回(`kvio_urma_local_eid`),客户端不用配
- **多客户端**:每个 NPU/EID 一条连接;同 EID 换新连接 = P→D 实例置换,server 重查 TP 取最新,旧句柄不复用
- **断连语义**:TCP 模式 QUIT 只断该连接(server 常驻可连续跑多轮);ra_socket 旧模式(默认 NPU 主机)仍是单连接、QUIT 即退

---

## 5. 故障对照表

| 症状 | 含义 | 处理 |
|---|---|---|
| connect 超时 | server 没起/端口错/防火墙 | server 控制台看监听行;`ss -ltn` 验证 |
| `ping <ASU-IP>` 不通 | **不等于 TCP 不通**。UB 栈(urma_ping/ping_mesh/TPSA MAD)全部不回答 ICMP;ping EID 形式地址(IPv6/映射地址)必然不通——交换机只路由 IPv4,且 EID 不归主机内核网络栈 | 分诊:A5 `ip route get <IP>`(有无路由/走哪个口)→ `ip neigh \| grep <IP>`(ARP INCOMPLETE/FAILED=二层 VLAN/交换机转发问题;REACHABLE 但超时=对端防火墙滤 ICMP)→ ASU `tcpdump -ni any icmp` 抓不到=路径断,抓到不回=firewalld。**ICMP 被滤不挡冒烟,直接 `nc -vz <IP> 29761` 验控制面**;数据面用 urma_ping(两端都要跑,走 jetty) |
| `pip install` connect timeout | pip 在解析依赖碰 index | 三标志齐全:`--no-deps --no-index --no-build-isolation` |
| `initialize_wire` AttributeError | 主扩展 `vllm_ascend_C` 是旧源码编的 | §3.2 步骤 ③ 重编 |
| pip 提示 already installed same version | wheel 版本号相同 | `--force-reinstall`;新版源码已注入 `0.1.0.g<sha>` 自然升级 |
| `RaSocket-wire frame tag mismatch` | 客户端没发帧(旧驱动) | 用 `f8e5b82` 之后的驱动 |
| server 无 `frame consumed` 直接超时 | 同上,或 tcp 模式旧 server | 同上 |
| server `tp=0` | TP 列表为空:客户端 jetty 没建成/太早查 | 确认用 `--bootstrap` 两阶段驱动;看 client stderr `wire_bootstrap=local` 是否出现 |
| client import `EINVAL (22)` | peer_tp_handle 为 0 传进来了 | DESC 答复的 tp 字段是 0 → server 侧 TP 没查到(上一行) |
| import 后 `tpn=0` 被拒 | TP 未激活,所有 WQE 会空 CQ | TP 建链问题:检查两端 EID/设备名;这是硬失败不是噪声 |
| 传输中 `0x3002` + 空 CQ | TP 槽位与 import 不匹配 | 确认两端 `UMC_JETTY_TP=rtp`;transport 一致性校验会先拦住大多数 |
| 日志里 128100 | `RaSetTpAttr` 重传参数被固件拒 | **正常 UB-G 噪声,忽略**(真机上已证伪配置重传参数) |
| EPERM(1) + cmd 48 | 普通(非扩展)import 走了兼容层、TP 配置全零 | 不应出现——B 栈全部走 `_ex` 扩展 import;出现即栈用错了 |

抓日志要领:client 看 stderr(`Native URMA transport=...`、`tpn=`、import 错误码)+ server 控制台(announce、tp=)。

---

## 6. 常用变体

```bash
# 断言 server 是 rtp(防连错环境)
python .../native_backend_e2e.py --bootstrap --transport rtp --server <ip> --port 29761

# 换 NPU 网卡设备名
python .../native_backend_e2e.py --bootstrap --urma-device <名字> --server <ip>

# server 侧手动看导出快照(人看的,客户端不用)
cat ~/kvio-server/endpoint.yaml

# 16 NPU 并发(每卡一个进程,EID 各不同,同一个 server)
for i in 0..15: torch.npu.set_device 后跑 --bootstrap(驱动内部按设备解析 EID)
```

## 7. 相关文档

- [UBG_DESIGN_NOTES.md](UBG_DESIGN_NOTES.md) — **设计思路、硬契约、参考代码仓索引(agent 交接文档,改代码前先读)**
- `benchmarks/ub_kvio_minimal/README.md` — server 设计、契约、UB-C 文件流兼容
- `csrc/kvio_urma/README.md` — RTP import 契约(PSN 固定 0、最新 TP 条目、UMC_TP_INDEX)与 wire 接口
- `csrc/kvio_urma/torch_extension/README.md` — wheel 构建与调用清单
