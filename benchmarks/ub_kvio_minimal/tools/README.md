# KVIO UB-G toolchain —— 仓库外调试/启动/验证脚本

> 2026-12-06 规格:把散落在构建机宿主目录和本地的联调脚本收编进仓库,参数化成模板。
> 换一套地址/密码/路径,**只改环境变量不改脚本本体**,全链可用(规格 §交付形式)。

## 验证链定位

```
build_env.sh ──> package_server.sh ──> deploy_server.sh ──> run_e2e.sh ──> auto_verify.sh
   (构建门禁)        (打包)              (推送+换血+重启)      (e2e 驱动)    (空闲守望+裁决)
                                                        │
                    relay_push.sh / relay_pull.sh ◄──────┤ (无 scp 通道时 deploy 的搬运层)
                                                        │
                    stress_ladder.sh (梯度压测)          │
                    tp_scan.sh / tp_dump.sh / tpcache_refresh_probe.py (TP 诊断)
                    log_base.sh / log_diff.sh (日志基线差分, device OS 上)
```

| 工具 | 运行位置 | 在链中的角色 |
|---|---|---|
| `run_e2e.sh` | 构建机容器(py311+torch) | 一条命令起 e2e,输出实时 |
| `deploy_server.sh` | 摸得到构建产物和目标机的机器 | 推送→校验→换血→重启→端口存活,六步失败即退出 |
| `idle_poll.sh` | server 机(或能 ssh 到它的机器) | 空闲守望:util==0 且端口无连接,连续 3 轮输出 FREE |
| `auto_verify.sh` | 构建机 | 等 FREE→复核→部署→e2e→crash 签名增量裁决,输出 PASS/FAIL |
| `relay_push.sh` / `relay_pull.sh` | 任意(中转节点 sshd 无 scp 时) | base64 分块搬运,两端 SHA256 |
| `stress_ladder.sh` | 构建机容器 | 45/500/2000/8000 轮梯度,每级独立 timeout,失败继续 |
| `tp_scan.sh` | 构建机容器 | 遍历 UMC_TP_INDEX 边界值,汇总 tpn/错误码 |
| `tp_dump.sh` | device OS | urma_admin TP 表快照 + dmesg 尾巴,前后对比残留 |
| `tpcache_refresh_probe.py` | 构建机容器 | OOB 线协议探测 server TP 缓存失效路径,不依赖 SSH |
| `log_base.sh` / `log_diff.sh` | device OS | messages/dmesg 基线与增量过滤 |
| `teardown_smoke.py`(npu_urma_minimal) | 构建机容器 | TEARDOWN 握手独立冒烟(见下) |

### 拆除链握手独立冒烟(teardown_smoke.py)

验证 2026-12-07 协同拆除握手,不跑 e2e 主干。**每个 --rounds 周期都是完整
连接**(自己的通道/attach),同一个 server 进程不重启——即规格书 8-NPU P/D
场景(P/D 是两条连接)。建连即 `HELLO 1` 协商(review P1):

```bash
# 容器内:
python benchmarks/npu_urma_minimal/teardown_smoke.py \
    --server <ip> --port 29761 --urma-device udmac0d1e2 --device 0 \
    --rounds 2          # 默认 --case data:先发一发真 PUT 再拆
python benchmarks/npu_urma_minimal/teardown_smoke.py \
    --server <ip> --case idle --rounds 2   # 对照:纯建连零 WR
python benchmarks/npu_urma_minimal/teardown_smoke.py \
    --server <ip> --case legacy --rounds 2 # review P1 验收:反序对照
```

- `--case data`:真实 PUT 后 TEARDOWN(释放的是**用过**的 TP);
- `--case idle`:纯 attach 零 WR(释放从未过数据的 TP,退化路径对照);
- `--case legacy`:**不发 HELLO,走旧客户端顺序**——PUT →
  `backend.close()`(先销毁本端 TP 对)→ QUIT。新 server 上 QUIT **不得**
  触发任何释放动作(未协商连接只回 OK)——客户端判据:QUIT 答 OK+探活连接
  CRC 应答。这验证单端部署新 server 时旧客户端不会把偶发竞态变成必现反序;
- `--rounds 2`(建议 3)+ 收尾探活:第二轮起即**同 server 进程多次建连**
  ——缺陷二裁定点:reuse 策略(live 零 unimport、TP 缓存保留)下重连
  应命中缓存复用活 TP,NDESC 全 PASS(旧策略在此 100% `ret=-1`);
- **双路径裁定**(吞吐单连接要 4 TP、pair 配额恰 4,回收 vs 复用必须机测
  分辨):server 分别以 `UMC_DETACH_POLICY=reuse`(默认)与
  `=unimport` 启动,各跑 `--rounds 3` + `urma_admin show tp` 逐轮监控——
  reuse 全 PASS 且 TP 计数稳定 → 复用成立;unimport 轮间配额归还且第二轮
  PASS → 逐连接回收可行(吞吐形态用此);unimport 第二轮即 `ERROR tp query
  failed` → 回收不可行,锁死 reuse;
- PASS 判据:每周期 `TD_ACK`(legacy 为 QUIT OK)→ client destroy 顺序标记
  → 释放后 server 应答;输出 JSON `status: PASS/FAIL`;
- **对照旧实现**:旧二进制(≤1c84b97 的默认行为=今日的 unimport 路径)跑
  `--rounds 2` 第二轮 NDESC 即 `ERROR tp query failed`(缺陷二原样复现);
  更旧(≤463dc11 前)对 HELLO 回 ERROR unknown command → 冒烟直接 FAIL。
  server 日志标记:reuse 每周期 `peer released (reuse policy)`,进程退出时
  `sweeping residual import n/N`(唯一 unimport 点);unimport 每周期
  `peer detached (unimport policy)`。

## 环境变量总表(全部工具的参数面)

统一前缀 `KVIO_`,读各脚本头部注释拿完整清单。核心:

| 变量 | 用途 | 示例 |
|---|---|---|
| `KVIO_SERVER_HOST` | server 机 ssh 目标(host 或 user@host) | `root@10.0.0.3` |
| `KVIO_SERVER_SSH` | ssh 命令前缀(端口/密钥/密码包装) | `ssh -p 22` |
| `KVIO_RELAY_HOST` | 中转节点 ssh 目标(无 scp 通道时) | `root@10.0.0.9` |
| `KVIO_DEPLOY_DIR` | server 机部署目录 | `~/kvio-server` |
| `KVIO_URMA_DEV` | server 侧 urma 设备名 | `udma1` |
| `KVIO_CTRL_PORT` | 控制端口 | `29761` |
| `KVIO_E2E_CONTAINER` | 构建机容器名 | `py311` |
| `KVIO_NPU_ID` | e2e 用的 NPU 编号 | `4` |
| `KVIO_LOCAL_EID` | e2e 客户端本端 EID | `0000:...:0a64` |
| `KVIO_E2E_LIBRARY` / `KVIO_E2E_KERNEL` | 数据面 so/o 路径 | `~/kvio-build/libkvio_urma.so` |
| `KVIO_WATCH_LOG` | crash 签名监控日志 | `/var/log/e2e_watch2.log` |
| `KVIO_E2E_GATHERS` | stress_ladder 每级轮数覆盖 | `500` |
| `KVIO_E2E_PHASE` | e2e P/D 分离冒烟:`full`(默认)/`p`(写+SNAPSHOT)/`d`(只读镜像) | `p` |
| `UMC_RESTORE_IMAGE` | server 启动即从 `kvio_p_image.bin` 复位镜像(D 轮重启必备) | `1` |
| `UMC_DETACH_POLICY` | server 拆除策略双路径:`reuse`(默认,活进程零 unimport+TP 缓存复用)/`unimport`(TEARDOWN 逐连接回收,裁定 TP 配额归还用;机上已知会毒死同进程 TP 枚举,见设计笔记 12-08) | `reuse` |

## P/D 分离冒烟(ASU 崩溃链规避,镜像复用法)

一次性建联的问题:每轮完整 P→D 后再碰 ASU 就挂(崩的是 TP 拆链,复位重启才能恢复)。
规避:把"写"攒起来复用——

1. **P 轮**(`KVIO_E2E_PHASE=p`):跑全部写路径,收尾向 server 发 `SNAPSHOT`。
   server 对注册内存做**指纹扫描**(单边 URMA 写绕过 server CPU,DMA 直写物理地址,
   mprotect/soft-dirty 全部失效,只有事后比对 0xa5 基线这一条路),只把
   与基线不同的 4 KiB 脏页落盘——32 MiB 里典型只有十几页。写文件前
   `statvfs` 检查磁盘空间(留 64 MiB 余量,不足则拒绝并记日志),
   经 `.tmp`+rename 原子落盘为部署目录下 `kvio_p_image.bin`。
2. **重启 server**:`UMC_RESTORE_IMAGE=1` 启动,注册前把镜像载回 buffer
   (失败即退出,绝不拿空白 buffer 静默跑 D)。拆除链协同握手(2026-12-07)
   落地后,**同一 server 进程不重启直接跑 D 轮**是首选路径(每生命周期
   TEARDOWN→TD_ACK 协同退出,server 侧 import 已拆干净);重启+镜像恢复
   是该进程确已死亡时的等效替代(RESTORE 幂等,两种世界同一命令流)。
3. **D 轮**(`KVIO_E2E_PHASE=d`):只跑读路径(45×gather/GET 默认,
   `KVIO_E2E_GATHERS` 可加压),首个命令 `RESTORE` 复核镜像在位。

P 轮收尾会先 `CLEAR`+重传一份 packed 几何基准再 SNAPSHOT,保证 D 轮重建的
校验源与镜像逐字节一致。镜像文件带 magic/版本/容量头 + 每页 CRC32,容量
不匹配或 CRC 坏 → 拒绝恢复。

## 开发注意(规格 §8 原文,全部实锤过的坑)

1. `pgrep -f`/`pkill -f` 模式一律 `[x]xx` 方括号技巧;
2. base64 一律 `-w0`;
3. 复杂远端命令(嵌套引号 >2 层)整体 base64 传输;
4. 空闲判定 util+端口,不用进程名;
5. TPS/EID 形地址不可 ping,判活用端口 `nc`/`ss`;
6. expect 链 CRLF 污染要 `tr -d '\r'`,传输以 SHA256 收尾。

## 部署假设(不满足时工具自己会报错)

- `run_e2e.sh` 必须在**构建机容器内**可访问(容器内 bash + python3 + torch);
  auto_verify/stress_ladder/tp_scan 通过 `docker exec <容器> bash run_e2e.sh`
  调它——若容器没挂载本仓库,把 `KVIO_REPO_ROOT` 指到容器内可见的源码树路径。
- `deploy_server.sh` 的 relay 退路要求中转节点可 `ssh` 到目标机(无 scp 子系统
  也能走命令通道)。
- `tp_dump.sh` / `log_base.sh` / `log_diff.sh` 跑在 **device OS**(有
  urma_admin / /var/log/messages 的那台),直接 bash 执行,不用 docker。

