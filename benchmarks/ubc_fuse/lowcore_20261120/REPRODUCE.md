# 十层 C8、低核数跨层预取复现

本记录对应 node05 的 `/home/bob/kvio-prefetch-ten-g2p702_w`，六层前序实验在 `/home/bob/kvio-prefetch-lowcore-cx0641sh`。只使用 node05 的物理 NPU 0–3，不使用 4–7 卡或其他服务器的 NPU。本轮实验已结束，自有服务和双Host池已停止。本文命令仅用于之后的新目录复现；不要在现有目录重跑或覆盖结果。

低核数预取尚无稳定性能收益，因此这里保存的是实验方法和候选补丁，不是已启用的生产优化。ABA 的最终判断以三组完整结果和正确性校验为准，不能由并行筛选结果直接宣称收益。

## 1. 模型、真实 KV 与 HBM 参考

模型路径：

```text
/mnt/sfs_turbo/kvio/glm53-c8-repro-20261119/reduced-c8-ten-fourway
```

它来自 `/mnt/paas/models/GLM-5.3-w4a4c8-mxfp4-22407b79`，保留主层 0–9，将原 MTP 层 78 重命名为 10，所有 sparse/MTP 层均保留 256 专家。只复制 safetensors 原始字节，不转换 dtype 或量化格式。共 40 shards、12,553 tensors、53,932,436,480 B（50.2285 GiB）payload。生成器为 `/home/bob/kvio-experiments-20261118/fused-ab/prepare_reduced.py`，CPU 验证器为 `/home/bob/kvio-prefetch-aivs-20261120/validate-ten.py`。

模型的 `derivation.json`、`validation.json` 已记录源配置 SHA256、逐 shard payload SHA256、源/目标 tensor dtype/shape/index/quantdesc 对应和 tokenizer 校验。独立 Rust safetensors reader 也遍历通过。源配置 SHA256 为 `ca8f2f47b07919a514c0ca223dc2ea2bc7445afaa5ac76c013a3784e096426ca`，十层配置 SHA256 为 `dbf52fddba6e47fe4a34e2319562ee2f8a4065ea38f9b7886ac5387fdbc2deb7`。

本轮真实 Prefill 使用 2–3 卡、TP2/EP2、64K 输入重新计算，入口为实验根目录的 `capture-launch.sh` 和 `capture-client.py`。原始 KV 位于 `prefill-capture/rank0`；两 rank 的 11 层组件 SHA256 一致，见 `capture-validated.json`。解码使用的完整 snapshot 位于：

```text
/home/bob/kvio-prefetch-ten-g2p702_w/capture/
  3df1c0359e0fc078c13a8efbd1e36079dc81a716ad8685efc6f4a0d51d2c49c7/
    complete
    rank0/manifest.json
    rank0/layer000.pt ... layer010.pt
```

manifest SHA256 为 `6e746baaef891d5ecd0ae21936bd05bd5b64379f0b7ce9d1c552557b7c79467e`。`manifest.model` 必须与启动的十层模型路径一致，prompt 为 65,536 token。六层与十层可能拥有相同 prompt digest，但 KV 和 MTP payload 不同，禁止混用、截取或替换六层/full-model MTP 缓存。

十层 HBM golden 在 `hbm-reference` 中生成，实际启动 argv 为 `hbm-reference/hbm/node05.argv.json`；其来源/hash 记录在 `hbm-reference/reproduction.json`。参考本身是：

```text
reference/complete
reference/item-000.json ... item-031.json
reference/sha256.json
reference/summary.json
```

每请求输入为共同前缀加 suffix `1000+i`，输出 112 token，32 请求。HBM reference 的用途是正确性参考，不是这组实验的 HBM 性能对照；它的 `kind` 和 `reference_type` 也明确记录这一点。`sha256.json` 保存的是参考 JSON 文件字节哈希，不是仅 tokens 数组的哈希。`client.py` 将每次 UBC 输出的完整 tokens 数组与它逐元素比较。

## 2. 冻结参数与运行依赖

| 项目 | 设置 |
| --- | --- |
| 权重/缓存 | GLM-5.3 C8 十主层+一 MTP，KV FP8、indexer FP8 |
| 解码并行 | DP2/EP2/TP1，每卡 BS16，总 32 请求 |
| MTP/图 | MTP3，target `FULL_DECODE_ONLY`，capture sizes `[64]`，draft eager，V1 |
| 请求 | 65,536 前缀+一个 suffix，输出 112，temperature 0，ignore_eos，seed 1024 |
| 显存设置 | UBC `num_gpu_blocks_override=8480`，KV memory 3 GiB，prefix caching 关闭 |
| 正式 Gather | legacy native，主 `aivs=16`，window 64，CQ interval 16，max_inflight 2048 |
| 预取 | IndexShare 提前一层；主 aivs 固定，独立 prefetch_aivs=1/2/4/8；hidden states 预取关闭 |
| 官方参数组合 | async scheduling、CPU binding、shared expert overlap、MLAPO、LM-head TP2；OMP10/HCCL_BUFFSIZE900 |
| allocator | `expandable_segments:False`，满足当前 direct MR 单 allocation 注册要求 |
| Host 池 | node04 `192.168.0.56`、node05 `192.168.0.196`，每池 512 MiB，UDMA `udmac0d1e2` |

DP rank 0 读 node04，rank 1 读 node05 本机 Host DRAM。每 case 每 host 只启动一个 536,870,912 B exporter；单 rank 的 11 层 arena 为 488,609,792 B，可放入 512 MiB。双 case 并行时每 host 共 1 GiB，仍低于此前 4 GiB 预算。ABA 仅使用同一对持久 exporter，每 host 为 512 MiB。

本轮是在现有 `kvio-test` 容器中运行。SDK、原生库、OPP 的准确绝对路径全部保存在各 case 的 `launch.py`。关键依赖如下，跨机器复现需保持 ABI 匹配：

```text
SDK: /mnt/sfs_turbo/kvio/experiments/glm53-6layer-node07-64k-mtp3-20261117/memfabric
Native: /home/bob/kvio-sfa-compare-1TcBxw/native/libkvio_urma.so
Kernel: /home/bob/kvio-sfa-compare-1TcBxw/native/kernel.o
C8 OPP: /mnt/sfs_turbo/kvio/experiments/ubc-fuse-20261117/opp-c8/vendors/custom_transformer
Gather OPP: /mnt/sfs_turbo/kvio/experiments/dsa-commit-acceptance-20261117/source/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
```

`source` 指向冻结运行时 `/home/bob/kvio-prefetch-lowcore-cx0641sh/source`。该运行时保留现有 diagnostic ABI、legacy Gather 和已验证的四文件冷长尾修复；`rope.py` 等修复不能遗漏。`KVIO_PREFETCH_LOOKAHEAD_ONE` 是已有实验开关，本轮没有新增环境变量。实际 SFA 接线位于 `attention/sfa_kv_offload.py` 的 Gather+SFA 分支，需具有 `submit_next` 和条件 `submit_group`；仅修改 `sfa_v1.py` 并不能完成接线。

### 候选补丁的两种用途

仓库归档目录为 `benchmarks/ubc_fuse/lowcore_20261120`：

- `prefetch_aivs.experimental.patch` 是 `ba794d7fa` 的生产源码候选，包含配置验证、独立队列预算和 mock UT，可用于干净生产分支的独立实验工作树；目前未合入生产。
- `runtime_lookahead.experimental.patch` 针对 `/home/bob/kvio-tail-simt-i9gr10fb/tail-fixed-complete/source` 的实际运行时，保留其 diagnostic/fused 接口并补齐 Gather+SFA lookahead 接线。它与前者部分重叠，不能将两补丁顺次叠加。
- `runtime-source-sha256.json` 固定八个实际运行源码文件。需要从上述实际基线重新搭建时，只对复制出的新运行时应用 runtime patch，并校验八文件哈希；不要用整份生产文件覆盖实际运行时的不同 ABI。

候选 `prefetch_aivs` 默认 8。原实现的预取池继承主 `aivs`；主参数显式为 16 时，新候选省略 `prefetch_aivs` 会改为独立的 8，不是原来的 16。因此不能将这个候选视作完全没有默认行为变化。原生要求严格整数、1–64 内的二次幂；开启预取时所有实验都显式指定预算，并校验实际 stream limit。`case.json` 的 `prefetch_aivs: 0` 仅表示该 case 关闭预取，不能把 0 传入 URMA 配置；off 的 launch 实际关闭预取、保留未使用的合法预算 8。

## 3. 阶段、计时与双 context 计数

每个 case 顺序运行 `warm`、`measure-0`、`measure-1`、`measure-2`、`profile-bs16` 五批。前三个 measure 是不带 profiler 的重复测量；profile 单独最后采集，不能拿 profile 的 wall time 当作无采集开销的 TPOT。

每批均校验 32/32 tokens 一致和 2,097,152 个 external prefix hit token。客户端 TPOT 使用第 64–104 个输出 token 的公共窗口，要求窗口至少 0.5 s、至少四次两 rank 均 BS16 的采样、每请求至少 16 个计时 token。只在 `steady_valid=true` 时读取 `tpot_ms`。首次 SSE 事件可能聚合多个 token，不可直接把首末事件时间除以总输出 token。引擎均值、固定 BS 的 device step、客户端公共窗口分别保留，不能混用。

rank 0 profiler 采集第 12–19 个满足每 rank 16 请求、每请求三个 draft token 的 Decode step。完整 IO 计数覆盖八步；`analyze.py` 使用其中五个完整首层 SFA 起点间隔。标记名称中历史遗留的 `DP8_TARGET_GRAPH` 不代表本次是 DP8；真实并行以 argv 和 case.json 为准。

两 rank 均在采集边界全 stream synchronize 后，分别读取正式池和预取池 native `queue_stats()`。每 channel 八个字：索引 0 是 SQ sequence；索引 1 是 error；索引 2 是 CQ consumer；索引 3 是 retired SQ；索引 4 是 pending CQ。使用 32-bit wrap 差值：

```text
channels = len(queue_stats) / 8
context WQEs = sum(delta(sequence[channel]))
context CQEs = sum(delta(cq_consumer[channel]))
actual READ = main WQEs + prefetch WQEs - actual PUT
actual READ bytes = READ * 656
```

PUT 数及字节来自 `storage.counters` 的差值。不能只统计主池，或把 READ 从主池迁移到预取池误认为 IO 消失。SQ/CQ 的原始 before/after 数组、真实 channel 数、主/预取分量和 PUT 均保存在 `ubc/queue-counts-rank0.json` 与 `queue-counts-rank1.json`。开启时预期主 channel=16、预取 channel=配置值；还应查看 `ubc/loopback-rank*.json` 的实际 stream limit。独立 wait kernel 仅记录提交后的等待，不包含 submit 内在途队列达到上限时的等待。

## 4. 单 case 和同池同卡 ABA

筛选顺序为两 lane：0–1 卡跑 `off → p1 → p4`，2–3 卡跑 `p8 → p2`。并行筛选会共享 NIC/CPU，不能用它证明单独的因果收益。

受控 ABA 为 `aba-off-a → aba-p4 → aba-off-b`，都使用 0–1 卡、API29850/RPC29950，以及同一对 exporter（端口32950）。`run-aba.py` 启动共享池一次，逐 case 复制同一 live descriptor，等服务退出、解析完成后再跑下一组，最终停止共享池。两次 off 的 launch 文件相同，三组 source/capture/reference/client/bootstrap 相同。

并非逐字只有预取字段变化：p4 的 HCCL_IF_BASE_PORT 为 52400（off 为52000）、DP master port 为26040（off26000）、connector kv_port为46400（off46000）。这些是隔离控制端口，URMA endpoint、物理 NPU、算法和队列参数不变；记录此差异，不把本实验说成只有一个文本字段不同。各次运行有新的共享运行 UUID 和上下文。

`run-aba.py` 不自带卡空闲检查或统一资源锁。开始前必须由上层确认 0–1 卡和相关端口空闲、没有其他实验竞争。不要停止无关任务。异常中断时应先确认本 case 服务及其 NPU 任务退出，再停止共享池，避免仍在途的 DMA 使用已释放池。

### 在 node05 建立新目录

下面代码只复制脚本及新建输出目录，不复制旧 endpoint、ready 标记或 profiling。它复用已验证的十层 snapshot/reference，并将源码复制为新实验私有副本。示例应在当前所有相关实验退出之后执行，不能现在启动。

```python
from pathlib import Path
import shutil
import tempfile

old = Path('/home/bob/kvio-prefetch-ten-g2p702_w')
new = Path(tempfile.mkdtemp(prefix='kvio-prefetch-ten-rerun-', dir='/home/bob'))
shutil.copytree(old.joinpath('source').resolve(), new / 'source', symlinks=True)
for name in ['capture', 'reference']:
    (new / name).symlink_to((old / name).resolve(), target_is_directory=True)
(new / 'prompt.json').symlink_to((old / 'prompt.json').resolve())
(new / 'triton-shared').mkdir()
for name in ['run-aba.py', 'controller.py']:
    (new / name).write_text((old / name).read_text().replace(str(old), str(new)))

def clone_case(name):
    src, dst = old / name, new / name
    dst.mkdir()
    for file in src.iterdir():
        if file.is_file() and (file.suffix in ['.py', '.sh'] or file.name == 'case.json'):
            (dst / file.name).write_text(file.read_text().replace(str(old), str(new)))
    shutil.copytree(src / 'bootstrap', dst / 'bootstrap', ignore=shutil.ignore_patterns('__pycache__'))
    for file in (dst / 'bootstrap').glob('*.py'):
        file.write_text(file.read_text().replace(str(old), str(new)))
    (dst / 'source').symlink_to(new / 'source', target_is_directory=True)
    (dst / 'capture').symlink_to(new / 'capture', target_is_directory=True)
    (dst / 'ubc').mkdir()

for name in ['off', 'p1', 'p2', 'p4', 'p8', 'aba-off-a', 'aba-p4', 'aba-off-b']:
    clone_case(name)
(new / 'shared-pool').mkdir()
(new / 'shared-pool/pools.py').write_text((old / 'shared-pool/pools.py').read_text())
print(new)
```

注意先核对原生库/OPP、模型/manifest 对应、reference 文件 SHA256 和八个实际源码 SHA256；新目录名称会使 exporter 的远端 `/tmp` 路径唯一。若改 IP/NIC 或端口，修改的是新目录中的脚本，并同时核对 case.json、launch.py、client URL、run.sh health URL 和 pools.py 的端口，禁止只改其中一处。跨机器需要携带匹配的 source/binary、SDK、OPP、模型和 snapshot/reference，旧 descriptor 不可跨运行复用。

记下上述新路径，空闲条件满足后只选择下面一种方式：

```bash
# 单独复现某筛选case，例如p4；它的run.sh自己启动并释放两池。
bash /home/bob/NEW_EXPERIMENT/p4/run.sh
bash /home/bob/NEW_EXPERIMENT/p4/parse.sh
python3 /home/bob/NEW_EXPERIMENT/p4/analyze.py

# 或者完整同池、同卡ABA。ABA各case的run.sh不启动池，必须由这个runner管理。
python3 /home/bob/NEW_EXPERIMENT/run-aba.py
```

不要对 `aba-*` 直接单独执行 run.sh，除非已由共享池 runner 提供本次新 descriptor。每次重跑应重新克隆新目录；现有客户端使用 `mkdir` 防覆盖，旧 ready/profile 文件也不能复用。

## 5. 结果和 profiling 路径

每个筛选或 ABA case 下：

```text
case.json                         计划参数
ubc/node05.argv.json               实际参数
ubc/loopback-rank0.json            endpoint、arena、stream limit证据
ubc/queue-counts-rank0.json         主/预取context实际WQE、CQE与原始数组
ubc/queue-counts-rank1.json
ubc/warm/summary.json
ubc/measure-0/summary.json
ubc/measure-1/summary.json
ubc/measure-2/summary.json
ubc/profile-bs16/summary.json
ubc/profile-bs16/profile/dp0/       原始CANN/torch_npu采集与collection.done
trace_view.json                   可用Perfetto打开
kernel_details.csv                完整算子明细
rank0-analysis.json                step、各流算子和overlap汇总
server.log / client.log / driver.log / parse.log
```

实际示例为 `/home/bob/kvio-prefetch-ten-g2p702_w/aba-p4/trace_view.json`；文件是否已经生成，以该 case 结束、解析成功为准。`ten-layer-profile-audit.json/md` 为筛选审计，ABA 最终审计和结论应另行标注，不能覆盖或混用。复现后检查所有轮次 32/32 正确、prefix hits 正确、真实预取限核与队列数匹配、profiler八步计数范围清楚，并确认本次服务和池已释放。
