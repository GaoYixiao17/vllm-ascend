# A5 GLM-5.2 KV 卸载实验复现与交接

更新日期：2026-10-23。本文记录本机已经完成的实验及可重复执行的步骤。命令未注明时在宿主机执行；`docker exec` 内的路径属于容器。

## 0. 远程分支中的代码入口

复现源码已随本文纳入 `dsa-offload-develop-kvio` 分支，入口目录为 `benchmarks/sparse_kv_offload/a5/`。其中 `runner/source_overrides/` 保留本次验证的隔离 Python cache 适配，原生 FP8 Host kernel 和 CANN SIMT 修复直接纳入 `csrc/`。本分支仍通过实验 runner 启用 A5 入口与 cache 适配，不能只运行普通 `vllm serve` 就假定这些 Python hooks 自动生效。

在目标容器内，将本分支仓库放到 `/vllm-workspace/vllm-ascend` 后，可从版本化代码准备工作目录：

```bash
docker exec va-main-a5 python /vllm-workspace/vllm-ascend/benchmarks/sparse_kv_offload/a5/prepare_workspace.py \
  --host-ip 192.168.0.112
```

将 IP 改为本机地址。该命令复制 runner、构建脚本、capture hooks、env 和验收工具，不复制模型、KV、已编译算子或 MemFabric 二进制。已存在 lookup runner 时会拒绝覆盖；确认已保留原修改后才使用 `--overwrite`。随后按第 4 节恢复数据，第 5 节派生三种 runner，第 6 节执行。新建环境还需第 9 节中的依赖恢复或构建。

仓库内补充了 `a5/probes/test_fp8_host_attention.py` 与 `test_lookup_maintain.py`，用于单卡回归；使用同一 runtime-env、binding 与 OPP 环境直接执行脚本。MemFabric wheel 的外部 Python loader 适配在 `a5/patches/memfabric-python.patch`，仅适用于本文固定版本，需要在对应 site-packages 根目录用 `git apply --check --unidiff-zero` 核对，再用 `git apply --unidiff-zero` 应用。不要将该 patch 用于其他版本。

`a5/results/` 保存精简性能与验收记录，`a5/pip-freeze.txt` 保存环境依赖清单。模型、真实 KV、完整 profiling 与本机 runtime 压缩包不在 Git 仓库中，仍需通过第 9 节列出的外部交接物获取。

## 1. 已完成的范围与结果

模型为全量 **GLM-5.2-w4a4c8-mxfp4**，78 层主网络，另含 MTP 层。先用 TP8 做真实 64K prefill 并保存 KV，再用 TP1/DP8/EP8 恢复快照执行 decode。对比三种模式：全 HBM、`fused_lookup_update` 卸载、`turbo_lookup + async_maintain` 卸载。

这里验证的是 **真实 KV 离线恢复后的整网 decode**。虽然恢复入口复用了 P/D consumer connector，但未通过这些结果证明完整模型的在线远程 P→D MemFabric KV 传输已经跑通。旧在线 offload CPU 池 GVA/地址命名空间问题仍需独立验证。

| 模式 | 每卡 BS / 全局 BS | 三轮平均 TPOT，ms/token | 全局吞吐，token/s | 每卡吞吐，token/s |
| --- | --- | ---: | ---: | ---: |
| 全 HBM | 3 / 24 | 10.745931 | 2233.403668 | 279.175459 |
| fused_lookup_update | 3 / 24 | 14.601684 | 1643.646020 | 205.455753 |
| turbo_lookup + async maintain | 3 / 24 | 13.722892 | 1748.908287 | 218.613536 |

三种模式均为 65536-token 输入、每请求输出 512 token，权重转换保持框架默认 **NZ mode 1**。没有替换量化方式，没有改为 ND。各模式为先后独立运行，不能将表格视为同步采样。

lookup+maintain 三轮 TPOT：13.732934、13.728848、13.706895 ms/token。相对 fused 模式，TPOT 下降约 6.02%，吞吐提高约 6.40%。三轮 MTP acceptance 为 0.793860；已有 HBM/fused 两组为 0.801325。输出 token 序列依然一致，勿假设三组 speculative 内部计数完全相同。

最新 lookup+maintain 一次预热、三次正式计时、一次 profiling，共 120 个请求，全部输出完整 512 token，并按 DP rank 比较 token 序列多重集合，与 HBM 基线一致。profiling 包含 14 个完整 decode 迭代，每迭代 78 次主网络 attention + 3 次 MTP attention。

## 2. 环境与路径

### 2.1 版本

| 项目 | 已验证版本 |
| --- | --- |
| 硬件 | 8 × Ascend950DT / ascend950dt_9582，每卡 96 GiB HBM |
| 驱动 / npu-smi | 25.1.rc2 |
| 容器名 / 基础镜像标签 | `va-main-a5` / `va-main-a5:latest` |
| Dockerfile | 本仓库 `dockerfile.a5`，CANN 9.1.0、Ubuntu 22.04、Python 3.12 |
| Python | 3.12.13，aarch64 |
| vLLM | 0.29.0；源码 commit `98dff2a81d747d1dba01a47f939f48c3526d4206` |
| vllm-ascend | commit `0b2a0230d26579eab955477c111102596c88a7bb`，另有本文说明的实验适配 |
| torch / torch-npu | `2.10.0+cpu` / `2.10.0.post4` |
| triton-ascend | 3.2.2；已安装环境同时报告 triton 3.5.0 |
| Transformers / NumPy | 5.14.1 / 1.26.4 |
| MemFabric Hybrid | wheel 1.2.0；扩展编译源码 commit `999034e9320abf27bbde7be83a32d3bf4d0f7940` |

完整依赖清单：`/home/bob/va-main-a5-pd-inference/handoff/pip-freeze.txt`。不要仅根据镜像标签推断环境：已验证改动大多在现有容器的可写层，`va-main-a5:latest` 镜像本身未包含这些后续改动。

### 2.2 宿主机与容器对应关系

这些是复制或运行时挂载关系，**不是整个实验目录自动共享**。

| 内容 | 宿主机 | 容器 |
| --- | --- | --- |
| 仓库 | `/home/bob/vllm-ascend` | `/vllm-workspace/vllm-ascend` |
| vLLM 仓库 | 以容器内为准 | `/vllm-workspace/vllm` |
| 模型 | `/mnt/sfs_turbo/models/GLM-5.2-w4a4c8-mxfp4` | `/workspace/baseline-mxfp4/model` |
| 输入与元数据 | `/home/bob/va-main-a5-pd-inference/mxfp4-offload/input` | `/workspace/mxfp4-offload/input` |
| rank0 KV 快照 | `/home/bob/va-main-a5-pd-inference/mxfp4-offload/snapshot` | `/workspace/mxfp4-offload/capture/rank0` |
| HBM/fused runner | `/home/bob/va-main-a5-pd-inference/bs3-comparison/runner` | `/workspace/mxfp4-offload/compare-bs3` |
| 最新 lookup runner | `/home/bob/va-main-a5-pd-inference/lookup-maintain-a5/runner` | `/workspace/lookup-maintain-a5/runner` |
| runtime env | `/home/bob/va-main-a5-pd-inference/handoff/runtime-env.sh` | `/workspace/pd-inference/runtime-env.sh` |
| binding / OPP | `handoff/a5-cann91-runtime.tar.gz` 内 | `/workspace/mxfp4-offload/binding`、`/workspace/mxfp4-offload/opp` |
| MemFabric AscendC 扩展 | 同上 | `/workspace/pd-validation/extend` |

注意：宿主机旧的 `va-main-a5-pd-inference/runtime-env.sh` 不是本次最终 env，使用 **handoff 版本**。模型曾通过运行时挂载加入现有容器，Docker inspect 不会显示这个挂载，重启后可能丢失；复用时先检查模型是否可读。新容器应在创建时显式只读绑定模型目录。

### 2.3 开始前检查

```bash
docker ps --filter name=va-main-a5
npu-smi info
docker exec va-main-a5 test -f /workspace/baseline-mxfp4/model/config.json
docker exec va-main-a5 test -f /workspace/mxfp4-offload/capture/rank0/manifest.json
docker exec va-main-a5 test -f /workspace/pd-inference/runtime-env.sh
docker exec va-main-a5 git -C /vllm-workspace/vllm-ascend rev-parse HEAD
docker exec va-main-a5 bash -lc 'ss -ltnp | grep -E ":(8110|8897|44040|55710|55810) " || true'
```

需要独占 8 张卡。历史端口 9900 GLM-5.3 服务曾被授权停止，也曾被外部重新拉起；接手时通过 PID、命令行和模型路径核实占用者，不能按端口或模糊进程名批量杀进程。最后一次实验已结束，8 张卡没有测试 worker 占用。日志中的基础 HBM 占用约 4.7 GiB/卡并非模型驻留。

## 3. 必须保留的适配

当前结果不能通过在原始 commit 上只改一个 `lookup_backend` 参数复现。宿主机原始仓库的实现文件未被这些容器实验改动覆盖，本文是新增交接文件。

| 部分 | 作用 / 文件 |
| --- | --- |
| A5 自定义算子入口 | runner 的 `a5_offload_compat.py`：实验进程中启用 `RUNTIME_CUSTOM_OPS`，跳过不适用的 BGMV/SGMV meta 注册 |
| FP8 cache Python 适配 | `fp8_port.py` 从 `source_overrides/` 加载四个模块，涵盖 cache、manager、plan backend、Triton tail 操作；仅适配 KV，不修改权重量化 |
| A5 turbo guard | `lookup-maintain-a5/a5-turbo-guard.diff`，修改隔离的 manager override，使 A5 允许 turbo；原始 manager 入口只允许 A5 fused |
| Torch binding | `mxfp4-offload/build-binding.py`：A5 编入 CPU offload helpers，允许 FP8 cache；产物在 `binding/` |
| 原生 FP8 Host kernel | `mxfp4-offload/fp8-host-kernel.diff`：Host miss 读取和 current KV commit 原先只进 int8 分支，扩展为同时支持 FP8；复制和 padding 使用原始字节视图 |
| CANN 9.1 SIMT | `mxfp4-offload/cann91-trap.diff`：DsaLookupUpdate 的 trap 使用 SDK 兼容写法，保留异常保护 |
| Host raw pointer | source override 中用带 `.size()` 的 int 子类交给 Triton；解决 typed CPU tensor launcher 与 profiling 参数元数据问题 |
| KV 恢复 | `staged_kv_restore.py`：读取真实快照，映射到各请求独立 blocks，按字节复制 FP8 并验证回读 |
| profiling | `profile_hook.py`：profiler 开启后所有 DP rank 重新捕获外层 graph，rank0 执行新图；避免只采到 eager MTP，漏掉主网络 |
| 预热计时 | 最新 `client.py`：`*-r0` 仅作预热和完整性验证，正式轮依然严格检查共同满批次窗口 |

完整容器源码补丁：`handoff/container-source.diff`；最新 runner 的完整文件与 `source_overrides/` 都必须交接。`fp8-source.diff` 只是辅助记录，不能代替最新目录，因为后续修改可能未重新生成该 diff。

权重转换约束记录：`bs3-comparison/weight-policy.json`。最新 `lookup-maintain-a5/bs3-async-v4/weight-verification.json` 校验了原始 utils、hardware_profile、W4A4 MXFP4、W8A8 MXFP8、sfa_v1 五个文件哈希均保持基线值。使用原始硬件配置代码时 NZ 默认值为 1；不要为跑通卸载改变权重转换、替换模型，或额外叠加旧 INT4/ND 实验 patch。

**Maintain 在本环境是 AICPU 算子**，库位于 OPP 的 `op_impl/cpu/aicpu_kernel/impl/libtransformer_aicpu_kernels.so`。找不到对应 AI Core kernel 目录不代表未编译或未执行。

## 4. 真实 64K KV 数据

### 4.1 优先复用已生成的数据

输入目录必须包括 `request.json`、`tokenize.json`、`capture_summary.json`。快照目录包括 `manifest.json` 和 manifest 指向的 79 个 layer payload，约 3.4 GiB。主 KV 为 packed FP8，22 个 indexer 层另有 FP8 cache 和 FP32 scales。

已有数据来自完整 checkpoint 的 TP8 prefill。八个 TP rank 的 components 哈希一致，故 decode 的每个 DP rank 可使用同一份 rank0 快照，但必须恢复至每个请求各自的 blocks。

必要时从宿主机恢复到容器：

```bash
docker exec va-main-a5 mkdir -p /workspace/mxfp4-offload/capture/rank0
docker cp /home/bob/va-main-a5-pd-inference/mxfp4-offload/input/. va-main-a5:/workspace/mxfp4-offload/input/
docker cp /home/bob/va-main-a5-pd-inference/mxfp4-offload/snapshot/. va-main-a5:/workspace/mxfp4-offload/capture/rank0/
```

`run_decode.py` 启动时会检查精确 65536 tokens、request SHA256、捕获状态、79 层文件存在性。若迁移数据，必须同时迁移输入与快照，不能拿其他 prompt 的 KV 搭配当前请求。

### 4.2 如需重新生成真实 KV

这会占用全部 8 张卡，必须在 decode 测试之外执行。为保留现有数据，在新的 capture 根目录生成：

```bash
docker exec -i va-main-a5 python - <<'PY'
from pathlib import Path
import shutil
src = Path('/workspace/mxfp4-offload')
dst = Path('/workspace/mxfp4-capture-new')
dst.mkdir(exist_ok=False)
for name in ('prepare-input.py', 'launch-capture.sh', 'run-capture.py'):
    text = (src / name).read_text().replace(str(src), str(dst))
    (dst / name).write_text(text)
shutil.copytree(src / 'capture_bootstrap', dst / 'capture_bootstrap')
for path in (dst / 'capture_bootstrap').glob('*.py'):
    path.write_text(path.read_text().replace(str(src), str(dst)))
PY
docker exec va-main-a5 python /workspace/mxfp4-capture-new/prepare-input.py
docker exec va-main-a5 bash -lc 'nohup bash /workspace/mxfp4-capture-new/launch-capture.sh > /workspace/mxfp4-capture-new/capture-service.log 2>&1 < /dev/null & echo $! > /workspace/mxfp4-capture-new/capture-service.pid'
docker exec va-main-a5 python /workspace/mxfp4-capture-new/run-capture.py
```

脚本等待 8110 服务就绪，检查服务 tokenizer 与本地 tokens 完全一致，执行真实 prefill，比较八个 rank 的 79 层 components，再生成 `input/capture_summary.json`。运行前将 `launch-capture.sh` 中 `VLLM_HOST_IP` 改为本机地址；其他机器不能原样使用 `192.168.0.112`。

成功后，核实 `capture_summary.json` 为 `captured_rank_consistency_passed`，确认 PID 文件对应本次 capture 服务，再对该 PID 发 SIGTERM 并确认 worker 退出。后续 decode 的 `--input` 和 `--snapshot` 分别指向新目录的 `input` 与 `capture/rank0`。新 snapshot 与旧 snapshot 不保证逐字节相同，不能直接套用旧输出哈希作为新数据的基线；应先重新跑全 HBM。

## 5. 一次性准备三种可重跑 runner

推荐使用最新 lookup runner 派生三种模式，使预热、profiling 和校验逻辑一致。以下复制隔离目录，不改原始 runner，也不改主仓库文件。目标路径必须尚不存在；重跑准备步骤时换一个根目录。

```bash
docker exec -i va-main-a5 python - <<'PY'
from pathlib import Path
import shutil
source = Path('/workspace/lookup-maintain-a5/runner')
root = Path('/workspace/reproduction-runners')
for mode in ('hbm', 'fused', 'lookup'):
    target = root / mode
    shutil.copytree(source, target, ignore=shutil.ignore_patterns('__pycache__'))
    path = target / 'run_decode.py'
    text = path.read_text()
    if mode in ('hbm', 'fused'):
        assert text.count('"lookup_backend": "turbo_lookup"') == 1
        assert text.count('"async_maintain": True') == 1
        text = text.replace('"lookup_backend": "turbo_lookup"',
                            '"lookup_backend": "fused_lookup_update"')
        text = text.replace('"async_maintain": True', '"async_maintain": False')
    path.write_text(text)
PY
```

全 HBM 实际通过 `--cache-mode hbm` 禁用 offload。此时配置里仍保留 backend 字段，但不会启动该后端。HBM fixture 仅为离线快照恢复适配 consumer 检查及注册：实际 KV 在 NPU，attention 为原生 `KvQuantSparseFlashAttention`，并非 CPU 池模拟 HBM。

## 6. 顺序运行全 HBM、fused 与 lookup+maintain

### 6.1 参数与功能开关

| 参数 | 本次配置 |
| --- | --- |
| TP / DP / EP | 1 / 8 / 8 |
| 每卡 / 全局 BS | 3 / 24 |
| 模型长度上限 | 67584 |
| max-num-batched-tokens / 图捕获 token 数 | 12 / 12 |
| KV block size / num-gpu-blocks-override | 128 / 1559 |
| gpu-memory-utilization | 0.94 |
| main KV / indexer KV | FP8 / FP8 |
| speculative | deepseek_mtp，3 tokens，MTP enforce_eager=true |
| 主网络图 | FULL_DECODE_ONLY |
| prefix caching | 关闭 |
| CPU pool | `dram_size_per_dp_GB=48`，每 DP 48 GiB |
| topk buffer / 模型 index_topk | 4096 / 2048 |
| keep_device_kv_cache | false |
| IndexShare prefetch / hidden-state prefetch | false / false |
| prefetch_top_k | 2048，因预测预取关闭而不启用相应功能 |

功能开关均在 `--additional-config` 的 `sparse_kv_offload_config` 内：`enabled` 是总开关；`lookup_backend` 有 cpu、turbo_lookup、fused_lookup_update；`async_maintain` 仅适用于 turbo_lookup；`prefetch_indexshare_kv` 需要 NPU lookup；`enable_prefetch_with_hidden_states` 需要 turbo_lookup。两个预取功能本次均未验证。`keep_device_kv_cache=true` 是保留完整设备 KV 的调试模式，会失去卸载容量收益，本次 C8 卸载配置要求其为 false。

### 6.2 启动一个模式

**每次只运行一个模式**，结束并释放全部测试 worker 后再启动下一种。以下示例为 lookup；修改 `repro_mode` 为 `hbm` 或 `fused` 即可运行相应模式。`repro_label` 必须使用未存在的名称，runner 不覆盖已有结果。

```bash
repro_mode=lookup
repro_label=handoff-lookup-001
repro_cache=offload
if [ "$repro_mode" = hbm ]; then repro_cache=hbm; fi

docker exec -i va-main-a5 python - "$repro_mode" "$repro_label" "$repro_cache" <<'PY'
import subprocess
import sys
from pathlib import Path
mode, label, cache = sys.argv[1:]
assert mode in ('hbm', 'fused', 'lookup')
assert Path(label).name == label
root = Path('/workspace/reproduction-runs')
root.mkdir(exist_ok=True)
run = root / label
assert not run.exists(), run
log_path = root / (label + '-driver.log')
assert not log_path.exists(), log_path
args = [sys.executable, f'/workspace/reproduction-runners/{mode}/run_decode.py',
        '--model', '/workspace/baseline-mxfp4/model',
        '--input', '/workspace/mxfp4-offload/input',
        '--snapshot', '/workspace/mxfp4-offload/capture/rank0',
        '--env', '/workspace/pd-inference/runtime-env.sh',
        '--binding-dir', '/workspace/mxfp4-offload/binding',
        '--opp', '/workspace/mxfp4-offload/opp/vendors/custom_transformer',
        '--output', str(run), '--local-bs', '3',
        '--memory-utilization', '0.94', '--num-gpu-blocks', '1559',
        '--port', '8897', '--kv-port', '44040',
        '--profile-ranks', '0', '--cache-mode', cache]
with log_path.open('w') as log:
    process = subprocess.Popen(args, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True)
(root / (label + '-driver.pid')).write_text(str(process.pid))
(root / (label + '-command.json')).write_text(__import__('json').dumps(args, indent=2))
print('driver PID:', process.pid, 'log:', log_path)
PY
```

后台驱动会加载模型，运行 `bs3-r0` 预热、`bs3-r1/r2/r3` 三轮计时、`bs3-profile` 独立采集，关闭服务，再离线解析 profiling。不要用给整条命令设置五分钟超时的方式启动大模型实验。

```bash
docker exec va-main-a5 tail -n 40 /workspace/reproduction-runs/handoff-lookup-001-driver.log
docker exec va-main-a5 tail -n 30 /workspace/reproduction-runs/handoff-lookup-001/service.log
docker exec va-main-a5 cat /workspace/reproduction-runs/handoff-lookup-001/summary.json
```

判定成功必须看到最终 `summary.json` 的 `status="passed"`，不能仅凭 `/health`、图捕获完成、KV restored 或输出了首个 token。

`server-exit.json` 记录的是清理后退出码。驱动正常完成请求后会 SIGTERM，等待 40 秒，再清理同一服务进程组；该退出码可能受清理影响。结合最终 status、`DRIVER_CLEANUP ... active_exception None` 与客户端结果判断，不能将清理信号单独当成算子失败。

### 6.3 计时定义

正式轮每个请求都要求：65536 prompt tokens、512 completion tokens、非全零 token IDs。请求通过 `X-data-parallel-rank` 定向至 8 个 DP，指标采样确认每个 rank 曾达到 3 个 running 请求。

TPOT 使用 SSE 接收时间，在输出 token 80～464 内取样，再与所有请求的共同 SSE 生命周期相交。TPOT 是该窗口的耗时 / 生成 token 数；窗口至少保留预定稳定 token 数的一半，否则拒绝该轮。MTP 一次可返回多个 token，按实际 token 数计数。

每轮全局吞吐为所有 24 个请求的 `1000 / TPOT_ms` 之和，再取三轮均值；它是稳定 decode 吞吐，**不包含 prefill、模型启动、KV 恢复或排队时间**。每卡吞吐为全局值除以 8。不要用包含恢复时间的客户端总耗时反算本文吞吐。

预热可能因首次编译和图执行导致各 DP 输出时间错开，因此只验证预热输出、不将其作为正式性能数据；正式轮的共同窗口检查仍保留。

## 7. 输出校验与 profiling 验收

每个请求的结果在 `bs3-r*/itemNNNN/result.json`，SSE 原始事件在同目录的 `*.chunks.jsonl`。每个 DP 内 scheduler 行与客户端 local 序号可能不稳定，所以按 **DP rank 内完整 512-token 序列的多重集合** 比较，而非强行比较 item0000 对 item0000。

当前已有验证：

- `bs3-comparison/verification.json`：HBM/fused 共 144 个正式轮请求，跨模式输出一致。
- `lookup-maintain-a5/bs3-async-v4/verification.json`：最新 lookup 共 120 个请求，含预热与 profiling，全部与 HBM 对齐。
- `lookup-maintain-a5/verify_decode.py`：历史验证脚本，内部路径固定为 v4 与旧 HBM 目录；验证新实验必须修改路径，不能原样执行后误以为验证了新结果。

交接目录新增了不依赖固定历史路径的 `handoff/verify_runs.py`。将其复制到容器，在三种新实验都完成后执行（目录名以实际值替换）：

```bash
docker exec va-main-a5 mkdir -p /workspace/reproduction-tools
docker cp /home/bob/va-main-a5-pd-inference/handoff/verify_runs.py va-main-a5:/workspace/reproduction-tools/verify_runs.py
docker exec va-main-a5 python /workspace/reproduction-tools/verify_runs.py \
  /workspace/reproduction-runs/handoff-hbm-001 \
  /workspace/reproduction-runs/handoff-fused-001 \
  /workspace/reproduction-runs/handoff-lookup-001 \
  --output /workspace/reproduction-tools/new-three-mode-validation.json
```

第一个目录必须是本轮 HBM 基线。该脚本要求每组 72 个正式轮请求、完整 512-token 输出、有效满批次计时窗口、三轮一致性、完整主网络 profiling，以及全部模式输出一致。已对容器内原始三组运行执行，结果为 `handoff/three-mode-validation.json`，共 216 个正式轮请求通过。宿主机 `bs3-comparison/hbm` 和 `offload` 是精选导出，未保存所有原始 item；验收历史运行时使用容器内 `/workspace/mxfp4-offload/compare-hbm-bs3-v2` 和 `/workspace/mxfp4-offload/compare-offload-bs3-v1`，或先完整导出这两个目录。

新实验至少检查以下文件：

| 文件 | 验收条件 |
| --- | --- |
| `summary.json` | status=passed，local_bs=3，global_bs=24，output_tokens=512 |
| `bs3-r1/r2/r3/summary.json` | completed=24，every_dp_reached_local_bs=true，有效共同窗口 |
| `repeatability.json` | all_rounds_match=true，八个 rank 三轮完整 token 序列集合相同 |
| `graph-bs3-dp0.json` | graph_mode=FULL，graph_tokens=12，actual_requests=3 |
| `runtime-c8-dp*.json` | 八个 rank 均启用 main/indexer C8，indexer dtype 校验通过 |
| `profile-validation.json` | static_graph_kernels>0，attention 调用不少于 780 |
| `profile-analysis.json` | complete_steps>=10，每个完整迭代 attention_count=81 |

上述 `verify_runs.py` 会执行新 HBM 与新卸载的完整输出序列比较；历史 JSON 不能作为新运行自动成功的证明。

profiling 位于：

```text
<run>/bs3-profile/profile/dp0/*_ascend_pt/ASCEND_PROFILER_OUTPUT/
    kernel_details.csv
    trace_view.json
    op_statistic.csv
```

原始采集数据保留在同一 `*_ascend_pt` 目录，`collection.done` 在 dp0 下。解析日志为 `<run>/bs3-profile/parse-dp0.log`。trace 可用支持 Chrome trace 的查看器加载。

不能只检查有无 CSV：旧采集方式只覆盖 eager MTP，漏掉已经捕获的主网络。当前 hook 在 profiler 启动后的第 25 步让所有 rank 重捕获外层 graph，并执行新捕获的图；只在 rank0 开 profiler，避免破坏 EP 调度顺序。正式三轮不执行这项 profiling 操作。

最新 lookup profile：40143 个 kernel 记录，2269 个 static graph kernel，1293 次 attention；14 个完整迭代，每迭代 24 次 `DsaLookup`、24 次 AICPU `DsaMaintain`、81 次 `SfaOffloadC8`。Maintain 平均累计约 6.679 ms/迭代，其中约 6.668 ms 与其他设备工作重叠；算子累计耗时不可直接加成 TPOT，也不能把它当关键路径耗时。

## 8. 当前已保存的结果与导出

宿主机实验根目录为 `/home/bob/va-main-a5-pd-inference`。

| 内容 | 相对该根目录的路径 |
| --- | --- |
| 三模式统计 | `lookup-maintain-a5/comparison.csv`、`comparison.json` |
| 最新 lookup 完整运行 | `lookup-maintain-a5/bs3-async-v4/` |
| 最新 lookup 时间线 / 算子明细 | `lookup-maintain-a5/bs3-async-v4/trace_view.json`、`kernel_details.csv` |
| 最新 lookup 原始 profiling 压缩包 | `lookup-maintain-a5/lookup-maintain-rank0-profile.tar.gz` |
| HBM / fused 结果 | `bs3-comparison/hbm/`、`bs3-comparison/offload/` |
| HBM / fused 原始 profiling 压缩包 | `bs3-comparison/hbm-rank0-profile.tar.gz`、`offload-rank0-profile.tar.gz` |
| HBM/fused 算子比较 | `bs3-comparison/profiling-operators-comparison.csv` |
| 文件 SHA256 | `lookup-maintain-a5/artifacts.json`、`bs3-comparison/artifacts.json` |
| 运行环境与依赖备份 | `handoff/` |

lookup 原始 profile 包 SHA256：`f78ca0d608f4763c983350669ce6ff3176289781fff758d7ac542721bd9d81ed`。

导出新结果的例子：

```bash
mkdir -p /home/bob/va-main-a5-pd-inference/new-runs
docker cp va-main-a5:/workspace/reproduction-runs/handoff-lookup-001 /home/bob/va-main-a5-pd-inference/new-runs/
docker cp va-main-a5:/workspace/reproduction-runs/handoff-lookup-001-driver.log /home/bob/va-main-a5-pd-inference/new-runs/
```

结果目录中的 `config.json` 保存 API 完整参数，`launch.sh` 是服务入口，`provenance.json` 保存 runner、env、binding 哈希，`source.diff` 保存容器仓库修改。生成的 bootstrap 和部分验证脚本含绝对路径；不要仅移动旧 bootstrap 后直接启动，使用 runner 重新生成。

## 9. 新容器 / 新机器迁移

### 9.1 交接物

必须一起交接模型访问方式、`mxfp4-offload/input`、`mxfp4-offload/snapshot`、最新 `lookup-maintain-a5/runner`、`mxfp4-offload/compare-bs3`、capture 脚本和 `capture_bootstrap`、`handoff/`、以及基线结果和验证脚本。仓库中的本文不包含这些大文件，单独复制本文不能获得运行依赖。

`handoff/a5-cann91-runtime.tar.gz` 是本机导出的已验证二进制与 Python 包快照，包含以下容器绝对路径对应的相对目录：

- `workspace/mxfp4-offload/binding` 与 `opp`；
- `workspace/pd-validation/extend`；
- Python 3.12 的 `memfabric_hybrid`、`memfabric_hybrid.libs`、1.2.0 dist-info。

此包只适用于本文的 aarch64、Python ABI、torch-npu、CANN 9.1 和 A5 组合。它不包含完整镜像、模型、KV、驱动、URMA 系统库，也不包含整套 Python 依赖。目标环境不同应重新编译，不能据此宣称迁移已通过验证。

容器创建参数的完整记录：`handoff/container-inspect.json`。关键要求为 host network、32 GiB shm、无限 memlock、64 MiB stack、8 个 davinci 设备及 manager/hdc/soc_cache、UB/URMA/UMMU 设备、只读宿主机 Ascend driver/dcmi/npu-smi 安装信息。各机器 UB/URMA 设备名不同，应按实际发现值映射；模型应在 docker create/run 时只读挂载到 `/workspace/baseline-mxfp4/model`。

新环境创建示例（只提供命令，本文交接时没有重建容器）：

```bash
cd /home/bob/vllm-ascend
docker build -f dockerfile.a5 \
  --build-arg CANN_VERSION=9.1.0 \
  --build-arg VLLM_TAG=v0.29.0 \
  --build-arg SOC_VERSION=ascend950dt_9582 \
  --build-arg MAX_JOBS=8 \
  -t va-main-a5-repro:latest .

repro_devices=()
for repro_device in /dev/davinci[0-7] /dev/davinci_manager /dev/hisi_hdc \
  /dev/hisi_soc_cache_mgmt /dev/ubagg /dev/ubcore/* /dev/uburma/* /dev/ummu/*; do
  if [ -c "$repro_device" ]; then repro_devices+=(--device "$repro_device"); fi
done
docker run -d --name va-main-a5-repro --network host --shm-size 32g \
  --ulimit memlock=-1:-1 --ulimit stack=67108864:67108864 \
  "${repro_devices[@]}" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /mnt/sfs_turbo/models/GLM-5.2-w4a4c8-mxfp4:/workspace/baseline-mxfp4/model:ro \
  va-main-a5-repro:latest sleep infinity
```

使用新名称时，将后续命令的容器名同步替换为 `va-main-a5-repro`；两容器不能同时占用 8 卡和相同端口。Dockerfile 的依赖解析可能随软件源变化；镜像 build 成功后仍需核对固定版本、应用实验源码补丁、安装/恢复运行依赖，不能把新构建视为已通过本实验验收。原始基础镜像与本机 CANN/驱动设备权限也须匹配。

### 9.2 恢复依赖与脚本

在已创建并匹配版本的目标容器中，以下以仍命名为 `va-main-a5` 为例。操作前检查是否已有同路径安装或自有修改，保留副本再恢复。

```bash
docker cp /home/bob/va-main-a5-pd-inference/handoff/a5-cann91-runtime.tar.gz va-main-a5:/tmp/a5-cann91-runtime.tar.gz
docker exec va-main-a5 tar -xzf /tmp/a5-cann91-runtime.tar.gz -C /
docker exec va-main-a5 mkdir -p /workspace/pd-inference /workspace/lookup-maintain-a5
docker cp /home/bob/va-main-a5-pd-inference/handoff/runtime-env.sh va-main-a5:/workspace/pd-inference/runtime-env.sh
docker cp /home/bob/va-main-a5-pd-inference/lookup-maintain-a5/runner va-main-a5:/workspace/lookup-maintain-a5/
```

还需要按第 4 节恢复输入/快照，按需要复制 `compare-bs3` 和 capture 文件。恢复 env 后修改本机 IP、库位置，并确认 URMA provider 与 host topology 可用。老环境还复制过 `/etc/hccl_rootinfo.json` 和 `/etc/cloud/topo`，跨机器应使用目标宿主机版本。

MemFabric 不能只 `pip install 1.2.0` 后就认为等价：本次 Python 包导出了原生已有的 `TransDataOpType`，并优先预加载 auditwheel hashed native dependencies，避免同一进程加载两份不同 native runtime。其可选 HYBM AICPU 自动 provisioning 曾造成 CANN package-load 配置错误，测试环境已移走 wheel provisioning marker 并恢复 CANN 原配置。不要在目标机器上照抄整个 CANN 配置文件；核对本机配置与 `va-main-a5-pd-validation/compatibility-changes.json`。

### 9.3 从源码重编译实验依赖

先将容器仓库固定到上述 commit，再核对 `handoff/container-source.diff`。在干净仓库上可先 `git apply --check`，通过后应用；已经包含相同修改的容器不要再次应用。Python cache overrides 不通过此补丁安装，仍需完整 runner 目录。

相关编译脚本在宿主机 `mxfp4-offload/`，复制到容器同名目录使用：

```bash
docker exec va-main-a5 bash -lc 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && python /workspace/mxfp4-offload/build-binding.py'
docker exec va-main-a5 bash -lc 'source /usr/local/Ascend/ascend-toolkit/set_env.sh && python /workspace/mxfp4-offload/build-ops.py'
```

`build-ops.py` 依赖已有的 `csrc/build/CMakeCache.txt` 来获取算子集合，属于已有构建目录的增量重编译脚本。新 checkout 没有该缓存时，先按 `handoff/selected-ops.txt` 初始化算子构建：

```bash
docker exec va-main-a5 bash -lc '
source /usr/local/Ascend/ascend-toolkit/set_env.sh
cd /vllm-workspace/vllm-ascend/csrc
repro_ops=$(paste -sd, /workspace/mxfp4-offload/selected-ops.txt)
bash build.sh --pkg --soc=ascend950 --ops="$repro_ops" -j8
'
```

`selected-ops.txt` 要先从 handoff 复制到容器；OPP 安装通过后续 `build-ops.py` 完成。AscendC kernel 编译使用 `ascend950`，Torch binding 的 SOC 使用 `ascend950dt_9582`，不要把两者机械替换成同一字符串。

修改 FP8 kernel header 后必须同时失效 generated header、OPC `.done` 和旧 `.o`/bin；只删 stamp 会出现编译失败却复用旧对象的假成功。本次 `build-ops.py` 已处理 SfaOffloadC8 源码指纹失效；首次应用的 trap 补丁也应在初次 kernel 编译前准备好。

MemFabric 扩展另用 `va-main-a5-pd-validation/build-extensions.sh`，源目录要求 `/workspace/pd-validation/memfabric-source` 位于上述 commit，编译架构为 `dav-c310`。这三组构建脚本不负责安装所有系统库，仍需要匹配 driver/CANN/torch-npu/URMA 环境。

## 10. 已知问题与排查顺序

| 现象 | 检查与处理 |
| --- | --- |
| 原始代码 A5 turbo 启动被拒 | 检查是否使用最新 lookup runner 的 manager override；不要仅切配置而漏掉 guard 适配 |
| 原始 W4A8 INT4 MoE 算子拒绝参数 | 这是早期模型路径，不属于本次已验证 MXFP4 实验；不要混用 W4A8 模型和本结果 |
| `invalid func handle` / AICPU 初始化失败 | 检查 CANN package-load 配置、可选 HYBM 自动 provisioning、CANN 9.1 重编译扩展；不要仅重试模型加载 |
| offload 映射 CPU pool 创建失败 | 检查 MemFabric 扩展、URMA provider/设备和版本、`MF_HYBM_URMA_SWAP_SPACE_SIZE=64`，以首个 native 错误为准；在线 GVA 问题不能被本离线结果掩盖 |
| FP8 Host miss 与原生 attention 不一致 | 检查 FP8 Host kernel 补丁及旧对象失效；已有 resident/host_miss/host_install/current_commit 回归均 max_abs_diff=0 |
| Triton 拒绝 CPU pointer / profiler `.size()` 报错 | 使用最新 source override 的 raw mapped Host pointer 适配 |
| profiling 仅有少量 attention | 检查是否在 profiler 开启后重捕获并执行外层 graph；完整迭代应为 81 次 attention |
| profiler 采集结束但没有 CSV | 先等待服务清理和离线 analyse；看 `bs3-profile/parse-dp0.log`，不能在 parser 尚未完成时判失败 |
| 预热 `Full-batch interval retains less than half...` | v2 的 24 个请求实际全部完成，旧客户端误把预热当正式窗口；最新 client 对 `-r0` 只做输出校验，不能放宽正式轮检查 |
| SSE `EngineDeadError` | 通常是后果；向前找第一处 operator/native 错误或 API shutdown 信号，不能直接归因于 Lookup/Maintain |
| API 被 SIGTERM 关闭 | v2 已捕获发送者为测试驱动，因客户端验收失败触发 finally；v3 还有一次先于 SSE 错误的信号，来源未捕获，不能断言与 v2 同因。v4 独立后台运行完成，正常清理时 active_exception=None |
| 后台服务再次占 HBM | 核实重新拉起者及 PID，只停止明确属于本实验或已获授权的对应服务 |

需要再次追踪信号时，可从宿主机 `docker top va-main-a5 -eo pid,ppid,args` 获取 **宿主机 PID**，用有 SYS_PTRACE 权限的工具对 API 和驱动记录 `SIGINT/SIGTERM` 与 `kill/tgkill/tkill`。普通容器缺少 strace 和 ptrace capability；只读排查可用临时工具容器，测试结束清理工具容器。留存的 v4 信号记录为 `lookup-maintain-a5/bs3-async-v4-signal.log`。

排查优先顺序：版本/模型/权重策略 → 8 卡可用性 → 原生算子和 Host pool → KV 快照校验与恢复 → 输出完整性 → 正式计时窗口 → 主网络 profiling 覆盖。两个预取功能和完整模型在线 P/D 传输属于后续工作，不应在交接时标记为已验证。

## 11. 原始参考

- 实验起点：[run_decode.py，固定 commit](https://github.com/pengwwang/vllm-ascend/blob/0b2a0230d26579eab955477c111102596c88a7bb/benchmarks/sparse_kv_offload/run_decode.py)。
- 原始 BS3 说明：[sparse_kv_offload/README.md，固定 commit](https://github.com/pengwwang/vllm-ascend/blob/0b2a0230d26579eab955477c111102596c88a7bb/benchmarks/sparse_kv_offload/README.md)。
- 模型基线参考：[官方 GLM5.2 文档](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html)。该 URL 的 latest 内容可能变化，实际复现实验以本文固定版本和本地 provenance 为准。

## A5 Lookup correctness and selected PR24 native optimization

The A5 NORMAL Lookup dispatcher launches at most one job per VF invocation.
Multiple jobs in one invocation could corrupt the miss scan on BS12/MTP3 and
assign the same resident slot to different misses. This fix was committed
separately before importing the PR24 Lookup/Maintain optimization.

The selected native changes include small-batch four-way Lookup, bounded
vector index scans, Maintain `update_only`, the matching free-list layout,
and the subsequent A3 vector dependency/scratch fixes. A5 dispatch counts
`numRequests * 2 * subCount` jobs, retaining the VF isolation for large batches.
The preparation phase uses synchronous A5 scheduling before readers consume
metadata from other cores. Prediction, Rescue and follower-prefetch changes
are outside this selected import; both existing prefetch switches remain off
by default.

Rebuild the custom operator package and Torch binding together: the Maintain
native ABI adds `updateOnly` before output tensors. Do not mix an old binding
with a newly built operator package. Existing A5 FP8 replay adapters and NZ
weight conversion stay unchanged.

With a matching operator package enabled, run the device regressions:

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_dsa_lookup_multijob.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_sparse_kv_offload.py -k normal_turbo_lookup
```

The first regression reproduces four BS12 failures with the original package
while its four BS8 boundary cases pass. The standalone correctness fix passes
all eight; the selected optimization additionally tests eager/graph
`update_only` commits without changing free lists. These tests supplement the
64K/512-token GLM-5.2 MXFP4 replay; synthetic operator tests do not establish
end-to-end model accuracy or throughput.

## 2026-10-26：SfaOffloadOpt 全切换与有效 16 卡计时

完整代码、独立 csrc 修复补丁、Torch binding、FP8 replay runner、双节点参数模板、测试和复现步骤见 [A5 SfaOffloadOpt 复现目录](benchmarks/sparse_kv_offload/a5/sfa_offload_opt/README.md)。默认生产后端没有改变，实验 bootstrap 显式启用新融合路径。

GLM-5.2 MXFP4，TP1/DP16/EP16，BS12/rank，64K真实KV+2048输出，MTP3，Lookup+异步Maintain，两种预取关闭：三轮有效计时 TPOT 中位数 **14.5206 ms**，总吞吐 **13447.15 token/s**，平均 **840.45 token/s/卡**。共同稳态窗口21.921–22.314秒，窗口内全部rank采样保持BS12；接收延迟p99为0.269–0.345ms。

修正包括真实pool/stride及token-row页表、656B C8与BF16/FP8接线、小形状host统一S2Split=1、AIC/AIV tiling指针初始化、无效与padding输出清零。真实10组形状数值/Graph通过，16卡profiling的rank0/rank8各1293次SfaOffloadOpt、0次旧SFA。计时客户端改为16进程接收、接收前置单调时钟、全局接收完成后解析落盘，与同主机API发送时间戳交叉校验，按实际MTP token计数。

已有8卡BS12、64K+512历史结果为15.7749ms、6092.47token/s，和新16卡输出长度/计时不同，不直接比较扩展效率。2048输出仅前512token对照已有HBM参考，完整输出通过请求间/rank间/三轮一致性；缺少完整2048 HBM对照和同配置HBM性能，暂不报告HBM加速比。BS16/24/32扩容尚无有效结果，脚本与已知主机池分配问题一并记录。
