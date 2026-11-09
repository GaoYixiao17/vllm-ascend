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

## 2026-11-02：A3 GLM-5.2 新旧算子实验执行手册（64K / 1M）

本节补充 2026-10-31 的 A3 实验。模型是 **GLM-5.2-w4a8c8**，不是前文 A5 的 MXFP4 模型；以下命令在运行 Python 的同一宿主机或容器内执行。实验是**真实 KV 快照离线恢复后的整网 decode**，计时不包含 prefill、模型加载、KV 恢复或在线 P→D 传输。

结果与交接物：

- [64K、BS4 的 msprof 报告](benchmarks/sparse_kv_offload/a3/sfa_offload_opt/msprof_20261031/REPORT.html)。
- [1M、BS1 的完整报告](benchmarks/sparse_kv_offload/a3/sfa_offload_opt/one_million_20261031/REPORT.html)。
- 两个报告目录中的 `reproduce.tar.gz`：实际 runner、采集和分析脚本。1M 归档还包括 A3 新算子源码与 `runtime-source.diff`。
- 1M 目录中的 `software.json`、`provenance.json`、`native-bindings.json`、`snapshot-manifest.json`、`validation.json`：软件、源码、二进制及真实数据校验记录。

**迁移时要带完整源码状态。** 本轮交付时尚有未提交文件；只 checkout `provenance.json` 中的 Git HEAD 不足以重建实验。必须同时保留当前源码修改、`csrc/attention/sfa_offload_opt/`、新增设备测试和实际使用的 catlass 子模块内容。归档中的 diff 不包含所有未跟踪文件，也不能替代完整工程。不要在有本地修改的 checkout 上重复应用历史 diff。

### A3.1 已验证环境与实验矩阵

| 项目 | 已验证配置 |
| --- | --- |
| 硬件 | A3，单 NPU 标称 64 GiB HBM，runtime 报告约 61.27 GiB 可用总容量 |
| CANN / 驱动工具 | CANN 9.1.0；npu-smi 26.1.1 |
| Python / 架构 | 3.12.13 / aarch64 |
| torch / torch-npu | `2.10.0+cpu` / `2.10.0.post4` |
| vLLM | 0.29.0，源码 `98dff2a81d747d1dba01a47f939f48c3526d4206` |
| Transformers / NumPy / triton-ascend | 5.14.1 / 1.26.4 / 3.2.2 |
| MemFabric | 实际加载的 native runtime 为 1.2.1，commit `106f783df905fe8d8e40446375faf615cf9b74fb`；pip 元数据仍可能显示 1.2.0 |
| 编译目标 | Torch binding 使用 `SOC_VERSION=ascend910_9391`，OPP 脚本映射到 `ascend910_93` |
| 正式 decode | 8 个逻辑 NPU，TP4 / DP2 / EP8；全局请求数为 `2 × local_bs` |
| 1M 快照生成 | 16 个逻辑 NPU，TP16 / EP16 / KVPP16；不计入八卡 decode 性能 |

本机有 16 个逻辑 NPU。设备可见编号与物理卡数不是同一概念，迁移时用 `npu-smi info` 核对拓扑和编号。原机器约 2 TiB 主机内存；1M 快照约 54.11 GiB，BS1 两个 DP 的 Host 池实际合计约 102.3 GiB，另需权重加载、文件缓存、Python 和 profiling 空间。不能只按 Host 池大小估算整机内存。

| 编号 | 长度 / local BS | attention backend | lookup backend / maintain | 状态 |
| --- | --- | --- | --- | --- |
| K64-old | 65536 输入 + 512 输出 / 4 | `sfa_offload` | `fused_lookup_update` / 同步 | 已执行三轮和八卡 msprof |
| K64-new | 同上 | `sfa_offload_opt` | 同上 | 已执行三轮和八卡 msprof |
| M1-old | 1048064 输入 + 512 输出 / 1 | `sfa_offload` | `fused_lookup_update` / 同步 | 已执行三轮和八卡 msprof |
| M1-new | 同上 | `sfa_offload_opt` | 同上 | MTP 边界修复后完整通过功能和轮次重复性检查 |
| M1-turbo | 同上 | `sfa_offload` | `turbo_lookup` / `async_maintain=true` | 已执行三轮和八卡 msprof |
| M1-new-turbo | 同上 | `sfa_offload_opt` | `turbo_lookup` | 当前集成明确拒绝，不能作为有效性能配置 |
| 1M 全 HBM | BS1 或 BS4 | 原生 HBM attention | 不启用卸载 | 容量不可行，未运行 |
| 1M 卸载 BS4 | BS4 | 新 / 旧 | 两种 lookup | 容量不可行，未运行 |

1M 的输入加输出合计正好是模型上限 1048576。BS4 每卡仅 indexer KV 和 scale 就约 14.12 GiB，加约 50.73 GiB 权重已超过 runtime 容量；全 HBM 的 BS1 主 KV 约 50.58 GiB，加权重也无法容纳。1M 的有效结果因此使用 BS1，不能直接与 64K/BS4 做吞吐扩展比。

### A3.2 在目标环境编译工程

先在目标环境安装上述兼容的 vLLM、torch、torch-npu 和构建依赖，包括 CMake、Ninja、C++ 编译器、setuptools、wheel、pybind11，以及 CANN 的 bisheng；运行脚本还需要 numactl。`--no-deps --no-build-isolation` 不负责安装依赖；不能把它当作新机器的一键环境安装命令。下列变量是复现脚本的路径参数，不是新增的框架运行开关。

```bash
# 按目标环境修改；后续命令在同一个 Bash 会话执行。
export REPRO_REPO=/work/vllm-ascend
export REPRO_VENV=/work/venv
export REPRO_MODEL=/data/model/GLM-5.2-w4a8c8
export REPRO_CANN=/usr/local/Ascend/cann-9.1.0
export REPRO_WORK=/work/a3-reproduction-001
export REPRO_MF_PYTHON=/work/deps/memfabric-a3
export REPRO_KV64_INPUT=/data/KVData/glm52-64k/input
export REPRO_KV64_SNAPSHOT=/data/KVData/glm52-64k/rank0
export REPRO_HOST_IP=192.168.0.118  # 改为目标机实际可达 IP
export REPRO_PY="$REPRO_VENV/bin/python"

source "$REPRO_CANN/set_env.sh"
cd "$REPRO_REPO"
"$REPRO_PY" -c 'import torch, torch_npu, vllm; print(torch.__version__, torch_npu.__version__, vllm.__version__)'
npu-smi info

# 新 checkout 才初始化子模块；已有 catlass 修改时先保留完整内容。
git submodule update --init --recursive
export SOC_VERSION=ascend910_9391
export COMPILE_CUSTOM_KERNELS=1
export MAX_JOBS=8
set -eo pipefail
"$REPRO_PY" -m pip install -v -e . --no-deps --no-build-isolation \
  2>&1 | tee /tmp/vllm-ascend-a3-build.log
```

当前 `setup.py` 的 `build_ext` 会先执行 `build_aclnn`，再编译正式 Torch 扩展。标准 OPP 安装到 `vllm_ascend/_cann_ops_custom/`。A3 构建清单必须包含 `dsa_lookup_update`、`sfa_offload`、`sfa_offload_opt`、`dsa_lookup` 和 `dsa_maintain`，以及模型所需的其它算子。不要只编译新 attention kernel，而继续使用旧 ABI 的 binding 或 Maintain。

若从其它芯片的旧构建目录迁移，使用新的 checkout/build 目录。修改 AscendC header 后，不能以旧 OPC stamp、旧生成 header 或旧 `.o`/bin 的存在作为编译成功证明。也不要在本流程中加载历史 `/tmp/sfa-opt-a3-integration/sfa_opt_a3_binding.so` 或隔离 OPP；这里验证的是当前工程的正式扩展与标准 OPP。

```bash
"$REPRO_PY" - <<'PY'
import torch
import torch_npu
from vllm_ascend.utils import enable_custom_op
assert enable_custom_op()
for name in ("dsa_lookup_update", "dsa_lookup_prepare_plan", "dsa_maintain",
             "sfa_offload", "sfa_offload_opt"):
    assert hasattr(torch.ops._C_ascend, name), name
import vllm_ascend.vllm_ascend_C as binding
print("正式 binding:", binding.__file__)
PY
```

还必须保留两个 Python 修复：fused forward index 随模型长度增长、配置上限支持 1M；以及 `_skip_drafting` 在异步上下文末端使用零 Tensor 的回退。缺少前者会被 128K 校验拒绝或索引容量不足；缺少后者可能在第 505/509 个输出附近触发上游 `_draft_token_ids` Tensor 断言。

### A3.3 MemFabric 与运行环境

本轮有效依赖原路径为 `/tmp/glm52-fused-ep8-bs4/memfabric-a3/memfabric_hybrid`。`memfabric-a3-provenance.json` 记录了 native 1.2.1 的版本与哈希。两个复现归档均**不包含**该二进制依赖、模型、真实 KV、完整 Python 环境、URMA/provider 或驱动。

同为 aarch64、Python 3.12、torch-npu 2.10、CANN 9.1 的目标环境，可从原机另行导出有效包：

```bash
# 在原机打包；此命令不是在新机下载一个同名 wheel。
tar -C /tmp/glm52-fused-ep8-bs4 -czf /tmp/memfabric-a3-runtime.tar.gz \
  memfabric-a3 memfabric-a3-provenance.json

# 将 tar.gz 传到目标机后解压，使 REPRO_MF_PYTHON 指向其中 memfabric-a3。
# 例如 REPRO_MF_PYTHON=/work/deps/memfabric-a3：
mkdir -p /work/deps
tar -xzf /path/to/memfabric-a3-runtime.tar.gz -C /work/deps
ldd "$REPRO_MF_PYTHON/memfabric_hybrid/lib/libmf_hybm_core.so"
```

还需恢复该包依赖的共享库并确认 `ldd` 没有 `not found`。ABI 或硬件环境不同时应重建依赖并重新跑设备验证，不能仅凭 wheel 的 1.2.0 元数据认为等价。早期 `/tmp/glm52-fused-ep8-bs4/build-memfabric-extensions.sh` 构建的是另一套历史扩展，不是本轮有效 1.2.1 runtime 的完整构建凭据。

### A3.4 解包 runner 并统一替换路径

下面直接使用已归档的 runner，创建新的工作目录，避免覆盖历史结果。不要执行归档中的历史 `prepare_runners.py` 重新派生 runner；其中一些适配是在派生后完成的。

```bash
export REPRO_64="$REPRO_WORK/64k"
export REPRO_1M="$REPRO_WORK/1m"
export REPRO_ENV="$REPRO_WORK/runtime-env.sh"
export REPRO_REPORT="$REPRO_1M/reports"
test ! -e "$REPRO_WORK" || { echo "REPRO_WORK already exists" >&2; exit 1; }
mkdir -p "$REPRO_64" "$REPRO_1M" "$REPRO_REPORT"
tar -xzf "$REPRO_REPO/benchmarks/sparse_kv_offload/a3/sfa_offload_opt/msprof_20261031/reproduce.tar.gz" \
  -C "$REPRO_64"
tar -xzf "$REPRO_REPO/benchmarks/sparse_kv_offload/a3/sfa_offload_opt/one_million_20261031/reproduce.tar.gz" \
  -C "$REPRO_1M"
cp "$REPRO_REPO/benchmarks/sparse_kv_offload/a3/sfa_offload_opt/one_million_20261031/capacity-plan.json" \
  "$REPRO_1M/capacity-plan.json"
cp "$REPRO_1M/runtime-source.diff" "$REPRO_REPORT/runtime-source.diff"

"$REPRO_PY" - <<'PY'
import os
from pathlib import Path
v = os.environ
old_repo = '/data/wangpeng/hhm/vllm-ascend'
replacements = {
    old_repo + '/benchmarks/sparse_kv_offload/a3/sfa_offload_opt/one_million_20261031': v['REPRO_REPORT'],
    '/tmp/glm52-fused-ep8-bs4/runtime-env.sh': v['REPRO_ENV'],
    '/tmp/glm53-flash-ep8-reproduction/venv': v['REPRO_VENV'],
    '/data/wangpeng/KVData/glm52-64k/input': v['REPRO_KV64_INPUT'],
    '/data/wangpeng/KVData/glm52-64k/rank0': v['REPRO_KV64_SNAPSHOT'],
    '/data/model/GLM-5.2-w4a8c8': v['REPRO_MODEL'],
    '/usr/local/Ascend/cann-9.1.0': v['REPRO_CANN'],
    '/tmp/sfa-decode-msprof': v['REPRO_64'],
    '/tmp/sfa-1m': v['REPRO_1M'],
    old_repo: v['REPRO_REPO'],
}
# 长路径先替换，避免被仓库根路径等较短前缀截断。
for root in (Path(v['REPRO_64']), Path(v['REPRO_1M'])):
    for p in root.rglob('*'):
        if p.is_file() and p.suffix in ('.py', '.sh'):
            text = p.read_text()
            for before, after in sorted(replacements.items(), key=lambda x: -len(x[0])):
                text = text.replace(before, after)
            p.write_text(text)
# 用明确的有效 native 包路径取代原机两套历史 extend 路径。
Path(v['REPRO_ENV']).write_text(
    '#!/usr/bin/env bash\n'
    'export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7\n'
    'export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=512 HCCL_DETERMINISTIC=strict\n'
    'export PYTHONHASHSEED=0 OMP_NUM_THREADS=8 VLLM_USE_V2_MODEL_RUNNER=0\n'
    'export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True\n'
    'export VLLM_HOST_IP="${REPRO_HOST_IP}"\n'
    'export PYTHONPATH="${REPRO_MF_PYTHON}:${PYTHONPATH:-}"\n'
    'export MEMFABRIC_HYBRID_EXTEND_LIB_PATH="${REPRO_MF_PYTHON}/memfabric_hybrid/lib"\n'
    'export LD_LIBRARY_PATH="${MEMFABRIC_HYBRID_EXTEND_LIB_PATH}:${LD_LIBRARY_PATH:-}"\n'
)
PY
source "$REPRO_ENV"
"$REPRO_PY" -c 'import memfabric_hybrid; print(memfabric_hybrid.__file__)'
"$REPRO_PY" -m compileall -q "$REPRO_64" "$REPRO_1M"
```

上述替换也覆盖 profiler 使用的 `libascendcl.so` 与 `msprof` 路径；迁移到其它 CANN 安装目录时尤其要检查。不要残留原机模型、venv、仓库或 `/tmp` 路径。新环境重新构建后保存其 `pip freeze`、源码差异和 binary 哈希，历史 `software.json` 是比对依据，不是新环境已经验证成功的证明。

端口使用：capture API 8110；decode API 8897；KV 44040 起、8 worker 使用至 44047；`VLLM_PORT=55710`、`VLLM_DP_MASTER_PORT=55810`。同时只运行一个整网配置。若目标端口被占用，在实际 collector/launch 参数中一致修改并保存，不能批量停止其它任务。

### A3.5 真实 KV 数据：迁移或重新生成

**64K**：迁移同一套 `input/` 和 `rank0/` 到 `REPRO_KV64_INPUT`、`REPRO_KV64_SNAPSHOT`。输入目录须有 `request.json`、`tokenize.json`、`capture_summary.json`，后者状态为 `captured_rank_consistency_passed`；snapshot 有 manifest 和 79 层 payload。不能拼接不同 prompt 的输入和快照。

**1M 复用**：本机数据在 `/tmp/sfa-1m/input`、`/tmp/sfa-1m/snapshot`，将它们成套复制到目标 `$REPRO_1M/input`、`$REPRO_1M/snapshot`。复制时保留文件内容；可重新计算各文件 SHA256，与 `snapshot-manifest.json` 比较。随后更新输入目录 `capture_summary.json` 的 `snapshot` 字段为新目录，保留 request SHA 和 `captured_owner_shards_verified` 状态。此时跳过下面的 prefill 生成命令。

复用数据时可执行下面的复制命令；复用与重算二选一，目标数据目录应尚不存在：

```bash
export REPRO_KV1_SOURCE=/path/to/transferred/glm52-1m
# 原机对应源目录为 /tmp/sfa-1m；只需其中 input 和 snapshot。
test ! -e "$REPRO_1M/input"
test ! -e "$REPRO_1M/snapshot"
cp -a "$REPRO_KV1_SOURCE/input" "$REPRO_1M/input"
cp -a "$REPRO_KV1_SOURCE/snapshot" "$REPRO_1M/snapshot"
"$REPRO_PY" - <<'PY'
import os, json
from pathlib import Path
r = Path(os.environ['REPRO_1M'])
p = r / 'input/capture_summary.json'
s = json.loads(p.read_text())
s['snapshot'] = str(r / 'snapshot')
p.write_text(json.dumps(s, indent=2))
PY
```

**1M 重算**：需要模型、原始 64K `request.json` 作为确定性文本种子，以及 16 个空闲逻辑 NPU。不能重复旧 64K KV 冒充真实 1M KV。以下流程使用修正后的非流式 capture client；不启动历史恢复脚本 `merge_capture.py`。

```bash
mkdir -p "$REPRO_1M/input" "$REPRO_1M/capture_bootstrap"
"$REPRO_PY" "$REPRO_1M/prepare.py"
# 应输出 prepared 1048064；该脚本会重建 capture_bootstrap。

"$REPRO_PY" - <<'PY'
import os, subprocess
from pathlib import Path
root = Path(os.environ['REPRO_1M'])
assert not (root / 'capture-service.log').exists()
with (root / 'capture-service.log').open('w') as log:
    p = subprocess.Popen(['bash', str(root / 'launch-capture.sh')],
                         stdout=log, stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True)
(root / 'capture-service.pid').write_text(str(p.pid))
print('capture process group:', p.pid)
PY
"$REPRO_PY" "$REPRO_1M/capture_client.py" \
  > "$REPRO_1M/capture-client.log" 2>&1
```

capture 使用 `max_model_len=1048576`、chunk=1024、BS1、block=128、8193 blocks、INT8 main/indexer 配置、MTP3、eager、`enable_kvpp=true`，可查看重定位后的 `launch-capture.sh`。它先验证服务端 tokenizer 与本地 1048064 个 token 完全一致，再做真实 prefill。16 个 rank 分别导出自己拥有的层，合并得到 79 层并校验文件 SHA；这不是 16 份完整 KV 副本逐字节对拍。

客户端正常结束会释放自己启动的服务。确认其 worker 已退出且 `npu-smi info` 无残留后，再执行 decode。原机 TP8/KVPP8 捕获曾在缓存分配时 OOM，所以成功的数据来自 TP16/KVPP16；只有八个逻辑 NPU 的环境应迁移已校验快照，或另行验证其 prefill 容量方案，不能把八卡 capture 当成已跑通。

```bash
"$REPRO_PY" - <<'PY'
import os, json
from pathlib import Path
r = Path(os.environ['REPRO_1M'])
s = json.loads((r / 'input/capture_summary.json').read_text())
m = json.loads((r / 'snapshot/manifest.json').read_text())
assert s['status'] == 'captured_owner_shards_verified'
assert m['prompt_tokens'] == 1048064 and len(m['layers']) == 79
assert len(json.loads((r / 'input/tokenize.json').read_text())['tokens']) == 1048064
print('1M real KV ready')
PY
```

### A3.6 编译后的回归检查

设备测试使用同一 CANN、venv、MemFabric 和标准 OPP 环境；与整网测试分开执行。新算子测试会初始化 mapped Host pool，需要空闲设备。

```bash
cd "$REPRO_REPO"
source "$REPRO_ENV"
"$REPRO_PY" -m pytest -q \
  tests/ut/test_ascend_config.py \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/test_dsa_plan_backend.py \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/test_sparse_kv_offload_manager.py \
  tests/ut/attention/test_sfa_kv_offload.py \
  tests/ut/worker/test_model_runner_v1.py
"$REPRO_PY" -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_sfa_offload_opt.py
```

单独检查 1M 索引范围可给最后一条命令加 `-k one_million_index_space`，应有 eager/graph 两项通过，不能只有 skipped。完整新算子设备测试还覆盖旧算子对拍、Host/热点副作用、空 TopK 和输出 padding。算子对拍使用容差，不能替代整网 token 一致性或标准精度评测。

### A3.7 64K、BS4：新旧 fused 的具体命令

以下 collector 自动完成一次预热、三轮正式计时和一次独立八卡 native profiling；每轮全局 8 个请求，每请求输出 512 token。使用 TP4/DP2/EP8、`max_model_len=67584`、2076 blocks、memory utilization=0.94、Host 上限 48 GiB/DP、图桶 16。两个预取和 async maintain 均关闭。

```bash
# K64-old
"$REPRO_PY" "$REPRO_64/collect_sdk.py" \
  --backend sfa_offload --run "$REPRO_64/old-run001" \
  > "$REPRO_64/old-driver001.log" 2>&1

# K64-new：上一组退出并释放 NPU 后运行。
"$REPRO_PY" "$REPRO_64/collect_sdk.py" \
  --backend sfa_offload_opt --run "$REPRO_64/new-run001" \
  > "$REPRO_64/new-driver001.log" 2>&1

for repro_case in old-run001 new-run001; do
  "$REPRO_PY" "$REPRO_64/export_profiles.py" "$REPRO_64/$repro_case"
  "$REPRO_PY" "$REPRO_64/analyze.py" "$REPRO_64/$repro_case"
  "$REPRO_PY" "$REPRO_64/crop_trace.py" "$REPRO_64/$repro_case"
done
```

本轮历史有效旧组叫 `old-run002`，是保留失败尝试后的命名；新机器应使用新的目录，不要求复用历史编号。64K collector 的可调 CLI 只有 `--backend` 和 `--run`，不能把 1M collector 的 `--bs`、`--lookup` 参数传给它。

### A3.8 1M、BS1：每个配置的具体命令

共同配置：TP4/DP2/EP8；全局 2 请求；1048064 输入 + 512 输出；`max_model_len=1048576`；8204 blocks；memory utilization=0.96；Host 上限 256 GiB/DP（实际约 51.15 GiB/DP）；MTP3；主模型 FULL_DECODE_ONLY、图桶 4，draft eager；TopK=2048；`keep_device_kv_cache=false`；两种 prefetch 关闭；`enable_fused_mc2=0`。完整参数会写入每组 `config.json` 与 `launch.sh`。

```bash
# M1-old：旧算子 + fused lookup/update，同步 metadata 管理。
"$REPRO_PY" "$REPRO_1M/collect_sdk.py" \
  --backend sfa_offload --lookup fused_lookup_update --cache-mode offload --bs 1 \
  --run "$REPRO_1M/old-fused-bs1-run001" \
  > "$REPRO_1M/old-fused-bs1-driver.log" 2>&1

# M1-new：新融合算子 + 相同 fused 管理方式。
"$REPRO_PY" "$REPRO_1M/collect_sdk.py" \
  --backend sfa_offload_opt --lookup fused_lookup_update --cache-mode offload --bs 1 \
  --run "$REPRO_1M/new-fused-bs1-run001" \
  > "$REPRO_1M/new-fused-bs1-driver.log" 2>&1

# M1-turbo：旧算子 + turbo lookup，runner 自动设置 async_maintain=true。
"$REPRO_PY" "$REPRO_1M/collect_sdk.py" \
  --backend sfa_offload --lookup turbo_lookup --cache-mode offload --bs 1 \
  --run "$REPRO_1M/old-turbo-async-bs1-run001" \
  > "$REPRO_1M/old-turbo-async-bs1-driver.log" 2>&1
```

三条命令必须顺序运行。每组有 2 个预热请求、6 个正式请求、2 个 profiling 请求，共 10 个成功请求。`fused` 热点历史槽为 10240、物理 stride=10624；`turbo` 在 MTP3 下为 16384 槽、stride=16768，不能把两种方案的差异全部归因于异步 Maintain。

以下仅用于验证 **M1-new-turbo 的配置拒绝**，不产生有效性能结果：

```bash
if "$REPRO_PY" "$REPRO_1M/collect_sdk.py" \
  --backend sfa_offload_opt --lookup turbo_lookup --cache-mode offload --bs 1 \
  --run "$REPRO_1M/new-turbo-async-bs1-run001" \
  > "$REPRO_1M/new-turbo-async-bs1-driver.log" 2>&1; then
  echo 'Unexpected: unsupported combination was accepted' >&2
  exit 1
else
  grep -F 'sfa_offload_opt requires fused_lookup_update' \
    "$REPRO_1M/new-turbo-async-bs1-run001/service-msprof.log"
fi
```

当前新算子只支持 A3、`fused_lookup_update`、INT8 C8。1M 全 HBM 和 BS4 卸载是容量不可行项，没有成功运行命令；仅把上面 `--bs 1` 改成 4 或 `--cache-mode hbm` 不会得到已验证的配置。报告应记录“容量不可行、未运行”，不能填入估算的 TPOT。

### A3.9 msprof 导出、完整调用范围和汇总报告

本轮在实际 8 个 worker 内调用 CANN `aclprof` API，再由 msprof CLI 导出。flags=24999，PipeUtilization、TaskTime L2，有效满批次 `execute_model` 第 25–36 步。直接用 `msprof --application` 包裹 API 父进程曾漏采 worker，不能替代这套采集路径。collector 的 `no_profile=True` 只是关闭原 runner 的另一套 profiling；`collect_sdk.py` 仍会执行独立 native 采集。

```bash
for repro_case in old-fused-bs1-run001 new-fused-bs1-run001 old-turbo-async-bs1-run001; do
  "$REPRO_PY" "$REPRO_1M/export_profiles.py" "$REPRO_1M/$repro_case"
  "$REPRO_PY" "$REPRO_1M/analyze.py" "$REPRO_1M/$repro_case"
  "$REPRO_PY" "$REPRO_1M/crop_trace.py" "$REPRO_1M/$repro_case"
  "$REPRO_PY" "$REPRO_1M/scope.py" "$REPRO_1M/$repro_case"
done
```

`scope.py` 统计原生 SFA 开始至输出处理结束的设备可见范围；新路径额外包含 Cast、有效性 mask，部分小形状还有 padding。旧 `SfaOffloadC8` 已包含 KV gather，不能再虚构一个独立 KVGather 耗时相加。`DsaLookupUpdate` 是元数据管理，不搬运 KV payload。普通 timeline 无法拆出融合内核内“纯 gather”时间。

每个有效 run 应核对：

| 文件 | 验收内容 |
| --- | --- |
| `summary.json` | 功能状态、实际 TP/DP/EP、BS、输入/输出长度、三轮 TPOT、MTP 计数 |
| `bs1-r1/r2/r3/summary.json` | completed=2、共同满批次窗口有效、每请求 512 输出 |
| `repeatability.json` | 两个 DP 的三轮完整 token 序列多重集合一致 |
| `graph-bs1-dp0.json` | FULL，actual_tokens=4、actual_requests=1 |
| `restore.pid*.jsonl` | 8 worker 加载与恢复记录，首次请求 readback_checked=true |
| `msprof-control/done-dp*-tp*.json` | 8 个 worker 均完成采集 |
| `exports.json` | 8 个 native CSV / timeline 导出 |
| `analysis/analysis.json` | 原生 attention 类型正确，存在共同内部完整周期；本轮为 6 周期、每卡 486 次 SFA |
| `analysis/gather-sfa-scopes.json` | 八卡原生及含输出处理的平均耗时 |
| `analysis/decode-steady.json.gz` | 仅原生事件的共同稳态 timeline，可交给 trace 查看器 |

正式 TPOT 取输出 token 80–464 的共同满批次窗口，按实际 MTP 返回 token 数计数。profiling 请求不参与三轮均值。周期内算子累计、通信逻辑范围、重叠时间不能直接相加当 wall latency，也不能把各卡时间求和当全局延迟。

使用逐配置命令时，创建基于实际结果的状态文件，再运行汇总器；不要另起 `matrix.py` 重复整网实验：

```bash
"$REPRO_PY" - <<'PY'
import os, json
from pathlib import Path
r = Path(os.environ['REPRO_1M'])
rows = []
for label in ('old-fused', 'new-fused', 'old-turbo-async'):
    run = sorted(r.glob(label + '-bs1-run*'))[-1]
    summary = json.loads((run / 'summary.json').read_text())
    assert summary['status'] == 'passed', run
    assert json.loads((run / 'repeatability.json').read_text())['all_rounds_match'], run
    assert (run / 'analysis/gather-sfa-scopes.json').exists(), run
    rows.append(dict(label=label, run=str(run), status='passed'))
(r / 'matrix-status.json').write_text(json.dumps(dict(status='finished', matrix=rows), indent=2))
PY
"$REPRO_PY" "$REPRO_1M/report.py"
# 本节重定位后输出到 $REPRO_REPORT，保留历史报告目录。
```

`report.py` 会比较各配置第一正式轮的完整输出，并结合各自三轮重复性记录。它是本轮历史报告生成器，含 TP8 OOM、run002 修复和第 37 token 分歧等固定叙述；迁移后的数值来自新 run，但这些历史文字必须依据新日志修改，不能原样作为新环境结论。核查结果时以本次 CSV/JSON、跨模式输出比较和实际失败日志为准。迁移后应重新生成差异证据；不要把历史 `mtp-boundary-e2e-verification.json` 或 `new-old-output-difference.json` 当作新运行的验证。`retry.py` 是本轮修复后重测 run002 的历史控制器；当前代码正常复现不需要启动它。

### A3.10 已知结果与判断边界

1M 本轮三轮均值：旧 fused 38.094 ms/token，新 fused 35.044，旧 turbo+异步 Maintain 23.099。DP0/TP0 原生 gather+SFA 为旧 fused 138.43 μs、新 fused 161.05 μs；新路径计入输出处理为 190.04 μs。新旧输出从第 37 个 token 分歧，MTP 接受率不同；新组虽可重复，尚不能作为精度等价验收，也不能把端到端 TPOT 改善直接归因于融合内核加速。

本轮新 fused run001 因 MTP 上下文末端空 draft 列表断言失败，修复后使用独立 run002 完成全部请求与采集。失败数据保留但没有混入正式均值。A5、其它量化模型、预取、在线 P/D、不同 BS 或其它硬件需要各自重新验证。

### A3.11 p34 算子更新与独立复测（2026-11-03）

本次导入 `itanfeng/vllm-ascend-csrc` 的 `feat/dsa-mtp-branch-c` 分支、tag `sfa-opt-p34-final`，完整提交为 `540c632ac0489b06be435ae871c90872e216a00a`。仅合入 `csrc/attention/sfa_offload_opt` 的更新，保留本工程的 Torch 接口、656B 物理 KV 行、672B staging、运行期 pool/stride 与当前 KV 写回契约。上游目录的 67 个文件经过 Git blob SHA1 校验，清单见本轮报告目录的 `upstream-source-manifest.json`；工程内适配后文件另有 SHA256 清单。

本工程已将 MTP query 展开成逐 token 行，每行 TopK=2048。因此算子内部 `ASU_MTP_LEVEL=0` 表示 tiling 的逐行格式，整网仍使用 MTP3。直接照搬上游默认值 3 会将每行 TopK 误算为 512。适配还补充了热缓存回填的 MTE2→MTE3 依赖，并保留不分核路径的 UB/元数据保护；不分核且整行 TopK 无效时，提交当前 KV 并直接输出零。

先使用 A3.2 的环境和 A3.7 的 1M 输入、79 层真实 KV snapshot。以下命令使用当前工程源码编译；不需要再次覆盖 vendor 目录：

```bash
cd /data/wangpeng/hhm/vllm-ascend
source /usr/local/Ascend/cann-9.1.0/set_env.sh
source /tmp/glm52-fused-ep8-bs4/runtime-env.sh
export REPRO_PY=/tmp/glm53-flash-ep8-reproduction/venv/bin/python
export SOC_VERSION=ascend910_9391
export COMPILE_CUSTOM_KERNELS=1
export MAX_JOBS=8
"$REPRO_PY" -m pip install -v -e . --no-deps --no-build-isolation

# 35 个设备用例：含 FP16/BF16、eager/graph、Host 边界及 1M 索引。
"$REPRO_PY" -m pytest -x -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_sfa_offload_opt.py
```

已有 CANN 构建缓存时，必须确保变更后的 SFA 头文件重新生成 kernel binary。仅删除 Python 的 `__pycache__` 无法更新设备代码；检查本轮 `installed-kernels-sha256.json` 和安装目录中的实际 `.o`。本轮排查期间曾清除该算子的生成文件、stamp 和 binary，再执行 `bash csrc/build_aclnn.sh "$PWD" ascend910_9391`，保持其余算子缓存；最终旧 C8 binary 未改变。

本轮采集脚本随报告保存，可复制到新的运行目录。迁移环境时，按 A3.1–A3.9 更新脚本中的 Python、CANN、模型、MemFabric、snapshot 和输入路径；`run_decode.py` 及采集器仍默认使用本机路径。

```bash
export REPRO_P34=/tmp/sfa-p34
export REPRO_P34_REPORT="$PWD/benchmarks/sparse_kv_offload/a3/sfa_offload_opt/p34_20261103"
mkdir -p "$REPRO_P34"
cp -a "$REPRO_P34_REPORT/scripts/." "$REPRO_P34/"
cp "$REPRO_P34_REPORT/runtime-env.sh" "$REPRO_P34/runtime-env-clean-npus.sh"
source "$REPRO_P34/runtime-env-clean-npus.sh"

# 保留当前 p34 OPP；构建旧 revision 的 OPP 时不替换当前 Python 安装。
# 本轮直接使用升级前备份；其它环境可用以下命令生成同版本旧包。
export REPRO_PREVIOUS=/tmp/sfa-before-p34
mkdir -p "$REPRO_P34/opp-p34-validated"
cp -a "$PWD/vllm_ascend/_cann_ops_custom/." "$REPRO_P34/opp-p34-validated/"
git worktree add --detach "$REPRO_PREVIOUS" d971c076f4806853a15dffa76c0fa4b9ec2598e1
git -C "$REPRO_PREVIOUS" submodule update --init --recursive
bash "$REPRO_PREVIOUS/csrc/build_aclnn.sh" "$REPRO_PREVIOUS" ascend910_9391
mkdir -p "$REPRO_P34/opp-before"
cp -a "$REPRO_PREVIOUS/vllm_ascend/_cann_ops_custom/." "$REPRO_P34/opp-before/"

# 确认没有本工程推理进程后，先切换为旧 OPP，测 C8。
# p34 包已在上面备份；两组 OPP 使用相同 Torch 调用接口。
"$REPRO_PY" - <<'PYOPP'
import os, shutil
from pathlib import Path
r = Path(os.environ['REPRO_P34'])
active = Path.cwd() / 'vllm_ascend/_cann_ops_custom'
assert (r / 'opp-before/vendors').is_dir()
assert (r / 'opp-p34-validated/vendors').is_dir()
shutil.rmtree(active)
shutil.copytree(r / 'opp-before', active)
PYOPP
"$REPRO_PY" "$REPRO_P34/collect_sdk.py" \
  --backend sfa_offload --lookup fused_lookup_update --bs 1 \
  --run "$REPRO_P34/c8-run006"

# 控制器检查前一组成功退出，再测旧 opt，随后恢复 p34 OPP 并测 p34。
# 迁移时同时修改 next_runs.py 的 root、active 和 py 路径。
"$REPRO_PY" "$REPRO_P34/next_runs.py"

for repro_case in c8-run006 previous-opt-run001 p34-run001; do
  "$REPRO_PY" "$REPRO_P34/export_profiles.py" "$REPRO_P34/$repro_case"
  "$REPRO_PY" "$REPRO_P34/analyze.py" "$REPRO_P34/$repro_case"
  "$REPRO_PY" "$REPRO_P34/crop_trace.py" "$REPRO_P34/$repro_case"
  "$REPRO_PY" "$REPRO_P34/scope.py" "$REPRO_P34/$repro_case"
done
```

本轮正式整网测试使用物理 NPU 8–15（进程内 logical 0–7），三组均使用相同卡组。本轮统一显式设置 `--no-async-scheduling`，并在 snapshot 注册结束、真实请求开始之前，在全部 worker 上预热 `batch_matmul_transpose` 的 BF16 M=1–4 / heads=16 / K=512 / N=256 tiling cache。预热和 CPU barrier 均不进入正式计时。它们是本轮与 A3.10 历史结果的配置差异：初始异步尝试出现主模型图同步与 draft 元数据 all-reduce 阻塞；同步调度的冷启动尝试还观察到 BMM tiling 首次上传时的流同步阻塞。后续预热尝试也曾在原卡组停止推进；更换为空闲的物理 8–15 后完成正式基线。不能仅凭这些线程栈认定故障来自新版算子或 BMM。失败尝试单独保存，不能与有效结果混合。

每组为一次预热、三次正式轮次、一次独立 msprof 请求；每次两个 DP 各一个请求。固定模型 `/data/model/GLM-5.2-w4a8c8`，TP4/DP2/EP8，BS1/rank（全局 BS2），输入 1,048,064、输出 512、总上下文 1,048,576；MTP3，主模型 FULL_DECODE_ONLY/bucket4、draft eager；INT8 主 KV 和 indexer KV，8204 blocks/rank，显存利用率 0.96。使用 `fused_lookup_update`、同步维护、关闭两种预取、`keep_device_kv_cache=false`，Host pool 上限 256GiB/DP。保持 BS1 是由于此前 1M/BS4 的显存容量检查不通过。

正式 TPOT 仍取输出 token 80–464 的共同满批窗口。八 worker 各采集 decode step 25–36，分析全部 rank 的共同内部完整周期。比较原生 gather+SFA、含输出处理的范围、设备周期和 MTP 接受率；各 kernel 累加时间不能当作并行流水的 wall latency。旧 C8 本身也融合了 gather+SFA。A5 路径仅同步源代码，本次没有 A5 硬件验证。


汇总本轮三个成功目录：

```bash
"$REPRO_PY" "$REPRO_P34/report.py" --output "$REPRO_P34_REPORT"
```

补充的单卡算子基准使用物理 NPU0，不运行 MoE/EP 集合通信，因此不能当作 EP8 整网 TPS。它使用合成 BF16 query、INT8 KV、历史长度 1,048,064、4 query rows、16 heads、Q576/V512、TopK2048、物理行 656B、hot stride10624、`scale_value=1/24`，seed8192。CPU 默认 NUMA 策略、Torch CPU threads=2；MemFabric SHARED/world1、reserve/alloc=1GiB。真实 fused Lookup 分别生成 cold、约89.99% hit、全 hit 计划；固定计划做20次预热、三轮各200次图重放、另外100次 profiler 调用。这里的 cold 指 KV miss，而不是 CPU 硬件缓存冷。每个场景对照 C8 验证数值及缓存字节。

```bash
REPRO_STD_VENDOR="$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
for repro_native in native-c8 native-previous-opt native-p34; do
  repro_native_vendor="$REPRO_P34/opp-before/vendors/custom_transformer"
  repro_native_backend=sfa_offload_opt
  if [ "$repro_native" = native-c8 ]; then
    repro_native_backend=sfa_offload
  elif [ "$repro_native" = native-p34 ]; then
    repro_native_vendor="$REPRO_P34/opp-p34-validated/vendors/custom_transformer"
  fi
  ASCEND_RT_VISIBLE_DEVICES=0 \
  ASCEND_CUSTOM_OPP_PATH="$repro_native_vendor:$REPRO_STD_VENDOR" \
  LD_LIBRARY_PATH="$repro_native_vendor/op_api/lib:$REPRO_STD_VENDOR/op_api/lib:${LD_LIBRARY_PATH:-}" \
  "$REPRO_PY" "$REPRO_P34/native_operator_benchmark.py" \
    --backend "$repro_native_backend" --rank 0 \
    --output "$REPRO_P34/$repro_native/dp0-tp0" --profile
done
"$REPRO_PY" "$REPRO_P34/analyze_native.py"
```

自定义 OPP 路径中同时列出选定 vendor 和标准 vendor，并保持选定版本在前，避免框架 bootstrap 将标准包插到最前。原生 CSV 的 `Block Num` 为旧 opt 24、p34 16（Q4），用于辅助核对实际分核路径。单算子图 Event 间隔可能受 CPU 提交空隙限制，性能结论使用 msprof 的 native 和完整调用范围；完整范围包含 Cast/Mask 等输出处理。报告随附这9个场景的原生 CSV 和 timeline 压缩文件。


本轮成功结果见 [p34 报告](benchmarks/sparse_kv_offload/a3/sfa_offload_opt/p34_20261103/report.html)。八卡均值：C8 / 旧 opt / p34 的原生算子耗时分别为 137.385 / 163.017 / 113.460 μs，含输出处理的范围为 137.385 / 191.055 / 141.302 μs；三轮 TPOT 为 42.3076 / 39.4208 / 38.9683 ms/token。p34 相对旧 opt 原生降低30.40%、完整范围降低26.04%；TPOT均值降低1.15%，但三轮范围重叠。两版 opt 在两个 DP 的512个输出token完全一致；C8与opt从第37个token起不同，因此不能将相对C8的整网差异全部归因于算子。该结果仅覆盖本轮 A3 / 同步调度 / BS1 配置。

`report.py` 的数值和输出比较读取实际 run；其中日期、硬件及失败尝试叙述是本轮历史说明，迁移环境时应据新日志更新，并使用新输出目录保留历史报告。按 Input Shapes 的 Q1/Q4 分组只表示 query 行数：Q4 同时包含 verify 和部分 draft，不能仅据此严格拆分模型阶段。

## 附录：A5 启用 turbo_lookup + IndexShare KV 预取（2026-11-05）

本节说明如何在另一台 A5 上开启 `turbo_lookup + prefetch_indexshare_kv`。
沿用第 0–5 节准备的 A5 环境、真实 64K 输入和 KV snapshot；模型、输入、
快照、MemFabric、binding、OPP 路径及本机 IP 均需按目标服务器调整。
不要使用 A3 附录中的 W4A8 模型、A3 MemFabric 扩展或已编译算子包替代 A5 产物。

### 启用配置

关键配置位于 `--additional-config`，不是环境变量：

```json
{
  "enable_fused_mc2": 0,
  "sparse_kv_offload_config": {
    "enabled": true,
    "lookup_backend": "turbo_lookup",
    "attention_backend": "sfa_offload",
    "async_maintain": true,
    "keep_device_kv_cache": false,
    "dram_size_per_dp_GB": 48,
    "topk_buffer_size": 4096,
    "prefetch_indexshare_kv": true,
    "enable_prefetch_with_hidden_states": false,
    "prefetch_top_k": 2048
  }
}
```

`prefetch_indexshare_kv` 在 leader attention 后，将同一 IndexShare/cohort
组内各 follower 的历史 KV miss 提前 Gather 到各自的设备缓存；每个 follower
在 attention 前等待自己的 Gather 完成。`async_maintain=true` 将独立的
Maintain 元数据维护与 attention 重叠；它与 follower KV 预取是两个独立开关。
本方案不启用 hidden-state 预测预取，不需要 `--prefetch-hidden-states`。

MTP3 仍通过以下参数开启：

```bash
--speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":true}'
```

主模型使用 `FULL_DECODE_ONLY`，draft 使用 eager；保留
`VLLM_USE_V2_MODEL_RUNNER=0`。真实卸载需要 decode consumer connector
或本文的离线 KV 恢复 fixture；仅把 JSON 加到普通 prefill 服务上并不能完成复现。
A5 不要选择 `sfa_offload_opt`：当前配置校验只允许该后端用于 A3 fused INT8 路径。

### 使用已有 A5 runner 启动

第 5 节准备的 `lookup/run_decode.py` 已将 `lookup_backend` 固定为
`turbo_lookup`、`async_maintain` 固定为 `true`，并提供
`--prefetch-indexshare-kv` 参数。无需手工替换源码中的默认 `false`；该参数会在
生成启动命令时覆盖默认值。先完成第 9 节的 A5 算子与 binding 准备，确认当前
实际加载的包包含 `dsa_lookup_prepare_plan`、`dsa_maintain`、`dsa_kv_gather`
和 Host-capable attention。更新源码后，应同步重建匹配的 A5 OPP 与 binding，
不能只复制 Python 文件或混用旧二进制。

以下命令在目标 A5 容器内执行，路径沿用正文约定。使用同一份 65536-token
输入和对应 snapshot，TP1/DP8/EP8，MTP3；这里明确将 BS12 定义为
**每 DP rank 12 个请求，全局 BS96**。若目标是全局 BS12，不能照用此批量配置。
这些参数是待复现配置，不是本机已经完成的 A5 BS12 测试结果。

```bash
# 先完成正文第 0–5 节；输出目录必须尚不存在，每次复跑换一个名称。
cd /vllm-workspace/vllm-ascend
source /workspace/pd-inference/runtime-env.sh
export VLLM_USE_V2_MODEL_RUNNER=0

python /workspace/reproduction-runners/lookup/run_decode.py \
  --model /workspace/baseline-mxfp4/model \
  --input /workspace/mxfp4-offload/input \
  --snapshot /workspace/mxfp4-offload/capture/rank0 \
  --env /workspace/pd-inference/runtime-env.sh \
  --binding-dir /workspace/mxfp4-offload/binding \
  --opp /workspace/mxfp4-offload/opp/vendors/custom_transformer \
  --output /workspace/reproduction-runs/turbo-prefetch-bs12-001 \
  --local-bs 12 \
  --memory-utilization 0.94 \
  --port 8897 --kv-port 44040 \
  --profile-ranks 0 \
  --cache-mode offload \
  --prefetch-indexshare-kv
```

不设置 `--num-gpu-blocks` 时，这个 A5 runner 根据 BS 自动计算 blocks，
不要沿用 BS3 的固定值 1559。检查生成的 `launch.sh` 和 `config.json`：
TP1/DP8/EP8、`max_num_seqs=12`、`max_num_batched_tokens=48`、MTP3、
图捕获 bucket48，以及上述两个预取开关应与目标一致。Host 池上限和 HBM 余量
需按目标机器检查；MTP3 的 turbo hot cache 为每请求每层 16384 个历史槽，
另有 tail/padding，不能用 `topk_buffer_size=4096` 估算实际设备缓存容量。

比较 fused 时，使用第 5 节的 `fused` runner、相同输入/snapshot、相同 BS、
MTP 和其他启动参数，省略 `--prefetch-indexshare-kv`，并使用独立输出目录。
核对实际配置为 `lookup_backend=fused_lookup_update`、`async_maintain=false`、
`prefetch_indexshare_kv=false`。两方案依次运行，各自预热后计时三轮；不要同时
占用同一组 NPU。按正文第 6–8 节检查完整输出、共同满批窗口、TPOT 和 token
一致性，窗口过短的轮次不得计入有效均值；需要延长输出时两方案必须一起调整。

### “仅 cohort 首层使用 sfa_offload”的适用范围与验收

2026-11-05 新增的分流位于主仓库
`vllm_ascend/attention/sfa_kv_offload.py`：在 **turbo + 预取 + INT8 C8**
路径中，leader 使用 `sfa_offload`，follower 等待 Gather 后将 ready plan
转换为驻留槽位索引，使用普通 `KvQuantSparseFlashAttention`。
该分流本次只在 A3 的 GLM-5.2 W4A8C8、TP4/DP2/EP8、1M、BS1/DP 上通过
真实请求及 FULL 图验证，不能据此宣称 A5 FP8 也已验证。

正文的 A5 W4A4C8-MXFP4 实验实际使用 **FP8 KV**，且
`runner/fp8_port.py` 会从 `runner/source_overrides/` 加载隔离的 attention、
manager 和 plan backend。该历史 override 不包含本次新增的 INT8 follower
分支。因此，以上命令可以请求开启 A5 IndexShare 预取，但**不能保证 FP8
follower 改用普通 SFA，更不能保证只剩 cohort 首层调用 sfa_offload**。
如需在该 FP8 模型上复现后一行为，还需适配实际加载的 FP8 attention 路径及
对应算子，并完成 A5 验证；不能仅复制 INT8 分支或删除 FP8 override。

验收时同时检查以下证据：

- 生成的启动命令确实包含 turbo、IndexShare 预取和 MTP3；确认实际加载的
  attention 文件及 OPP/binding 路径，避免旧 override 遮蔽新实现。
- 真实请求完整输出，三轮输出 token 按 DP rank 一致，并与同输入、同批量的
  HBM/fused 参考对比；服务启动成功或配置中出现 `true` 不代表功能已验证。
- profiling 中出现 `DsaKvGather`；若要求 leader-only，还需核对主模型各层的
  attention 调用范围：leader 为卸载 SFA，follower 为普通 SFA。MTP 层应单独
  计数，不能直接套用另一批量/另一输出长度的总调用数。
- TPOT 使用不带 profiler 的三轮正式请求；单独采集 profiling，记录 MTP
  acceptance、实际满批窗口和全部配置，勿把 kernel 耗时累加当成端到端延迟。

A3 本次配置、重复性和算子计数保存在
`benchmarks/sparse_kv_offload/a3/turbo_prefetch_leader_only_20261105/`，
仅供检查分流行为参考，不是 A5、64K、BS12 的性能基线。

## 显式独立 KVGather＋原始 SFA 与双预取

通过 `attention_backend="gather_sfa"` 显式选择独立 `dsa_kv_gather` 与普通 SFA。
该选择与 `prefetch_indexshare_kv`、`enable_prefetch_with_hidden_states` 无关：
不开预取、单预取和双预取均可使用分离算子。两个预取同时开启也不会覆盖其他
attention 后端，后端各自的平台及 KV dtype 校验始终有效。

以下是双预取＋分离算子的配置：

```json
{
  "enable_fused_mc2": 0,
  "sparse_kv_offload_config": {
    "enabled": true,
    "lookup_backend": "turbo_lookup",
    "attention_backend": "gather_sfa",
    "async_maintain": true,
    "keep_device_kv_cache": false,
    "dram_size_per_dp_GB": 48,
    "topk_buffer_size": 4096,
    "prefetch_indexshare_kv": true,
    "enable_prefetch_with_hidden_states": true,
    "prefetch_top_k": 2048
  }
}
```

将上述内容合并到原启动命令的 `--additional-config`，保留其他实验所需配置。
无需新增环境变量。`async_maintain` 控制元数据维护，不决定 attention 后端。
默认后端仍为 `sfa_offload`；从旧版双预取配置迁移时，必须显式设置
`attention_backend="gather_sfa"` 才会选择分离路径。

### 数据流与约束

- leader 先执行正式 Lookup/reconcile，复用预测预取已完成的 KV；随后独立
  Gather 补齐正式 TopK 中剩余的 miss，再执行普通 SFA。没有预测的首组、预测
  不覆盖的层和单层 cohort 也执行这一补齐路径，不依赖融合 SFA 兜底。
- follower 仍按组在辅助流预取各自的历史 miss，在本层 attention 前等待对应
  完成事件，再执行普通 SFA。leader 的私有 ready plan 不覆盖共享 miss plan，
  因为各 follower 需要搬运各自层的 KV。
- 保留下一组预测 Gather 对本组最后一个 follower Gather 的依赖，以及
  Maintain、ACLGraph 辅助流收尾和现有 completed-tail-block 写回逻辑。
  普通 SFA 只读设备 KV；未解决的 miss/无效路由由设备侧检查报错，不静默切回
  融合 attention，也不在热路径读取设备标量到 CPU。
- hidden-state 预取原有限制继续适用：`lookup_backend` 必须是 `turbo_lookup`，
  当前预测系数支持 GLM-5.2 的 W4A8/W8A8 配置；仍使用 Model Runner V1、
  decode consumer、TopK2048，不支持的模型/平台/布局不会因此自动获得支持。
- 普通 SFA 按实际 KV dtype 分派：INT8 packed KV 使用
  `npu_kv_quant_sparse_flash_attention`，BF16/FP16 KV 使用
  `npu_sparse_flash_attention`。A5 FP8 的历史 `runner/source_overrides/`
  会覆盖主框架实现，且主框架仍保留原有 FP8 兼容性限制；不要直接套用旧 A5
  隔离 runner 后就认定本功能生效，需同步适配实际导入路径并独立验证。

上述 leader/follower 流程描述开启 IndexShare 预取的情况。关闭该预取时，
`gather_sfa` 在每层 attention 前同步 Gather；hidden-state 预取可独立开关。
分离后端要求 NPU Lookup，支持 `turbo_lookup` 和 `fused_lookup_update`；
hidden-state 预取仍只支持 `turbo_lookup`。CPU Lookup 不支持分离后端或这些预取。
选择融合后端时保留已有预取消费逻辑（包括已完成预取的 C8 follower 使用驻留 SFA
的优化），双预取不再强制将所有层改为分离算子。

### 复现和验证

使用前一节的 A3 真实 KV 恢复方式或已打通的在线 P/D 流程；不要把仅接收
snapshot 的 decode 服务当作普通 prefill 服务提交长文本。MTP3 参数保持为：

```bash
--speculative-config '{"method":"deepseek_mtp","num_speculative_tokens":3,"enforce_eager":true}'
--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4]}'
```

上面 bucket4 对应每 DP 一个请求、每请求最多4个 verify token；改变 BS 时
同步调整图 bucket、调度 token 上限和 Host/HBM 容量预算。turbo 的实际热点
缓存几何仍由 MTP 宽度决定，不是由 `topk_buffer_size` 选择。

回归入口如下。设备测试需要匹配的 NPU custom ops 和 MemFabric 映射环境，
先 source 目标机器自己的运行环境；不能使用另一台服务器的 OPP/扩展二进制。

```bash
python -m pytest -q \
  tests/ut/test_ascend_config.py \
  tests/ut/attention/test_sfa_kv_offload.py \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/test_dsa_prefetch.py \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/test_dsa_plan_backend.py \
  tests/ut/distributed/kv_transfer/sparse_kv_offload/test_sparse_kv_offload_manager.py

python -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_sparse_kv_offload.py \
  -k 'prediction_ready_is_private_to_leader or indexshare_group_gathers_and_next_leader_graph or confirmed_block_writeback_and_rejected_tail'

python -m pytest -q \
  tests/e2e/nightly/single_node/ops/singlecard_ops/test_dual_prefetch_sfa.py
```

验收时使用 `attention_backend=gather_sfa`，分别检查不开预取、单预取及双预取
配置的实际分流。profiling 应出现 `DsaKvGather` 和普通 SFA，三个融合 attention
入口 `sfa_offload`、`sfa_offload_opt`、`npu_fused_sparse_attention_overlap`
的原生任务调用数均应为0。Gather 次数可能包括预测 Gather 和 leader 正式补齐，
不能要求与普通 SFA 的次数一一相等。先验证完整输出、token/数值一致性及跨页
写回，再使用独立不带 profiler 的轮次比较 TPOT；算子存在或配置为 `true`
都不能单独作为端到端正确性的证明。

本次修改不改变 C++/CANN 算子 ABI；已具备 Lookup、Maintain、Gather 和普通
SFA 的环境无需为本次 Python/Triton 框架改动重新构建 native 算子。仍需确保
实际进程导入的是更新后的源码，且所有相关框架文件一起更新。

### 2026-11-06 历史验收（旧控制规则）

以下结果使用旧版双预取强制切换规则，供历史对照；当前复现必须显式配置
`attention_backend="gather_sfa"`。本机 A3 验证已扩展到整网：GLM-5.2-w4a8c8，78 个主层与 MTP 层均启用
卸载，恢复真实64K INT8 KV，TP4/DP2/EP8、MTP3，主模型 FULL 图、draft eager。
BS=2 的三轮512-token输出逐 token 一致，并全部匹配相同快照的全 HBM 参照。
BS=2 未采样平均 TPOT 为24.761 ms/token，全 HBM 参照为21.059 ms/token；
MTP接收率分别为75.372%和84.138%，draft轨迹等价性尚未验证。

BS=2 以 `attention_backend=sfa_offload_opt` 验证配置覆盖：采样区间每个 rank
均为1,185次 `DsaKvGather`、969次 `KvQuantSparseFlashAttention`，融合 attention
调用为0。统计包含采样边界；完整周期耗时另见分析文件，不能将跨流 kernel
耗时相加作为 TPOT。

BS=12（每 DP 6请求，FULL bucket24）已完成相同条件整网对照：双预取方案
三轮平均 TPOT为33.783 ms/token，双预取关闭的融合 `sfa_offload` 为31.731
ms/token，前者高6.47%；两者 MTP接收率均为70.592%。三轮共36条完整
512-token输出按每个DP的多重集合逐 token匹配，均回答 `answer:7319`。
BS12的八卡 profiling 同样确认仅调用独立Gather＋普通量化SFA。

BS12与BS2全HBM的完整序列有差异，融合BS12基线也有相同现象，未进一步
定位其数值来源。保留最初跨BS比较的 `failed_output_check` 原始记录；最终
相同BS验收见实验目录的 `same-batch-reference-check.json` 和 `validation.json`。
本轮验证功能正常，不构成双预取方案提速的结论。

本轮修正了整网预热发现的计划转换问题：原生 Lookup 可将填充行表示为池0、
路由0，不能用 TopK scratch 是否为正来判断该行有效；路由0转换为 SFA 的
无效索引-1。有效池的未解决 miss 和越界路由仍检查，设备断言改为归约后的
标量错误分支，避免本机 A3 整网多流执行中的无条件向量断言异常。

相关单测292项、独立 Host 池 Gather＋SFA 设备回归10项，以及原有预测私有
计划、跨层流依赖和 completed-block 写回设备回归22项均通过。设备测试应与
整网服务串行运行，避免默认 MemFabric store 端口冲突。

完整结果、逐 token 输出、原生算子审计、压缩时间线及复现脚本保存在
[整网双预取验收目录](benchmarks/sparse_kv_offload/a3/dual_prefetch_validation_20261106/README.md)。
这是 A3 的真实 KV 恢复 decode 验证；A5 和在线 P/D 网络传输仍需在目标环境
单独验证。完整 `bash format.sh ci` 在 pre-commit 安装依赖时因缺少 SOCKS
支持中断；本次相关 Python 的 Ruff 与补丁空白检查通过。


## kvio主分支：三个 attention 配置复测与兼容适配（2026-11-06）

本轮在 `dsa-offload-develop-kvio` / `915a1c1f6` 上重新编译，并经确认补充旧/opt
融合后端与 hidden-state 预取的兼容适配。当时 `attention_backend` 接受
`sfa_offload`、`sfa_offload_opt`、`npu_fused_sparse_attention_overlap` 三个显式值。
该节记录2026-11-06旧控制规则下的实验。当时双预取覆盖后端选择；当前已取消
该规则，分离算子必须显式配置 `attention_backend="gather_sfa"`。

共同配置为 offload enabled、`lookup_backend=turbo_lookup`、
`enable_prefetch_with_hidden_states=true`、`async_maintain=true`、
`keep_device_kv_cache=false`、TopK2048。三项的差异如下：

| 测试 | prefetch_indexshare_kv | attention_backend | --kv-cache-dtype | 实际 attention |
| --- | --- | --- | --- | --- |
| 1（历史配置） | true | sfa_offload_opt（当时被覆盖；当前复现改用gather_sfa） | int8 | 独立Gather＋普通量化SFA |
| 2 | false | npu_fused_sparse_attention_overlap | auto（本模型BF16） | 旧overlap融合 |
| 3 | false | sfa_offload_opt | int8 | opt融合 |

旧overlap不能直接消费packed C8 KV；使用auto保留BF16主KV，历史C8快照按原scale
反量化恢复。opt仍要求A3与INT8 KV，但现在同时接受turbo紧凑计划（控制偏移2080）
及fused_lookup_update宽计划（16384）。hidden预取仍只允许turbo_lookup。
旧算子适配使用GPU私有宽计划，不覆盖共享cohort计划，工作区可复用并纳入显存预算。
本轮C++改动在Torch binding校验层，native ABI及计算内核不变，需要重新编译binding。

正式矩阵统一采用64K、全局BS8、TP4/DP2/EP8、MTP3、FULL bucket16、draft eager，
每请求输出512 token。旧算子BF16缓存开销较大，因此降低批量完成同BS功能对照；
额外保留了BS12双预取的合并后复测结果。三项均完成三轮输出及八卡profiling，
各自输出多重集合跨轮一致，24/24条测量输出均答出`answer:7319`。

三项平均TPOT分别为30.488、28.466、36.635 ms/token。dtype及MTP接收率不同，
这些数字不能直接作为纯算子性能比较。实际采样中每rank：测试1为1,185次Gather＋
969次普通量化SFA，融合attention为0；测试2/3各为216次预测Gather＋969次指定融合。

严格的测试1/3逐token对齐未通过：每轮2/8条完整序列匹配，其余最早在token86
出现差异。原始`failed_output_check`记录保留；设备数值容差回归通过不等于整网
精度完全等价。本轮通过的是运行、分流、任务答案与跨轮稳定性检查。

[完整报告、编译日志、代码差异及profiling](benchmarks/sparse_kv_offload/a3/kvio_main_three_cases_20261106/README.md)
包含复现脚本、308项UT、14项Gather/旧融合设备用例、68项opt回归（含Meta）的记录。
人工短TopK诊断未通过的边界也已单独保留，不能将其解释为已支持任意手工计划。


## 显式选择独立 Gather＋SFA（2026-11-09，替代此前双预取强制切换规则）

当前配置规则详见上文“显式独立 KVGather＋原始 SFA 与双预取”。以下为关闭
两种预取、仅启用分离后端的示例；双预取示例见上文。复用历史脚本时，需将配置
中的 attention_backend 显式改为 `gather_sfa` 才会走分离算子。

```json
{
  "sparse_kv_offload_config": {
    "enabled": true,
    "lookup_backend": "turbo_lookup",
    "attention_backend": "gather_sfa",
    "prefetch_indexshare_kv": false,
    "enable_prefetch_with_hidden_states": false,
    "async_maintain": true
  }
}
```

两种预取开关可以分别开启或关闭，均不改变所选 attention 后端：

| attention_backend | 独立 Gather＋SFA 路径 |
| --- | --- |
| gather_sfa | 显式启用，与预取开关无关 |
| sfa_offload | 保留原融合后端及已有预取消费逻辑 |
| sfa_offload_opt | 保留 opt 融合后端及已有预取消费逻辑 |
| npu_fused_sparse_attention_overlap | 保留旧 overlap 融合后端及已有预取消费逻辑 |

`gather_sfa` 要求 NPU Lookup（turbo_lookup 或 fused_lookup_update），不支持 CPU Lookup。
不开 IndexShare 预取时，每层在 attention 前同步 Gather；开启后，leader 同步 Gather，
follower 消费预取完成的私有计划。hidden-state 预取可独立开启，仍要求 turbo_lookup。
其他后端的设备和 KV dtype 限制保持有效，即使同时开启双预取也不会被绕过。
默认后端仍为 `sfa_offload`。本次为框架侧修改，无需重新编译 C++ 算子。


### 2026-11-09 显式分离配置的八卡整网复测

已使用上文双预取配置（`attention_backend="gather_sfa"`、两个预取均true）完成
A3 GLM-5.2-w4a8c8真实64K快照恢复测试：BS8、TP4/DP2/EP8、MTP3、主模型FULL
bucket16、draft eager、INT8主KV、78个主层及MTP层卸载，每请求输出512 token。
三轮24/24答案正确，每DP完整输出序列多重集合跨轮一致，并逐token匹配此前同BS
分离方案。平均TPOT29.758 ms/token；本次没有做融合后端性能或精度等价对照。

八个rank均采集到1,185次DsaKvGather、969次KvQuantSparseFlashAttention，
融合attention调用为0。首次启动因控制端口44046占用失败，使用空闲的API端口8898
及P/D端口45120–45127后通过。复现时需检查端口；不要停止其他实验来释放端口。

[本次脚本、完整输出、原生算子审计和profiling](benchmarks/sparse_kv_offload/a3/explicit_gather_sfa_20261109/README.md)
包含完整启动命令。本测试仅覆盖A3真实KV恢复decode，A5和在线P/D传输须另行验证。
