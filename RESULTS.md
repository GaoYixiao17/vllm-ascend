# A5 GLM-5.2：BS16 → BS24 → BS32 卸载复现与结果

2026-10-26，192.168.0.100 + 192.168.0.112，共16张 Ascend950DT（96 GiB HBM/卡）。模型为 `/mnt/sfs_turbo/models/GLM-5.2-w4a4c8-mxfp4`，TP1/DP16/EP16，以下 BS 均指每个 DP rank 的请求数。保持已跑通全HBM路径的权重转换和 NZ 布局，不替换量化方案。

本实验先由完整模型做真实 TP8 prefill，保存64K KV，再在decode节点恢复snapshot并生成2048 token。计时覆盖D端的共同稳态输出窗口，P端计算、snapshot恢复和P/D网络传输不计入吞吐。所有请求使用相同提示词，prefix cache共享前缀、尾块独立；适用范围是同一真实KV的热回放。

## 1. 结果与限制

三轮正式数据分别取TPOT和吞吐中位数：

| BS/rank | 总请求数 | TPOT ms | 16卡吞吐 token/s | 平均每卡 token/s | TPOT vs BS16 | 吞吐 vs BS16 |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 256 | 15.257 | 17031.0 | 1064.4 | — | — |
| 24 | 384 | 19.003 | 20996.7 | 1312.3 | +24.55% | +23.28% |
| 32 | 512 | 22.334 | 24202.4 | 1512.6 | +46.39% | +42.11% |

- BS16→BS24：吞吐+23.28%，TPOT+3.7455 ms。
- BS24→BS32：吞吐+15.27%，TPOT+3.3318 ms。
- BS16→BS32：吞吐+42.11%，TPOT+7.0773 ms。

BS32三轮吞吐为24,202.4 / 28,271.4 / 24,017.9 token/s，最高/最低相差17.71%；TPOT为22.334 / 21.758 / 22.355 ms。它满足预先规定的TPOT与MTP接受率收敛条件，但吞吐没有达到5%以内稳定性。表格使用中位数，保留全部原始数据，不将最快轮作为代表值。收发两侧的吞吐一致，具体波动来源尚未定位。

本轮没有开启profiling，也没有同配置的全HBM正式吞吐对照。全HBM运行用于生成正确性参考，不能据此报告卸载相对全HBM加速比。

### 1.1 正式逐轮数据

BS16第1轮为通过正确性和计时检查的慢轮；根据预定停止规则，最终选择第2/3/4轮，未删除第1轮。

| BS | 正式轮 | TPOT ms | 总吞吐 token/s | 整轮MTP草稿token接受率 | 纳入中位数 |
|---:|---:|---:|---:|---:|---|
| 16 | 1 | 57.922660 | 4929.186 | 3.1019% | 否 |
| 16 | 2 | 15.635873 | 16841.931 | 92.9111% | 是 |
| 16 | 3 | 15.228055 | 17302.044 | 92.9111% | 是 |
| 16 | 4 | 15.257160 | 17031.037 | 92.9111% | 是 |
| 24 | 1 | 19.002659 | 20996.672 | 88.8350% | 是 |
| 24 | 2 | 18.975931 | 21033.493 | 88.8350% | 是 |
| 24 | 3 | 19.029870 | 20686.388 | 88.8350% | 是 |
| 32 | 1 | 22.334446 | 24202.386 | 88.4544% | 是 |
| 32 | 2 | 21.757793 | 28271.416 | 88.4536% | 是 |
| 32 | 3 | 22.354701 | 24017.897 | 88.4544% | 是 |

全部种子、15个预热轮、10个正式轮、计数器和稳定窗口信息保存在 [matched-hot-status.json](benchmarks/sparse_kv_offload/a5/sfa_offload_opt/bs_sweep/results/matched-hot-status.json)。结构化汇总见 [FINAL-RESULTS.json](benchmarks/sparse_kv_offload/a5/sfa_offload_opt/bs_sweep/results/FINAL-RESULTS.json)。

### 1.2 MTP状态与历史独立KV实验

早期共享回放中，BS16曾从约59 ms、MTP接受率1.48%，切换到约15 ms、92.91%。本轮即使做了5次预热，BS16正式第1轮仍为57.923 ms、接受率3.10%，第2轮才进入高接受率状态。具体根因尚未定位；完整输出一直按同BS全HBM参考验证，不能仅凭接受率变化认定某个KV错误。

最终选中三轮的整轮接受率：BS16约92.911%，BS24约88.835%，BS32约88.454%。这些是各轮请求前后metrics计数器之差，不是共同窗口内的采样值。增大BS时输出序列及接受率发生变化，性能变化包含这些影响，不能全部归因于算子利用率。

旧独立KV结果：BS12为14.5206 ms/13447.15 token/s；BS16三轮中位数为15.60365 ms/17000.00 token/s，相对BS12吞吐+26.42%、TPOT+7.46%。独立BS24计划CPU池82.31 GiB/rank，在112 rank13的MemFabric初始化失败。随后改用共享前缀。历史独立KV与本表共享配置分开统计。

## 2. 环境、代码与容量配置

| 项目 | 本次实际配置 |
|---|---|
| 软件 | CANN9.1、torch2.10、torch-npu2.10.post4、Python3.12 |
| 引擎运行基线 | `a521df6c9451b6a2bbf1fec4df03eaeacb2a12c6` |
| 上次复现代码提交 | `23e18dd7ffa533f6c2e43283212cccf309640f3a` |
| 算子源码 | `itanfeng/vllm-ascend-csrc`，`83cf49e8f7f624f85ee6927487da3356512ebdd5` + 本仓库完整补丁 |
| 融合路径 | SfaOffloadOpt nosplit-v2，所有形状使用新算子 |
| KV卸载 | MemFabric映射CPU池，turbo_lookup + async Maintain |
| 开关 | 两种预取关闭、`keep_device_kv_cache=false`、MTP3且draft enforce_eager |
| 统一容量 | max_num_seqs=32、max_num_batched_tokens=128、2048 KV blocks、CPU池上限16 GiB/rank |
| Graph | FULL_DECODE_ONLY，capture sizes `[12,16,24,32,48,64,96,128]` |
| 输入/输出 | 65536 / 2048 token，max_model_len=69632，seed=1024 |
| 权重/NZ | 与已跑通全HBM路径一致，模型约389.88 GiB，日志权重占用46.261 GiB/rank |

实际binding SHA256：`8b7a66fe3d8040d2296a88594d8e46be26549c3486e5ca27bd701dd51a3ec6aa`。源码格式化不保证重编译二进制SHA相同；该SHA标识本次实际加载的制品。

前缀实际共享65280token，即510个128-token完整块；剩余256个输入token和decode尾块保持请求独立。恢复hook只拷贝未命中的snapshot后缀；每轮首请求逐字节检查全部79层共享前缀。每轮两节点的main/indexer页表均审计共享块相同、私有尾块互不重叠、尾块不覆盖前缀。实际CPU池约13.12 GiB/rank，HBM观测约83000 MiB/卡，未出现容量失败。

### 2.1 容器与冻结依赖

| 节点 | 容器 | 实验根 | 引擎源 |
|---|---|---|---|
| 100 | `va-pr24-validation-20261024` | `/tmp/dp16-validation-20261025` | `/home/bob/vllm-ascend` |
| 112 | `va-dp16-validation-20261025` | `/experiment` | `/experiment/source` |

112宿主 `/home/bob/dp16-validation-20261025` 挂载到容器 `/experiment`，宿主驱动通过SSH调用100容器。两端使用host网络，配置好HCCL/URMA及驱动、拓扑挂载。实际网卡为 `enp39s0f3`。迁移机器时须同时修改两端IP、网卡、容器名、runner中的协调URL与launch中的路径；本节命令针对原100/112环境。

已有镜像及挂载依赖冻结在112宿主 `/home/bob/a5-bs12-sfa-opt-backup-20261026`：

```bash
cd /home/bob/a5-bs12-sfa-opt-backup-20261026
sha256sum -c SHA256SUMS
# 112节点
docker load -i image-node112.tar.gz
# 把node100镜像传到100后，在100执行docker load -i image-node100.tar.gz
```

标签为 `va-a5-bs12-sfa-opt:node100-20261026` / `va-a5-bs12-sfa-opt:node112-20261026`。每张镜像内 `/opt/a5-bs12-repro/runtime-node100.tar.gz` 或 `runtime-node112.tar.gz` 包含运行时依赖；在新容器中恢复：

```bash
# 分别在对应节点的新容器执行；恢复位置必须为空，避免覆盖已有实验。
tar -xzf /opt/a5-bs12-repro/runtime-node112.tar.gz -C /
# 100改用runtime-node100.tar.gz。
```

新建容器的完整HostConfig/Mounts见备份 `container-node100.json`、`container-node112.json`，实际docker run示例及镜像校验方法见该备份 `README.md`。模型、KV和宿主驱动是外部依赖；新容器需按下表挂载。不要用空挂载覆盖已恢复的实验根。后续命令复用上表现有容器名。

| 数据 | 112宿主 | 100宿主 | 容器内 |
|---|---|---|---|
| 模型 | `/mnt/sfs_turbo/models/GLM-5.2-w4a4c8-mxfp4` | 同路径 | 同路径，只读 |
| 已有输入/快照根 | `/home/bob/va-main-a5-pd-inference` | `/home/bob/va-a5-offload` | `/previous`，只读 |
| 本次输入 | 上述根下`mxfp4-offload/input` | 同相对路径 | `/previous/mxfp4-offload/input` |
| 本次snapshot | 上述根下`mxfp4-offload/snapshot` | `mxfp4-offload/capture/rank0` | 对应相对路径 |

OPP链包括 `sfa-opt-opp-nosplit-v2`、`artifacts/kvio-native-merge-20261025/opp`、`artifacts/full-base-opp`；另需PR24绑定、MemFabric/URMA依赖、FP8 overlays、`runner16-opt`。本次两端的实际依赖路径全部保存在 [启动模板](benchmarks/sparse_kv_offload/a5/sfa_offload_opt/bs_sweep/cases)。源码重建OPP/binding的命令见 [SfaOffloadOpt README](benchmarks/sparse_kv_offload/a5/sfa_offload_opt/README.md#重建独立-opp-与绑定)，该步骤不能省略Lookup/Maintain的原有制品链。

## 3. 将脚本部署到两端

以下命令在112宿主执行。仓库和模板包含文本与小型结果JSON，模型、KV payload、二进制和原始SSE大包保留在外部目录。

```bash
REPO=/home/bob/vllm-ascend
A5="$REPO/benchmarks/sparse_kv_offload/a5"
docker exec va-dp16-validation-20261025 mkdir -p /tmp/a5-repro
tar -C "$A5" --exclude=__pycache__ -cf - . |
  docker exec -i va-dp16-validation-20261025 tar -xf - -C /tmp/a5-repro
ssh bob@192.168.0.100 'docker exec va-pr24-validation-20261024 mkdir -p /tmp/a5-repro'
tar -C "$A5" --exclude=__pycache__ -cf - . |
  ssh bob@192.168.0.100 'docker exec -i va-pr24-validation-20261024 tar -xf - -C /tmp/a5-repro'
```

容器中复现工具位于 `/tmp/a5-repro/sfa_offload_opt/bs_sweep`。下面先选第4节的已有数据，或执行第5节生成新数据，再做第6节；两条数据路径都要重新生成同BS全HBM参考。

## 4. 路径A：校验已有真实KV

已有snapshot来自完整模型真实TP8 prefill，78主层+1 MTP层，共79层。八个TP rank的components SHA一致，允许每个decode DP rank复用rank0源snapshot；目标请求的私有块仍各自分配。

```bash
docker exec va-dp16-validation-20261025 python \
  /tmp/a5-repro/sfa_offload_opt/bs_sweep/validate_snapshot.py \
  --input /previous/mxfp4-offload/input \
  --snapshot /previous/mxfp4-offload/snapshot
ssh bob@192.168.0.100 'docker exec va-pr24-validation-20261024 python \
  /tmp/a5-repro/sfa_offload_opt/bs_sweep/validate_snapshot.py \
  --input /previous/mxfp4-offload/input \
  --snapshot /previous/mxfp4-offload/capture/rank0'
```

校验包括：精确65536 token、request SHA与capture_summary相同、捕获状态、79层manifest、所有payload文件SHA256。原prompt SHA见冻结模板experiment.json，原始数据哈希不能套用于重建的数据。

## 5. 路径B：从文本构造输入并捕获真实KV

这一步单独占用112的8张卡，先完成再跑16卡decode。约需30 GiB额外空间保存八个rank的snapshot，迁移时只需rank0和输入。使用新目录，保留已有数据。

### 5.1 构造精确65536-token请求

```bash
# 112宿主；run-id每次改新值。
RUN_ID=20261026-repro1
docker exec va-dp16-validation-20261025 python \
  /tmp/a5-repro/sfa_offload_opt/bs_sweep/prepare_capture.py \
  --root "/workspace/glm52-capture-$RUN_ID" \
  --model /mnt/sfs_turbo/models/GLM-5.2-w4a4c8-mxfp4 \
  --host-ip 192.168.0.112
docker exec va-dp16-validation-20261025 python \
  "/workspace/glm52-capture-$RUN_ID/prepare-input.py"
```

源脚本 [prepare-input.py](benchmarks/sparse_kv_offload/a5/capture/prepare-input.py) 使用模型AutoTokenizer和chat template：`intro + record*2500 + ending`，逐行裁剪至不超过65536 token，再用 `hello` 调整长度，最多10次后断言恰好65536。输入文本是确定性的合成验证记录，KV由完整checkpoint真实计算，不生成随机KV。

生成文件：`input/request.json`（temperature=0）、`input/tokenize.json`（完整token IDs）、`input/input-provenance.json`（request SHA及来源）。不要手工修改prompt或tokens后继续复用旧KV。

### 5.2 启动TP8 prefill并捕获79层

```bash
# 确认112八卡和8110端口空闲；此时不要启动decode服务。
docker exec va-dp16-validation-20261025 python \
  /tmp/a5-repro/sfa_offload_opt/supervise.py \
  "/workspace/glm52-capture-$RUN_ID" \
  > "/home/bob/glm52-capture-$RUN_ID-supervisor.log" 2>&1 &
CAPTURE_SUPERVISOR=$!
docker exec va-dp16-validation-20261025 python \
  "/workspace/glm52-capture-$RUN_ID/run-capture.py"
# 仅停止这个capture case的进程组。
docker exec va-dp16-validation-20261025 python \
  /tmp/a5-repro/sfa_offload_opt/stop_server.py \
  "/workspace/glm52-capture-$RUN_ID"
wait "$CAPTURE_SUPERVISOR"
npu-smi info
```

launch使用TP8/DP1/EP、block128、540 blocks、FP8 KV/indexer、MTP3、enforce_eager、关闭prefix cache；完整命令保存在新capture目录 `launch.sh`。capture hook在真实65536-token prefill完成时保存各层，不将decode生成KV冒充prompt KV。

客户端等待8110健康，调用服务 `/tokenize`，与本地65536 token精确相等后发起8-token输出请求。随后比较8个rank的79层components，核对rank0所有payload SHA，生成 `input/capture_summary.json`，状态必须为 `captured_rank_consistency_passed`。失败时检查capture目录的 `service.log`，不得跳过检查。

### 5.3 将同一份输入和rank0快照复制到两节点

```bash
DATA_ROOT="/home/bob/va-main-a5-pd-inference/mxfp4-offload-$RUN_ID"
mkdir "$DATA_ROOT"
docker cp "va-dp16-validation-20261025:/workspace/glm52-capture-$RUN_ID/input" "$DATA_ROOT/input"
docker cp "va-dp16-validation-20261025:/workspace/glm52-capture-$RUN_ID/capture/rank0" "$DATA_ROOT/snapshot"
rsync -a "$DATA_ROOT/" "bob@192.168.0.100:/home/bob/va-a5-offload/mxfp4-offload-$RUN_ID/"
# 通过已有/previous只读挂载访问新子目录，两端统一使用：
# /previous/mxfp4-offload-$RUN_ID/input
# /previous/mxfp4-offload-$RUN_ID/snapshot
```

按第4节在两端运行validate_snapshot.py，将input/snapshot替换成上述新路径。新快照不保证与旧snapshot逐字节相同，后续必须重新生成全HBM参考。

## 6. 创建独立case并先生成全HBM参考

### 6.1 检查资源与端口

```bash
# 两节点均检查；保留其他任务，等八卡均可用后再启动。
npu-smi info
ssh bob@192.168.0.100 npu-smi info
ss -lnt
ssh bob@192.168.0.100 ss -lnt
```

需空闲端口：coord28916；全HBM API8956、RPC30226、store57512（VLLM_PORT57510）、DP-master57610、KV44480起；卸载API8966、RPC30326、store57712（VLLM_PORT57710）、DP-master57810、KV44580起。KV控制端口还包括各rank偏移，完整参数见launch模板。全HBM与卸载先后运行，不同时占用16卡。

### 6.2 从冻结模板创建新run-id

```bash
# 112宿主；即使复用原始KV，也使用新run-id和新报告目录。
RUN_ID=20261026-repro1
REPORT="/home/bob/sfa-offload-opt-bs-sweep-$RUN_ID"
mkdir "$REPORT"
docker exec va-dp16-validation-20261025 python \
  /tmp/a5-repro/sfa_offload_opt/bs_sweep/stage_reproduction.py 112 \
  --run-id "$RUN_ID" --report "$REPORT"
ssh bob@192.168.0.100 "docker exec va-pr24-validation-20261024 python \
  /tmp/a5-repro/sfa_offload_opt/bs_sweep/stage_reproduction.py 100 \
  --run-id '$RUN_ID' --report '$REPORT'"
```

如果使用第5节的新数据，在两条stage命令末尾均追加：

```bash
--input-dir "/previous/mxfp4-offload-$RUN_ID/input" \
--snapshot-dir "/previous/mxfp4-offload-$RUN_ID/snapshot"
```

该脚本只准备文件，不启动服务；输出新case及脚本路径，拒绝覆盖旧文件。case为 `replay-hbm-RUN_ID` / `replay-offload-RUN_ID`，脚本文件为 `bs_sweep_RUN_ID_*.py`。协调label也包含RUN_ID，避免旧ready标记使屏障提前通过。启动模板experiment.json包含继承的历史provenance及BS12字段，实际生效的容量和并发以command.json、launch.sh和客户端 `--local-bs` 为准；新数据须以第4节输出和本轮结果为准。

112脚本写到容器 `/experiment`，因此可直接从宿主 `/home/bob/dp16-validation-20261025` 运行。100写到 `/tmp/dp16-validation-20261025`。原冻结runner/OPP/binding路径保持不变，避免改变权重或算子环境。

### 6.3 全HBM参考捕获

```bash
python "/home/bob/dp16-validation-20261025/bs_sweep_${RUN_ID}_run_prefix_hbm_reference.py" \
  > "$REPORT/hbm-reference-driver.log" 2>&1
cat "$REPORT/hbm-reference-status.json"
```

驱动在100启动协调服务，再启动两节点。先BS1输出512建立共享前缀，然后BS12/16/24/32各输出2048。`sparse_kv_offload_config.enabled=false`；bootstrap逐层断言79层主KV均在NPU且为FP8，日志出现 `DSA_FULL_HBM_REGISTERED 79`。没有CPU卸载池；instrumentation不要求未加载的SfaOffloadOpt schema。

参考生成要求每个请求完整输出、同rank请求间和所有16个rank输出一致。`reference.json` 按rank保存token IDs。参考捕获客户端不读取旧gold，兼容的 `--reference` 参数仅保留CLI形状。这些轮按warmup运行，不作为全HBM正式性能基线。

参考位置（100容器）：

```text
/tmp/dp16-validation-20261025/replay-hbm-RUN_ID/
  bs1-RUN_ID-hbm-reference-512-r0/reference.json
  bs12-RUN_ID-hbm-reference-2048-r0/reference.json
  bs16-RUN_ID-hbm-reference-2048-r0/reference.json
  bs24-RUN_ID-hbm-reference-2048-r0/reference.json
  bs32-RUN_ID-hbm-reference-2048-r0/reference.json
```

本次BS24/32的全HBM输出从第5个token起与旧小batch参考不同；旧卸载BS24完整2048输出与同BS全HBM一致，因此不能跨batch复用旧gold。必须先得到各自BS参考，再验证卸载。

## 7. 运行 BS16 → BS24 → BS32 卸载

```bash
# 上一节phase必须为passed，且其服务已退出。
python "/home/bob/dp16-validation-20261025/bs_sweep_${RUN_ID}_run_matched_hot_sweep.py" \
  > "$REPORT/matched-hot-driver.log" 2>&1
cat "$REPORT/matched-hot-status.json"
python /home/bob/vllm-ascend/benchmarks/sparse_kv_offload/a5/sfa_offload_opt/bs_sweep/summarize.py \
  "$REPORT/matched-hot-status.json" > "$REPORT/summary.json"
```

顺序固定：BS1输出512种子轮；BS16→24→32，每档5次完整2048-token预热，再做3至6次正式测量。最近三轮TPOT最大/最小≤1.05且整轮MTP接受率最大−最小≤0.02时停止该档；6轮后仍未收敛则标记不稳定，不输出单一中位数。预定规则没有约束吞吐波动，报告必须另外保留吞吐范围。

每个请求完整2048 token逐token匹配同BS全HBM参考。客户端会拒绝短参考，即使前512匹配也不能视为全长校验通过。每轮调用两端audit_prefix_layout.py，验证8+8个rank的共享前缀和私有尾块。

手工单轮示例，供排错（在100容器执行；服务需已启动，协调control.json的label/bs必须同步）：

```bash
ROOT=/tmp/dp16-validation-20261025
RUN_ID=20261026-repro1
LABEL="bs24-$RUN_ID-manual-r1"
python - "$ROOT/coord/control.json" "$LABEL" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
temporary = path.with_suffix('.tmp')
temporary.write_text(json.dumps({'label': sys.argv[2], 'bs': 24, 'profile': False}))
temporary.replace(path)
PY
python "$ROOT/bs_sweep_${RUN_ID}_client_timed_matched_hbm.py" \
  --port 8966 --local-bs 24 \
  --input /previous/mxfp4-offload/input \
  --output-root "$ROOT/replay-offload-$RUN_ID" --run "$LABEL" \
  --reference "$ROOT/replay-hbm-$RUN_ID/bs24-$RUN_ID-hbm-reference-2048-r0/reference.json" \
  --output-tokens 2048 --stable-begin 256 --stable-end 1920 \
  --min-tokens 192 --min-window-seconds 2
```

不要与自动驱动同时提交额外请求。新数据应同步修改手工命令input路径。自动驱动结束时会精确停止自己的case进程组，核实协调服务cmdline后按PID退出；不得使用宽泛pkill停止其他任务。

## 8. 计时定义、正确性与回归

客户端使用16个接收进程，每rank BS个线程。收到SSE事件时先记录perf_counter_ns，全部接收完才解析/写盘，避免解析影响接收时钟。API hook在发送前加同主机benchmark_emit_ns，用于发送/接收交叉检查。MTP多token帧按真实token_ids累计，不能按SSE帧数当token数。

共同窗口为每个请求token256至1920的时间区间交集。要求：

- 窗口≥2秒；每请求≥192个计时token、至少3个事件。
- 至少3个完整metrics样本，所有16个rank均保持本档BS。
- 收发吞吐差≤5%，接收延迟非负且p99≤100 ms。
- 完整输出、同BS全HBM比较、共享块和私有尾块审计均通过。

TPOT：每个请求在窗口内首末事件时间差/token差，再对请求取算术平均。吞吐：共同窗口内所有请求的真实输出token增量/窗口时长；不是平均TPOT的倒数。API发送侧也不是纯NPU执行时间。

选中三轮的最短窗口/最少计时token：BS16为21.725秒/1411，BS24为25.270秒/1288，BS32为27.952秒/1193。每轮保留原始SSE、chunks、result.json、metrics.json、summary.json、前缀页表与审计证明。

本次独立归档复查：9472个完整2048-token请求全部匹配同BS全HBM参考，另有16个种子512-token请求；25个非种子轮×两节点，共50份页表审计全部通过。见 [ARCHIVE-VERIFICATION.json](benchmarks/sparse_kv_offload/a5/sfa_offload_opt/bs_sweep/results/ARCHIVE-VERIFICATION.json)。

CPU可执行检查（使用已有Python环境，需安装`regex`）：

```bash
python -m pip install regex
python benchmarks/sparse_kv_offload/a5/sfa_offload_opt/bs_sweep/test_reproduction.py
python benchmarks/sparse_kv_offload/a5/sfa_offload_opt/test_client_timed_mp.py
python benchmarks/sparse_kv_offload/a5/sfa_offload_opt/test_timed_http.py
```

大形状算子实测覆盖T64/96/128、T24→96/T32→128 padding以及32个独立pool；新SfaOffloadOpt与旧FP8 SFA逐位相同、Graph连续4次回放相同、输出finite且padding为零。脚本与已跑结果见bs_sweep/scripts及results/real-shapes-large-*.json。这些NPU回归依赖原始真实输入张量；未携带输入时不能宣称重新验证通过。

## 9. 全HBM关闭prefix cache时的容量估算

两节点全HBM启动日志均为 `Available KV cache memory: 38.19 GiB`，这是本次maxBS32、gpu_memory_utilization=0.94环境下的预算，不是96 GiB减权重的简单差值。

真实79层manifest中：主KV每token `79×656` bytes，22层indexer每token `22×(128+4)` bytes，总计54728 bytes/token。

| 序列长度 | KV净载荷/序列 | 38.19 GiB预算的净载荷上限/卡 |
|---|---:|---:|
| 65536输入，无decode增长 | 3.340332 GiB | 11 |
| 65536输入+2048输出 | 3.444717 GiB | 11 |
| 65536输入+4096输出 | 3.549103 GiB | 10 |

这是净载荷估算，未包含allocator布局/对齐、null block、MTP lookahead及可能增加的临时内存。**尚未实测无prefix cache的BS11，不能把11条称为已验证并发。** 16卡对应的净载荷估算上限为176条，实际应按所有rank最小容量和最终块规划确定。

当前参考case人为固定 `--num-gpu-blocks-override 2048`，每块128token。一条64K+2048至少528块，故当前配置只能容纳3条独立序列/卡（16卡48条）；此前BS32能跑依赖共享前缀。测试全HBM无共享极限时，改为 `--no-enable-prefix-caching`，取消该override，保留同一权重、FP8、MTP及Graph配置，再读取实际num_blocks并逐档验证，不能直接套用本表卸载并发。

第4节validate_snapshot.py同时输出净载荷和这个估算，便于重新计算不同snapshot。实际快照校验输出见 [hbm-capacity-estimate.json](benchmarks/sparse_kv_offload/a5/sfa_offload_opt/bs_sweep/results/hbm-capacity-estimate.json)。

## 10. 数据归档与复核命令

本次112宿主绝对目录：`/home/bob/sfa-offload-opt-bs-sweep-20261026`。

| 文件 | 内容 |
|---|---|
| `matched-hot-node100.tgz` / `matched-hot-node112.tgz` | 正式共享实验配置、bootstrap、全部请求/SSE、metrics、页表与日志 |
| `hbm-reference-node100.tgz` / `hbm-reference-node112.tgz` | 同BS全HBM捕获与参考 |
| `prefix-exploratory-node100.tgz` / `prefix-exploratory-node112.tgz` | 早期状态变化、旧跨BS gold失败及后续同BS参考核对证明 |
| `independent-node100.tgz` / `independent-node112.tgz` | 历史独立BS16三轮数据 |
| `ARCHIVE-MANIFEST.json` | 8份归档的字节数与SHA256，总计737081926 bytes |
| `SHA256SUMS` | 本地报告、代码及归档校验值 |
| `verify_archived_outputs.py` | 对9472个请求及两端审计的独立复查 |

```bash
cd /home/bob/sfa-offload-opt-bs-sweep-20261026
sha256sum -c SHA256SUMS
python verify_archived_outputs.py
```

新run归档示例（112宿主）：

```bash
ssh bob@192.168.0.100 "docker exec va-pr24-validation-20261024 \
  tar czf - -C /tmp/dp16-validation-20261025 replay-offload-$RUN_ID replay-hbm-$RUN_ID" \
  > "$REPORT/node100.tgz"
docker exec va-dp16-validation-20261025 \
  tar czf - -C /experiment "replay-offload-$RUN_ID" "replay-hbm-$RUN_ID" \
  > "$REPORT/node112.tgz"
gzip -t "$REPORT/node100.tgz" "$REPORT/node112.tgz"
sha256sum "$REPORT/node100.tgz" "$REPORT/node112.tgz" > "$REPORT/ARCHIVE-SHA256SUMS"
```

Git保存小型汇总、逐轮JSON、冻结启动模板和复现脚本；模型、KV payload、镜像及原始SSE归档按上述绝对路径交接。原BS12 profiling/镜像备份 `/home/bob/a5-bs12-sfa-opt-backup-20261026` 保持原样。
