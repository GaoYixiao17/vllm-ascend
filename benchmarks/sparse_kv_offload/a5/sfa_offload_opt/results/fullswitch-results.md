# 小形状全切换与 16 卡验证结果

实验时间：2026-10-25 至 2026-10-26（北京时间）。

**小形状数值偏差与 Graph 停滞已修复，8 卡和 16 卡全切换验证通过，不再回退旧 SFA。**

## 修复内容与原因

此前新算子会依据 `GetBlockNum()/query_rows` 为小形状自动选择 2 或 4 段 S2 拆分，进入额外的跨核 softmax/输出归并和全局同步路径。该路径改变 BF16 归并顺序；问题版本在整网第二个 Graph bucket 捕获时发生停滞。48 行不拆分，因而此前只保留了该形状的新算子路径。

现在与原 C8 的 TND 行为对齐，host 统一指定 `S2Split=1`，Cube 和 Vector 均读取 host 策略，不再自行根据核心数推导。AIC/AIV 都初始化 tiling 指针，保证两类核心读取同一份策略。新融合算子继续负责全部形状的 KV Gather 与 Attention；这不是按小形状回退旧算子。

这一修改消除了下述真实输入数值偏差，并使整网 `[12,48]` Graph 捕获与回放通过。实验性 split-S2 的底层同步实现没有继续启用，也不声称该实现已独立修复。

## 数值与 Graph 回归

保存的第一层真实输入覆盖 T=`1,2,3,4,6,8,12,24,48`，另加 T=12、输出补齐48行，共10组：

- 新算子与原 **FP8** SFA 的输出逐元素完全一致，最大绝对差均为0。
- Eager 与每组 Graph 连续4次回放逐元素完全一致。
- 输出有限，补齐区域为零。

证据：`real-shapes-nosplit.json`、`real-shapes-nosplit-v2.log`。这些是保存的真实输入回归结果，不扩展声称所有可能输入的中间层输出都已逐元素验证。

反向 pool_id、请求间不同页表、变长 MTP、656B目的缓存、BF16、FP8 views、真实 MemFabric CPU池、ACL Graph 和输出补齐的两次回归也通过 CPU golden；见 `pool-regression-result.json` 和 `nosplit-regression.log`。BF16 golden 容差保持5e-4。

## 整网结果

模型：`/mnt/sfs_turbo/models/GLM-5.2-w4a4c8-mxfp4`。保持原有权重转换、NZ布局和 FP8 兼容层。

配置：TP1，EP=DP，BS=12/rank，真实65,536-token KV回放，每请求输出512token，MTP=3；FULL_DECODE_ONLY，capture sizes `[12,48]`，MTP enforce_eager；`turbo_lookup`、异步Maintain开启，两种预取关闭，CPU池48GiB/rank，6212blocks，`keep_device_kv_cache=false`。

| 拓扑 | 轮次 | 请求数 | 输出token数 | 与HBM参考逐token一致 |
|---|---|---:|---:|---|
| 100单机 TP1/DP8/EP8 | 预热+第二轮 | 192 | 98,304 | 全部通过 |
| 100+112 TP1/DP16/EP16 | 预热+第二轮 | 384 | 196,608 | 全部通过 |
| 16卡，采集rank0/rank8 profiling | 额外一轮 | 192 | 98,304 | 全部通过 |
| 合计 | 5轮 | **768** | **393,216** | **全部通过** |

每轮所有 DP rank 均达到BS=12。16卡所有rank均通过校验；同rank不同请求、不同rank的输出均一致。两种Graph bucket在16个rank均成功捕获。

## Profiling 实际执行证明

两台机器各采集一份原始和解析后的整网 trace。CANN `op_statistic.csv`：

| rank | 机器 | SfaOffloadOpt次数 | SfaOffloadC8次数 | Opt平均耗时 |
|---|---|---:|---:|---:|
| 0 | 192.168.0.100 | 1293 | **0** | 207.757us |
| 8 | 192.168.0.112 | 1293 | **0** | 204.632us |

这与源码中无条件切换到 `_C_ascend.sfa_offload_opt` 相互印证，排除了沿用旧的小形状回退。统计包含本轮采集窗口，不能直接用平均算子耗时推导整网TPOT或相对HBM加速比。

trace 目录：

- `evidence/node100/replay-sfa-opt-nosplit-dp16-20261025/bs12-sfa-opt-full-profile-r0/profile/dp0/`
- `evidence/node112/replay-sfa-opt-nosplit-dp16-20261025/bs12-sfa-opt-full-profile-r0/profile/dp8/`

各目录内保留原始 CANN 数据、`ASCEND_PROFILER_OUTPUT/trace_view.json`、`kernel_details.csv`、`op_statistic.csv` 等。计数证明另存为各case的 `profile-proof-rank*.json`。

## 性能边界

8卡非profiling第二轮：TPOT **15.7749ms**，汇总稳定吞吐 **6092.47token/s**；满批交集窗口4.830s，每请求最少253个计时token。定义与原始数据见8卡 `bs12-sfa-opt-r1/summary.json`。

**16卡正确性通过，但本轮正式性能计时未通过。** 第二轮客户端报 `Not enough streamed token events in the stable window`；独立校验仍确认全部192请求各512token匹配HBM。不能将预热或profiling轮的表观TPOT作为有效16卡性能，也不能给出可靠的16卡吞吐或相对HBM提升比例。本次任务完成的是全切换正确性、Graph和16卡运行验证。

## 补丁、环境与复现

- `small-shape-fix.patch`：相对上次池映射修复版本的3文件增量。
- `kernel-fixes-full.patch`：相对 csrc commit `83cf49e8f7f624f85ee6927487da3356512ebdd5` 的完整修复。
- `framework-hook.patch`：全形状无条件接入新算子，没有旧SFA形状回退。
- `sfa-opt-nosplit-v2.run`：本次通过验证的算子包。`sfa_opt_binding.so` 与上次绑定一致，SHA为 `8b7a66fe3d8040d2296a88594d8e46be26549c3486e5ca27bd701dd51a3ec6aa`。
- `FINAL-MANIFEST.json`、`artifact-parity.json`：请求数、profiling证明、二进制/补丁SHA及两端一致性。
- `evidence/node100/`：8/16卡配置、请求/SSE、校验JSON、rank0 trace和实际runner。
- `evidence/node112/`：16卡配置与日志、rank8 trace、单算子回归与构建日志。

CANN9.1，torch2.10 / torch-npu2.10.post4，Ascend950DT。引擎为 `a521df6c9451b6a2bbf1fec4df03eaeacb2a12c6`；112使用对应冻结源码副本。工作副本 `/home/bob/dp16-validation-20261025/sfa-opt-source`；原始review clone保持不变。代码尚未提交或推送。

重建：在csrc的83cf49e8上应用完整补丁（若已应用上次池映射补丁，则只应用增量，二者不要重复应用），运行：

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export CMAKE_BUILD_PARALLEL_LEVEL=8
cd csrc
bash build.sh --pkg --ops=sfa_offload_opt --soc=ascend950 -j8
bash build/cann-ops-transformer-custom_linux-aarch64.run --install-path=<独立OPP目录>
```

Torch绑定构建脚本 `build_sfa_opt_binding.py` 使用 `/experiment/source/csrc` 的原引擎适配器，路径需与容器挂载对应。将新OPP vendor置于现有验证OPP链首位，保留原Lookup/Maintain依赖。不要覆盖系统CANN或其他容器。

本机已准备的16卡case在112容器 `va-dp16-validation-20261025` 的 `/experiment/replay-sfa-opt-nosplit-dp16-20261025` 和100容器 `va-pr24-validation-20261024` 的 `/tmp/dp16-validation-20261025/replay-sfa-opt-nosplit-dp16-20261025`。复跑时复制到新的case目录，更新launch及bootstrap中的RUN路径，排除旧PID、状态、日志和请求结果，避免覆盖证据；使用各端 `supervise.py`、100端协调服务 `start_opt_coord.py`，以及本目录 `run_sfa_opt_stage.py <新case名>`。完整参数与环境以归档的 `command.json`、`launch.sh`、`bootstrap/benchmark_paths.py` 为准。

实验最初的nosplit v1遗漏了AIC tiling指针初始化，未通过测试，已移至 `failed/`。**只能使用v2包**。本次8/16卡及所有成功回归均使用v2。

两端本实验模型服务和协调服务均已停止；结束检查时16张卡均无运行中的NPU进程。没有停止其他人的测试。

后续更新（2026-10-26）：计时链路已修正，扩大至 2048-token 输出后三轮 16 卡正式稳态计时通过；参见 [计时修正报告](timing-results.md)。本文件原有失败计时记录继续保留。
