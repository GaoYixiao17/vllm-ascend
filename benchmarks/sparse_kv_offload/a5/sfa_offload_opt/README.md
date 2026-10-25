# A5 SfaOffloadOpt 全形状融合与 16 卡计时复现

本目录保存实际验证过的独立算子补丁、Torch 绑定、实验 runner、FP8 兼容层、参数模板和计时测试。该路径由独立 bootstrap 显式启用；没有改动引擎默认 attention 后端。大模型、真实 KV payload、二进制和完整 profiling 不进入 Git。

## 已验证性能

模型为 GLM-5.2-w4a4c8-mxfp4，保持原权重转换和 NZ 布局；A5 / CANN9.1 / torch2.10 / torch-npu2.10.post4。CPU KV 使用 MemFabric 映射；turbo_lookup + async Maintain，两种预取关闭，keep_device_kv_cache=false，MTP=3。

| 拓扑与负载 | TPOT ms | 总吞吐 token/s | 平均每卡 token/s | 状态 |
|---|---:|---:|---:|---|
| TP1/DP8/EP8，BS12/rank，64K+512 | 15.7749 | 6092.47 | 761.56 | 历史单轮有效结果 |
| TP1/DP16/EP16，BS12/rank，64K+2048 | 14.5206 | 13447.15 | 840.45 | 修正计时后三轮中位数 |

8 卡与 16 卡的输出长度和计时方法不同，不能直接据此计算扩展效率。16 卡三轮 TPOT 为 14.4398 / 14.5544 / 14.5206 ms；吞吐为 13564.47 / 13409.91 / 13447.15 token/s。共同稳态窗口 21.921–22.314 秒，所有 16 rank 在窗口内采样保持 BS12，每请求至少 1505 个计时 token，接收延迟 p99 为 0.269–0.345 ms。没有同配置全 HBM 长输出性能对照，不报告相对 HBM 加速比。

16 卡 2048 输出的前 512 token 与已有 HBM 参考逐 token 相同，完整输出在 rank 内、rank 间一致，三轮完整输出哈希一致。上述历史BS12计时记录的HBM对照长度为512。后续BS16/24/32已完成共享前缀扩容及同BS完整2048-token HBM校验，见仓库根 [RESULTS.md](../../../../RESULTS.md)。

详细定义、阈值和逐轮结果：`results/timing-results.md`、`results/timed-stage-status-v2.json`。原始大数据保留在 112 节点 `/home/bob/sfa-offload-opt-timing-20261026`、`/home/bob/sfa-offload-opt-fullswitch-20261025`，包括两端请求/SSE、metrics 和 rank0/rank8 profiling。

## 算子修正与优化

`kernel-fixes-full.patch` 相对独立仓库 `itanfeng/vllm-ascend-csrc` 的 commit `83cf49e8f7f624f85ee6927487da3356512ebdd5`，只应用这一完整补丁即可。`small-shape-fix.patch` 是相对前一池映射修复的增量，不能与完整补丁重复应用。

- 新融合路径在一个 SfaOffloadOpt 中完成按 lookup membership 的 KV gather 和 sparse attention；Lookup/Maintain 继续由已有后端负责，不将本次路径描述为 LightningIndexer 全融合。
- 从 membership control 读取真实 pool_id 和 stride，支持非恒等池映射；按 token-row host 页表定位 CPU KV，避免把请求或 block 索引混作 pool id。
- 对齐 656-byte C8 host/destination 记录、BF16 query 与 FP8 views，并使用正确的 TopK 来源。
- 小形状统一使用 host 选择的 S2Split=1，AIC/AIV 初始化同一 tiling 策略；避免自动拆分改变 BF16 归并顺序及 Graph 停滞。所有形状使用新融合算子，没有旧 SFA 小形状回退。
- Torch binding 按真实 query 行数调用，再将 Graph padding 行补零；无有效 TopK 的输出清零，避免未初始化值泄漏。

真实输入 T=1/2/3/4/6/8/12/24/48 及 T12→48 补齐共 10 组，新旧 FP8 SFA 逐元素相同，每组 Graph 连续 4 次回放相同；反向 pool_id、不同页表、变长 MTP、实际 MemFabric 池等回归通过。16 卡整网 profiling：rank0 和 rank8 各 1293 次 SfaOffloadOpt、0 次 SfaOffloadC8，平均约 207.76 / 204.63 us。算子统计不能直接推导整网加速比。

## 重建独立 OPP 与绑定

```bash
git clone https://github.com/itanfeng/vllm-ascend-csrc.git csrc-opt
cd csrc-opt
git checkout 83cf49e8f7f624f85ee6927487da3356512ebdd5
git apply /path/to/this-directory/kernel-fixes-full.patch
source /usr/local/Ascend/cann-9.1.0/set_env.sh
export CMAKE_BUILD_PARALLEL_LEVEL=8
cd csrc
bash build.sh --pkg --ops=sfa_offload_opt --soc=ascend950 -j8
bash build/cann-ops-transformer-custom_linux-aarch64.run --install-path=/path/to/independent-opp
```

不要覆盖系统 CANN；将新 vendor 放在已经验证的 Lookup/Maintain OPP 链前。绑定来源为 `sfa_opt_binding.cpp`，`build_sfa_opt_binding.py` 按原容器 `/experiment` 挂载构建，其他环境需调整 base、CANN include/lib 和引擎 csrc 路径。它还编译引擎的 NPUBridge.cpp 和 NPUStorageImpl.cpp，不要替换原量化或权重转换。

实际验证的 binding SHA256 为 `8b7a66fe3d8040d2296a88594d8e46be26549c3486e5ca27bd701dd51a3ec6aa`；OPP 制品哈希见 `results/artifact-parity.json`。本目录代码经过格式化，源码哈希可与历史记录不同；制品证明指向当时实际加载的二进制。

## 部署 runner 与启动

1. 引擎源以 `a521df6c9451b6a2bbf1fec4df03eaeacb2a12c6` 为本次运行基线。两节点保留原 FP8 兼容层和 PR24 Lookup/Maintain 构建依赖。
2. 将本目录 `runner/` 放入实验根的 `runner16-opt/`。其中 `source_overrides/` 保存实际 FP8/SfaOffloadOpt 实验接线；`framework-hook.patch` 仅说明接线差异，runner 已包含，不要重复应用。
3. 100 节点实验根为 `/tmp/dp16-validation-20261025`，112 容器内为 `/experiment`。将本目录顶层实验脚本复制到对应实验根，模板见 `cases/node100` 与 `cases/node112`。修改实际依赖路径，并为新实验设置唯一 case 路径。
4. 每个 case 的 bootstrap/benchmark_paths.py、bootstrap/sitecustomize.py 和 launch.sh 必须同步更新 RUN 路径、binding/OPP 路径。PYTHONPATH 的顺序须使 case bootstrap 和 runner 优先于引擎源，以安装实验 hook。
5. 输入目录 `/previous/mxfp4-offload/input` 需包含真实 request.json/tokenize.json；snapshot 需有 manifest.json 和完整层 payload。100 使用 `/previous/mxfp4-offload/capture/rank0`，112 使用 `/previous/mxfp4-offload/snapshot`。已有 HBM token 参考位于 100 实验根的 `replay-hbm/validation-r0.json`。数据与参考不可用时不能跳过正确性检查。
6. 100 执行 start_opt_coord.py，提供 28916 上的 control/ready 屏障；分别在两节点用 `python supervise.py CASE` 启动模型。每个新 case 不能带旧 server.pid 或 ready 标记。保留所有旧实验结果。

本次有效配置为 max_model_len=69632、num_gpu_blocks_override=6656、CPU 池上限48 GiB/rank（实际约41.58 GiB）、max_num_seqs=12、max_num_batched_tokens=48、FULL_DECODE_ONLY capture sizes=[12,48]，MTP enforce_eager=true。实际生效完整参数与路径以 `cases/*/launch.sh` 和 `command.json` 为准。模板 experiment.json 的 case 字段继承了旧名称，目录和启动命令才是有效依据。

`prepare_timed_case.py` / `clone_timed_v2.py` 保存了从上一成功 case 克隆到本次 case 的全过程；它们依赖已有目录，仅首次创建时可用，复跑应改成新的唯一 case 名。启动前检查 API/RPC/store/DP-master/KV/coord 端口。v2 使用 API8926、RPC29926、VLLM_PORT56910、DP master57010、KV44180；最终端口覆盖位于 launch.sh 的 exec 前。

## 正式计时与回归

`run_timed_stages_v2.py` 在 112 宿主执行，通过 SSH 调用 100 容器客户端，自动更新协调标签。改好新 case 后按 512 预热/测量、2048 预热、2048 三轮测量执行。512 正式轮共同窗口只有1.058秒，已按既定阈值判无效；没有将失败样本或预热结果纳入正式结果。

单轮客户端示例（在100容器内，先通过协调服务设置相同 label 和 BS）：

```bash
python /tmp/dp16-validation-20261025/client_timed_mp.py \
  --port 8926 --local-bs 12 \
  --input /previous/mxfp4-offload/input \
  --output-root /tmp/dp16-validation-20261025/NEW_CASE \
  --run bs12-timed-2048-r1 \
  --reference /tmp/dp16-validation-20261025/replay-hbm/validation-r0.json \
  --output-tokens 2048 --stable-begin 256 --stable-end 1920 \
  --min-tokens 192 --min-window-seconds 2
```

客户端使用16个进程、每rank12线程。SSE分隔符到达时记录 perf_counter_ns，所有接收结束后才解析/落盘；API hook 添加同主机 benchmark_emit_ns。API发送侧 TPOT 不是纯 NPU 时间。按实际 token_ids 累计计数，包含 MTP 多token帧；吞吐是所有192请求共同窗口内实际 token 增量/时间。每请求 TPOT 为首末事件时间差/token差，再取请求均值。

有效性要求：共同窗口≥2秒、每请求≥192计时token且≥3事件、≥3个完整metrics样本且所有rank保持BS12、收发吞吐差≤5%、延迟非负且p99≤100ms。每轮保存原始SSE/chunks、result.json、metrics.json和summary.json。

```bash
python test_client_timed_mp.py
python test_timed_http.py
```

前者4项单元回归检查 MTP 计数、占用下降、接收积压和短窗口；后者独立假SSE服务覆盖多进程真实接收。`test_real_shapes_nosplit.py`、`eval_distinct_pages.py` 为NPU/真实输入回归，依赖已保存的真实输入 `.pt`，不能在缺少该数据时宣称运行通过。回归证据在 results/。

## BS16 → BS24 → BS32 最新结果

完整过程、64K输入构造、TP8真实KV捕获、同BS全HBM参考生成、两节点命令和逐轮数据见仓库根 [RESULTS.md](../../../../RESULTS.md)。复现模板及脚本位于 `bs_sweep/`。

共享前缀配置下，TP1/DP16/EP16、64K+2048，三轮中位数：

| BS/rank | TPOT ms | 总吞吐 token/s | 平均每卡 token/s |
|---:|---:|---:|---:|
| 16 | 15.257 | 17031.0 | 1064.4 |
| 24 | 19.003 | 20996.7 | 1312.3 |
| 32 | 22.334 | 24202.4 | 1512.6 |

BS32三轮吞吐为24017.9–28271.4 token/s，吞吐未达到5%以内稳定性；表中使用中位数。全部9472个全长请求匹配同BS全HBM参考，50份节点级共享前缀/私有尾块审计通过。共享65280token，CPU池约13.12GiB/rank，上限16GiB/rank。

旧 `prepare_bs_sweep.py` / `run_bs_sweep.py` 为独立KV实验历史。BS16最终有效结果15.60365ms/17000token/s；独立BS24主机池82.31GiB/rank分配失败。重跑大BS请使用新 `bs_sweep/stage_reproduction.py` 和冻结模板，避免依赖旧case克隆链。
