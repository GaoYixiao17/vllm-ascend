# 16 卡 SfaOffloadOpt：修正计时与扩大稳态窗口

日期：2026-10-26。结果：**三轮正式测试全部通过**。BS=12/DP rank、全局并发 192，客户端 TPOT 中位数 **14.5206 ms**，16 卡吞吐中位数 **13447.15 token/s**；按 16 卡平均 **840.45 token/s/卡**。

## 正式结果

| 轮次 | 共同窗口秒 | 接收侧 TPOT ms | API 发送侧 TPOT ms | 16 卡 token/s | 每请求最少计时 token | 接收延迟 p99 ms |
|---|---:|---:|---:|---:|---:|---:|
| r1 | 21.921 | 14.4398 | 14.4411 | 13564.47 | 1505 | 0.334 |
| r2 | 22.314 | 14.5544 | 14.5557 | 13409.91 | 1518 | 0.269 |
| r3 | 22.138 | 14.5206 | 14.5222 | 13447.15 | 1509 | 0.345 |

三轮客户端 TPOT 范围 14.4398–14.5544 ms，吞吐范围 13,409.91–13,564.47 token/s。API 发送侧 TPOT 中位数 14.5222 ms。每轮共同窗口内有 36–37 个完整 metrics 采样，16 个 rank 的 running requests 均为 12；发送/接收吞吐相差约 0.0027%。均未开启 profiling。吞吐除以卡数是平均值，不代表独立单卡模型性能。

## 计时链路修正

旧客户端在单进程内用 192 个线程接收，并逐帧解析、写盘与 flush，接收时间戳在 JSON 解析之后，可能把 CPU/磁盘处理排队计入 TPOT。新客户端使用 16 个 spawn 进程，每进程 12 个接收线程；读取 SSE 分隔符时立即记录 perf_counter_ns，在所有进程接收完毕的全局屏障之后才解析和落盘。

实验 bootstrap 中的 benchmark_emit_stamp.py 在 ChatCompletionStreamResponse.model_dump_json 完成序列化后追加 benchmark_emit_ns。API 和客户端位于 100 节点同一个容器，使用同主机单调时钟。发送时间戳位于网络发送之前：这是 **API 发送侧 TPOT**，包含上游调度/流式输出影响，不能当成纯 NPU 执行耗时。发送与接收统计同时保留，用于识别接收积压。

统计按实际 token_ids 增量计数，MTP 一帧多个 token 按实际数量计入。每个请求的 TPOT 为窗口内首末事件时间差除以对应累计 token 差，再对 192 个请求求均值。全局吞吐为相同共同窗口内累计实际输出 token 数除以窗口时长，并非 TPOT 倒数相加。

## 稳态窗口与有效性条件

先测 512 输出：预热后正式轮正确性通过，接收延迟 p99=0.931 ms，但所有请求共同的稳定 token 窗口仅 1.058 秒，小于预设 2 秒，因此保留失败记录，不报告正式性能。接收链路修好后，短输出下跨 DP 的共同稳态仍然不足。

随后扩大为 2048 输出，显式预热一轮，再测三轮。稳定 token 范围为 256–1920；取全部 192 个请求的发送侧和接收侧稳定区间的交集。共同窗口 21.921–22.314 秒，每请求至少保留 1505–1518 个计时 token。

测试前固定的有效性条件：共同窗口 ≥2 秒；每请求 ≥192 个实际计时 token 且 ≥3 个事件；共同窗口内 ≥3 个完整 metrics 样本且全部 16 rank 维持 BS12；发送/接收吞吐差 ≤5%；时间戳延迟非负且接收延迟 p99 ≤100 ms。全部正式轮均通过。预热轮不纳入正式中位数。

## 配置与正确性边界

- 两节点：192.168.0.100 + 192.168.0.112，各 8 张 Ascend950DT，TP1 / DP16 / EP16。
- 模型：/mnt/sfs_turbo/models/GLM-5.2-w4a4c8-mxfp4，64K 真实 KV snapshot 回放，输出 2048 token，MTP=3。
- Lookup/Maintain：turbo_lookup，async_maintain=true，keep_device_kv_cache=false，精确预取和预测预取均关闭；CPU 池 48 GiB/rank。
- 全形状使用 sfa_offload_opt 的 nosplit-v2 修正，无旧 SFA 回退；Graph FULL_DECODE_ONLY，capture sizes [12,48]。权重转换、量化和算子实现沿用上一轮通过验证的配置。
- 为容纳 64K+2048+MTP 余量，max_model_len 从 67584 提高为 69632，num_gpu_blocks_override 从 6212 提高为 6656。具体生效参数以各节点 command.json 和 launch.sh 为准。
- 引擎源 commit a521df6c9451b6a2bbf1fec4df03eaeacb2a12c6，算子基于 83cf49e8 加池映射、格式及小形状 Graph 修正；制品哈希保存在 experiment.json、loaded-artifacts-dp*.json 和上轮完整报告。

每轮 192 请求均完成 65536 prompt + 指定输出长度。各请求前 512 个 token 与已有全 HBM 参考逐 token 一致；完整 2048 输出在每 rank 的 12 请求及所有 16 rank 间一致，三轮正式测试的 rank0 完整 token 序列哈希也一致。**尚无同配置全 HBM 的完整 2048-token 参考，因此不宣称完整 2048 token 已与 HBM 验证，也不据此给出相对全 HBM 加速比。**

本轮只修计时与扩大窗口；整网算子 profiling 证据沿用 [上轮报告](fullswitch-results.md)。本轮没有新增 profiling。

## 验证、异常和收尾

4 个计时单元测试通过，覆盖 MTP 多 token 计数、占用下降拒绝、接收积压拒绝和短窗口拒绝；多进程假 HTTP/SSE 集成测试通过，目标约 6.25 ms/token、测得约 6.27 ms/token。真实 vLLM 序列化 hook 时间戳检查通过。

首次新 case 在模型加载前遇到端口 56712 占用，已保存失败日志。重建 v2 case 后 API=8926、RPC=29926、VLLM_PORT=56910、DP master=57010、KV=44180，正式测试成功。归档未修改原始 experiment.json；其中 case 字段由克隆继承为旧名，实际 v2 目录和生效 launch.sh/command.json 是本轮依据。

正式测试结束后，仅停止本次两个 v2 服务的进程组和经命令行核实的协调服务 PID，保留其他任务。原始结果、失败样本与完整日志均已保留。

## 证据索引

- timed-stage-status-v2.json：六轮状态、有效性及指标完整 JSON。
- evidence/node100/replay-sfa-opt-timed-dp16-v2-20261026/：六轮原始 SSE、chunks、每请求 result、metrics、summary，模型配置与服务日志。
- evidence/node112/replay-sfa-opt-timed-dp16-v2-20261026/：另一节点的配置、制品证明、加载日志和退出记录。
- timing-node100-20261026.tar.gz / timing-node112-20261026.tar.gz：对应完整归档；同时含初次端口失败 case。
- client_timed_mp.py / benchmark_emit_stamp.py：本次实际执行的计时实现。
- run_timed_stages_v2.py：本次预热/测量顺序和阈值；README.md：复现说明。
- FINAL-MANIFEST.json：正式汇总、跨轮 token 哈希及本目录代码/归档 SHA256。
