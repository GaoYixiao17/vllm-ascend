# 四卡并发，每个Host服务一张卡

配置沿用BS16、MTP3、64行、TopK2048、656 B/READ、实际命中率94.9996948%；主Gather16 AIV/jetty、window64、CQinterval16、inflight2048。使用node05 NPU0–3，按顺序对应node04/node03/node05/node07；node05为本机回环。每host512 MiB池，仅一张卡在offset0读。

| NPU | Host | 单次P50 us | 单次P95 us | 连续重放均摊P50 us |
| --- | --- | --- | --- | --- |
| 0 | node04 | 213.194 | 234.100 | 164.562 |
| 1 | node03 | 209.009 | 230.918 | 163.269 |
| 2 | node05 | 265.743 | 298.691 | 227.223 |
| 3 | node07 | 210.800 | 267.450 | 162.805 |

| 模式 | 每轮最慢卡设备P50/P95 us | 共同窗口P50/P95 us | 四卡加权M READ/s | 有效KV GB/s |
| --- | --- | --- | --- | --- |
| single | 267.471/299.279 | 421.408/472.506 | 62.474043 | 40.982972 |
| sustained | 227.223/229.847 | 227.746/230.417 | 115.008746 | 75.445737 |

计时包含submit、wait、finish。single为40轮每轮1次调用；sustained为24轮、每轮每卡256次调用，其P95为批次均摊值。吞吐采用同轮最早host_start到最晚host_end，排除barrier等待、包含host提交和完成通知开销；使用总READ/共同窗口总时长，不相加各卡独立峰值。GB/s为十进制有效KV payload，不是协议线速或物理DRAM总带宽。

每卡每次实际6554 READ、419 CQE、4,299,424 B；四卡每轮26,216 READ、17,197,696 B。原始16jetty SQ/CQ均重算匹配，error/pending=0且producer=retired。每卡回读miss字节和完整ready路由通过。固定membership强制每次重放保持95%命中，不利用前一轮回填提高命中率；这是合成单算子测试，不是全网TPOT。

上一轮八卡持续批次为79.442307 GB/s、121.101078 M READ/s，最慢卡均摊P50为432.221 us；本轮四卡75.445737 GB/s、115.008746 M READ/s，均摊P50为227.223 us。总吞吐约为前者94.97%，最慢卡均摊延迟下降47.43%。两轮NPU集合、Host到卡映射也不同，不将差异唯一归因于Host两卡共享。两轮均有25%本机回环payload；本轮共同窗口的跨机部分约56.584303 GB/s、86.256559 M READ/s。

本轮没有使用NPU4–7，没有复位。四个自有Host池和四个测试进程已停止。原始目录：`/home/bob/kvio-gather-fourcard-hit95-rte4o8sn`。脚本重跑必须使用新目录，避免已有barrier文件；需要现有canonical native库、binding、CANN环境及四台Host的SSH/共享目录。`run.py`确认NPU0–3空闲、启动池、执行测试并在finally停止池；`summarize.py`仅CPU汇总。
