# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Render measured decode profiling and architecture evidence; no model execution."""

import argparse
import collections
import json
import statistics
from pathlib import Path


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"] + [
        "| " + " | ".join(str(value) for value in row) + " |" for row in rows
    ]


def main():
    # Report wall intervals, overlapped kernel sums, and unprofiled TPOT separately.
    parser = argparse.ArgumentParser()
    parser.add_argument("analysis", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    analysis = json.loads(options.analysis.read_text())
    summary = json.loads(options.summary.read_text())
    main_layers = summary.get("main_layers", 78)
    attention_count = main_layers + 3
    moe_count = main_layers - 3 + 3
    bs = summary["local_bs"]
    global_bs = summary["global_bs"]
    mean = analysis["mean"]
    options.output.mkdir(parents=True, exist_ok=True)
    covered = mean["maintain_overlap_ms"] / mean["maintain_union_ms"] if mean["maintain_union_ms"] else 0
    lines = [
        f"# 64K BS{bs} 卸载整网与 profiling 分析",
        "",
        f"GLM-5.2-w4a4c8-mxfp4，8 张 Ascend 950DT，TP1/DP8/EP8，每卡 {bs} 请求，共 {global_bs} 请求；"
        f"C8、MTP3，{main_layers} 个主层，主模型 Graph、draft eager，真实保存 64K KV，512 输出 token。",
        "",
        "## 未采样性能",
        "",
    ]
    lines += table(
        ["指标", "本轮结果"],
        [
            ["三轮 TPOT（ms/token）", ", ".join(f"{value:.3f}" for value in summary["round_tpot_ms"])],
            ["平均 TPOT（ms/token）", f"{summary['tpot_ms']:.3f}"],
            ["8 卡 aggregate TPS（token/s）", f"{summary['aggregate_tps']:.1f}"],
            ["MTP 接收率", f"{100 * summary['mtp_acceptance']:.3f}%"],
            ["平均每步输出 token / request", f"{summary['tokens_per_step']:.6f}"],
            ["Graph bucket（input tokens）", summary["graph_audit"]["graph_tokens"]],
        ],
    )
    lines += [
        "",
        f"TPS 为 {global_bs} 个请求的稳定输出速率之和；warmup 和 profiling 轮不参与 TPOT/TPS。",
        "",
        "## Profiling 时钟与覆盖范围",
        "",
    ]
    lines += table(
        ["指标", "本轮（ms/step）"],
        [
            [key, f"{mean[key]:.3f}"]
            for key in [
                "service_ms",
                "busy_union_ms",
                "main_busy_union_ms",
                "idle_ms",
                "kernel_sum_ms",
                "total_cost_ms",
                "maintain_union_ms",
                "maintain_overlap_ms",
                "maintain_uncovered_ms",
            ]
        ],
    )
    lines += [
        "",
        f"捕获 {analysis['complete_steps']} 个完整 rejection-to-rejection 迭代，每个覆盖主模型和 MTP draft。"
        "设备区间按所有 stream 合并；异步任务跨步尾部也计入。"
        "采样 step 时间包含 profiling 扰动，不能直接代替未采样 TPOT。",
        "",
        "## 算子耗时",
        "",
    ]
    lines += table(
        ["算子", "calls/step", "平均 us/call", "累计 ms/step", "wait ms/step"],
        [
            [
                row["op"],
                f"{row['calls_per_step']:.1f}",
                f"{row['mean_us']:.2f}",
                f"{row['sum_ms_per_step']:.3f}",
                f"{row['wait_ms_per_step']:.3f}",
            ]
            for row in analysis["top_ops"][:20]
        ],
    )
    lines += [
        "",
        "## 功能分类：四种时间口径",
        "",
        "Wall span 是该类首个至最后一个 kernel 的跨度，跨越多个层，不是可相加的串行成本。",
        "",
    ]
    lines += table(
        ["功能", "wall span ms", "busy union ms", "kernel sum ms", "duration+wait ms"],
        [
            [
                label,
                f"{row['wall_span_ms']:.3f}",
                f"{row['busy_union_ms']:.3f}",
                f"{row['kernel_sum_ms']:.3f}",
                f"{row['total_cost_ms']:.3f}",
            ]
            for label, row in analysis["categories"].items()
        ],
    )
    lines += [
        "",
        "## Maintain 与传输重叠",
        "",
        f"Maintain 与非 Maintain 设备活动重叠比例为 {100 * covered:.2f}%；"
        f"未覆盖区间为 {mean['maintain_uncovered_ms']:.3f} ms/step。"
        "未覆盖区间不等于 SFA 因 Maintain 等待的时间，还需要事件依赖证据。"
        "SFA 内部 Host 加载与矩阵计算在同一个 kernel 内，当前 trace 无法单独分离其 SDMA 时长。",
        "",
        "## 设备空隙与证据",
        "",
        f"设备空闲占比 {100 * mean['idle_ratio']:.2f}%；主要空隙统计与前后任务如下。"
        "Host/同步重叠只能提示可能原因，不能确定因果。",
        "",
    ]
    lines += table(
        ["step", "gap us", "before（stream, core）", "after（stream, core）", "可能原因"],
        [
            [
                row["step"],
                f"{row['gap_us']:.2f}",
                f"{row['before']['name']} ({row['before']['stream']}, {row['before']['core']})",
                f"{row['after']['name']} ({row['after']['stream']}, {row['after']['core']})",
                row.get("attribution", "insufficient_evidence"),
            ]
            for row in analysis["bubbles"][:5]
        ],
    )
    lines += [
        "",
        "### 五项判断",
        "",
        f"1. 全设备空隙：平均 {mean['idle_ms']:.3f} ms/step，{100 * mean['idle_ratio']:.2f}%。",
        f"2. 范围：稳定 BS{bs} Decode/MTP，已排除捕获首尾不完整步骤。",
        f"3. 分布：内部空隙 {mean['internal_gap_ms']:.3f} ms/step，"
        f"prelaunch {mean['prelaunch_gap_ms']:.3f}、tail {mean['tail_gap_ms']:.3f} ms/step。",
        "4. Host 风险：参见同步标记和相邻 kernel；无 stacks，无法确定 Python 调用归因。",
        "5. 因果证据：可定位发生位置；仍不足以证明空隙由 Lookup、Maintain 或 Host 搬运引起。",
        "",
        "## 后续优化判断",
        "",
        "按本轮实际耗时排名决定优先级：先检查注意力功能组与 EP dispatch/combine，再检查"
        " Lookup/plan 与流间依赖。仅有已曝光的等待或串行 kernel 才能计为明确优化收益。"
        "若接收率与历史不一致，先分离每步耗时变化与输出 token 数变化。",
        "",
        "## 数据与限制",
        "",
        f"CSV：`{analysis['csv']}`。",
        "",
        *["- " + value for value in analysis["limitations"]],
        "",
        "通信内容来自 EP dispatch/combine 算子。它们包含路由、传输及核内等待；不能当作纯网络时间。"
        "没有独立采集每层 miss 数，不能仅凭 kernel 时间断定 miss 率变化。",
        "",
    ]
    (options.output / "profiling_analysis.md").write_text("\n".join(lines))
    architecture = [
        f"# GLM-5.2 BS{bs} Decode 架构与时间证据",
        "",
        "## 1. 配置上下文",
        "",
        f"TP1/DP8/EP8、BS{bs}/card、C8、MTP3、64K，主模型 Graph、draft eager。",
        "",
        "## 2. 模型架构判断",
        "",
        "本模型使用 sparse MLA，没有普通 FIA 标记，以 SFA kernel 为 attention 边界。",
        "",
    ]
    counts = analysis["steps"][0]["op_counts"]
    architecture += table(
        ["证据", "数值", "含义"],
        [
            [
                "模型 config",
                f"{main_layers} main + 1 draft layer",
                f"主模型 3 Dense + {main_layers - 3} MoE，draft 重复执行 3 次",
            ],
            [
                "attention kernel/step",
                analysis["steps"][0]["attention_count"],
                f"预期 {main_layers} + 3 = {attention_count}",
            ],
            ["MoeGatingTopK/step", counts.get("MoeGatingTopK", 0), f"预期 {main_layers - 3} + 3 = {moe_count}"],
            [
                "EP dispatch / combine",
                f"{counts.get('MoeDistributeDispatchV2', 0)} / {counts.get('MoeDistributeCombineV2', 0)}",
                "对应 MoE 执行",
            ],
        ],
    )
    architecture += ["", "## 3. 完整迭代边界", ""]
    architecture += table(
        ["step", "start us", "end us", "wall ms", "attention count"],
        [
            [
                row["step"],
                f"{row['start_us']:.2f}",
                f"{row['end_us']:.2f}",
                f"{row['service_ms']:.3f}",
                row["attention_count"],
            ]
            for row in analysis["steps"]
        ],
    )
    architecture += [
        "",
        "## 4. 层类型",
        "",
        "Dense 使用普通 FFN；MoE 使用 gating、EP dispatch、专家 GMM、EP combine。"
        "Draft 也属于 MoE，当前没有单独的 Python 层标签，以算子序列区分 Dense/MoE。",
        "",
        "## 5. 算子计数交叉核对",
        "",
    ]
    architecture += table(
        ["类型", "预期 / step", "观测 / step"],
        [
            ["Attention", attention_count, analysis["steps"][0]["attention_count"]],
            ["MoeGatingTopK", moe_count, counts.get("MoeGatingTopK", 0)],
            ["MoeDistributeDispatchV2", moe_count, counts.get("MoeDistributeDispatchV2", 0)],
            ["MoeDistributeCombineV2", moe_count, counts.get("MoeDistributeCombineV2", 0)],
            ["GroupedMatmul", moe_count, counts.get("GroupedMatmul", 0)],
        ],
    )
    architecture += [
        "",
        "## 6. 每种层的内部结构",
        "",
        "下列窗口从当前 attention 开始，到下一 attention 前结束；包括下一层 prolog，"
        "是主计算流上主模型层的 timeline 代理边界，不是精确 Python forward 边界；draft 不在这些层窗口中。",
        "",
    ]
    for label, sequence in analysis["layer_sequences"].items():
        architecture += [f"### {label}", "", "```text"]
        architecture += [f"├─ {row['op']}: {row['duration']:.2f} us, stream {row['stream']}" for row in sequence]
        architecture += ["```", ""]
        groups = [row for row in analysis["layer_windows"] if row["type"] == label]
        roles = sorted({key for row in groups for key in row["roles_ms"]})
        architecture += table(
            ["功能", "平均 kernel sum ms/layer window"],
            [[key, f"{statistics.mean(row['roles_ms'].get(key, 0) for row in groups):.4f}"] for key in roles],
        )
        architecture += [""]
    architecture += [
        "## 7. Decode 主导成本",
        "",
        "本次仅 Decode，真实 KV 从已保存快照恢复，无 prefill 计算对照。主要成本如下。",
        "",
    ]
    architecture += table(
        ["算子", "ms/step"], [[row["op"], f"{row['sum_ms_per_step']:.3f}"] for row in analysis["top_ops"][:8]]
    )
    architecture += [
        "",
        "## 8. 多流流水线",
        "",
        f"主计算流为 {analysis['steps'][0]['main_stream']}；Maintain 在辅流 AI_CPU 执行。"
        f"其重叠比例 {100 * covered:.2f}%。内部 Host 加载无法按独立 stream 区分。",
        "",
        "```text",
        "主流: Prolog → Indexer/Lookup → SFA(Host load + attention) → Projection → EP/MoE",
        "辅流:                    └───── Maintain metadata ─────┘",
        "```",
        "",
        "## 9. 层间变化",
        "",
    ]
    by_type = collections.defaultdict(list)
    for row in analysis["layer_windows"]:
        by_type[row["type"]].append(row["wall_ms"])
    architecture += table(
        ["层类型", "窗口数量", "mean ms", "min ms", "max ms"],
        [
            [label, len(values), f"{statistics.mean(values):.3f}", f"{min(values):.3f}", f"{max(values):.3f}"]
            for label, values in by_type.items()
        ],
    )
    architecture += [
        "",
        "## 10. 架构总览",
        "",
        "```text",
        f"{main_layers} main layers = 3 Dense + {main_layers - 3} MoE",
        "MTP3 = 3 executions of one draft MoE layer",
        f"One steady step = {attention_count} sparse attention executions + {moe_count} MoE executions",
        f"{global_bs} requests in 8 DP ranks; this device trace is DP0 only.",
        "```",
        "",
        "其余 15 rank 的数值与 batch 通过客户端和 C8 恢复检查；未采集其设备 trace，"
        "不能从 DP0 推断跨 rank 最慢设备的全部等待来源。",
        "",
    ]
    (options.output / f"model_architecture_report_bs{bs}.md").write_text("\n".join(architecture))
    print(options.output)


if __name__ == "__main__":
    main()
