> Historical design note: the local-copy KVIO mock and its configuration were removed. Current native URMA requires eager TP1 with prefetch disabled; see `csrc/kvio_urma/README.md`.

# KVIO 预取 Decode 多流分析报告

## 1. 分析范围

- 模型/阶段：GLM-5.2 DSA decode，包括 MTP verify/draft 行；PP/PCP/DCP=1。
  TP1/2/4/8 的模型、MTP、batch 与预取组合以各节已验证范围为准。
- 执行模式：eager 与 `npugraph_ex` / FULL aclgraph，使用显式 NPU stream/event。
- 分析对象：hidden-state 预测、IndexShare 跨层预取与 KVIO Gather 的接入。
- 整网位置：既有输入/Embedding → 各层主计算与 Attention → LM Head/采样 → accepted-tail 提交。
  下文只展开本轮涉及的 Decode KV 子路径；Embedding、MLP/MoE、LM Head 保持既有实现。
- KVIO 数据面仍为接口 mock：冷段使用设备 mock 池或 TP 组共享 mapped-host segment，
  以具体组合为准；不据此证明真实 RDMA/URMA 性能。
- 代码入口：
  [Attention](../../../vllm_ascend/attention/sfa_kv_offload.py)、
  [manager](../../../vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py)、
  [prefetch](../../../vllm_ascend/distributed/kv_transfer/sparse_kv_offload/dsa_prefetch.py)、
  [Lookup](../../../vllm_ascend/distributed/kv_transfer/sparse_kv_offload/dsa_plan_backend.py)、
  [KVIO backend](../../../vllm_ascend/distributed/kv_transfer/sparse_kv_offload/native_storage.py)。
- API 依据：[官方 npugraph_ex 多流说明](https://github.com/Ascend/torchair/blob/master/docs/zh/npugraph_ex/advanced/multi_stream.md)。
  本轮不混用 GE 图内 stream API，不增加控核配置。

## 2. 目标优化点

- 在源 leader 主计算期间预测下一 leader 的历史 TopK；在目标层真正消费前取回部分 KV。
- 在源 leader Attention 后，提前为同组 follower 取回精确历史 KV。
- 预测有 miss 时，正式 Lookup 保留未解决 miss，leader demand Gather 补读后再执行 resident Attention。
- 预期缩短消费点等待；是否出现实际 overlap、是否抵消额外预测和事件开销，必须通过 profile 判断。
- 本轮不修改算子 ABI、Attention 数学实现、预测系数、多卡拓扑或在线 P/D 协议。

## 3. 整网模块清单

`l` 是当前源 leader，`t` 是其预测目标 leader。M3 按 demand/indexshare/hidden_state 复用，
所有实例共享一个 KVIO 描述符 workspace。

| module_id | module_name | module_type | inputs | outputs | side_effect | resource_hint |
| --- | --- | --- | --- | --- | --- | --- |
| M0 | 正式 Q/KV 与 Indexer | compute/state | 当前层 hidden states、位置、缓存 | Q、正式 TopK、当前 KV | 写当前主 KV/Indexer 缓存 | Cube、Vector、HBM |
| M1 | 下一 leader 预测与预留 | compute/state | 源层 hidden states、目标历史 Indexer | 预测 TopK、prediction plan | 预留目标 resident slots | Cube、Vector、HBM |
| M2 | 正式 Lookup 与预测协调 | state | 正式 TopK、请求身份、预测状态 | membership、leader membership、页表 | 更新 Lookup 状态 | Vector、HBM |
| M3 | KVIO Gather | transfer/state | TopK、membership、页表、远端段 | 私有 ready plan、热缓存 KV | GET、错误锁存、设备计数 | mock 为 Vector/HBM 搬运 |
| M4 | Resident Attention | compute | Q、ready plan、热缓存 KV | Attention 输出 | 完成后开放 follower/预测传输窗口 | Cube、Vector、HBM |
| M5 | 步骤收尾与请求池复用 | state/control | accepted 数、dirty tail、pending 状态 | 已提交 KV、可复用 pool | 写回、错误检查、drain/reset | Vector、HBM、边界同步 |

## 4. 整网模块依赖清单

| from | to | dependency_type | reason |
| --- | --- | --- | --- |
| 源层输入 | M0、M1 | data | 共同输入；M0 与 M1 之间没有直接数据边 |
| M0 | M2 | data | 正式 TopK 决定本次真正使用的 token |
| M1 | M3 hidden_state | data/event | `prediction.plan_ready` 后才允许读预测描述符输入 |
| M4(l) | M3 indexshare | event | leader 输出及前组读者完成后，才能复用 follower ready/cache |
| M3 indexshare | M3 hidden_state | event | `after_event` 规定两类传输的提交顺序 |
| M3 hidden_state | M2(t) | state/event | `payload_ready` 后才能协调、消费预测槽位 |
| M2 | M3 demand | data | 仅补齐正式计划仍为 miss 的 KV |
| M3 demand | M4 leader | state/event | GET/完成已结束，才能读 ready 与热缓存 |
| M3 indexshare | M4 follower | state/event | follower `consume` 等待自己的 done event |
| M4 与既有采样路径 | M5 | data/event | 使用最终 accepted 数，且所有 reader 必须结束 |
| M5 | 下一步骤 M2 | state/event | pool 重分配前 drain 预取、完成必要 reset/写回等待 |

## 5. 整网模块 DAG

实线标注 `data/state`，虚线标注 `event`；未展开的既有层后计算保持原依赖。

```mermaid
flowchart LR
    X["源层输入 / 既有上游"]
    A["M0(l) 正式 Q/KV / Indexer"]
    L["M2(l) 正式 Lookup"]
    G["M3 demand(l)"]
    S["M4(l) Resident Attention"]
    N["既有层后计算与后续层"]
    P["M1 目标 t 预测 / 预留"]
    F["M3 indexshare(l) 所有 follower"]
    H["M3 hidden_state(t)"]
    T["M0(t) 正式 Q/KV / Indexer"]
    R["M2(t) 协调预测与正式 Lookup"]
    D["M3 demand(t) 补读 miss"]
    V["M4(t) Resident Attention"]
    O["既有剩余层 / LM Head / 采样"]
    C["M5 accepted-tail / 复用边界"]
    X -->|data| A
    X -->|data| P
    A -->|data| L
    L -->|data| G
    G -.->|event: caller join| S
    S -->|data| N
    S -.->|event: leader complete| F
    F -.->|event: after_event| H
    P -.->|event: plan_ready| H
    F -.->|event: follower consume| N
    N -->|data| T
    T -->|data| R
    H -.->|event: payload_ready| R
    R -->|data| D
    D -.->|event: caller join| V
    V -->|data| O
    O -->|data| C
```

M3 的三类实例在同一 `kvio_stream` 内 FIFO 串行。图中没有宣称三类 GET 彼此并行。

## 6. 模块级并行性结论

### 6.1 主串行链

正式 Q/KV/Indexer → 正式 Lookup/协调 → demand Gather → resident Attention → 既有层后计算。
正式结果不能跳过 demand 补读直接消费预测结果。

### 6.2 可并行模块组

- 组 A：M1 预测可与源层及中间层主计算并行，至目标层 Indexer 写缓存前通过 `keys_read` 汇合。
- 组 B：M3 follower/预测搬运可与其后不读取这些目标缓存的主计算并行，至实际消费者汇合。

### 6.3 待验证模块组

- mock GET 与预测 Indexer 会使用 HBM/计算资源；当前 profile 尚未证明资源争用是性能变化的根因。
- FULL Graph fork/join、多个请求、MTP 行与重复 replay 已有功能证据；稳定净收益仍待重复测量及关键路径分析。

### 6.4 建议流分组

- `main`：正式层计算、Lookup/协调、resident Attention、步骤收尾。
- `hidden.stream`：预测 Q/Indexer、预测 Lookup。
- `indexshare.stream`：follower 提交及完成事件。
- `hidden.transfer_stream`：预测传输提交、`payload_ready` 发布。
- `manager.kvio_stream`：唯一的描述符 plan → GET → wait/finalize 执行流。

## 7. 模块拆解结论

- 三类 Gather 共享可写描述符，必须串行；private ready 仅解决各消费者输出的保存期限。
- 预测计算与主计算、提前 GET 与后续计算具有并行窗口；窗口大小和资源收益尚待实测。
- leader 使用正式协调后的 membership 补读；follower 使用已经完成的私有 ready，避免重复 Gather。
- 优先验收一组 leader/follower 和一个预测目标，再覆盖 FULL Graph、多请求与 pool 复用。

## 8. 每个模块的算子级拆解

### 8.1 M0 正式 Q/KV 与 Indexer

#### 算子清单

| op_id | op_name | op_type | inputs | outputs | side_effect | resource_hint |
| --- | --- | --- | --- | --- | --- | --- |
| A0 | Native / Prolog Q/KV 预处理 | compute | hidden states、权重、位置 | Q、当前 KV | 可能融合 cache write | Cube、Vector |
| A1 | 当前 KV/Indexer cache write | state | 当前 KV/Indexer key | 更新后的缓存 | 写本层缓存 | HBM |
| A2 | 正式 Indexer TopK | compute | Q、历史 Indexer | 正式 TopK | 既有共享索引状态 | Cube、Vector |

#### 算子依赖清单

| from | to | dependency_type | reason |
| --- | --- | --- | --- |
| 预测 `keys_read` | A1 | event | 目标层写 Indexer 前等待预测读者 |
| A0 | A1 | data | 当前 KV/key 来源 |
| A1 | A2 | state | 正式 TopK 可读本步骤新写的 key |

#### 算子 DAG

```mermaid
flowchart LR
    K["预测 keys_read"] -.->|event| W["A1 cache write"]
    Q["A0 Q/KV preprocess"] -->|data| W
    W -->|state| I["A2 正式 TopK"]
```

#### 算子并行性结论

- 模块内主串行链：既有预处理 → cache write → 正式 TopK；融合路径不强行拆分。
- 模块内可并行算子组：本轮未新增。
- 模块内待验证算子组：预测读者与正式写者的等待是否形成拖尾。
- 模块内建议流分组：保持 `main`，在 `before_layer` 等待 `keys_read`。

#### 模块内结论

保留既有计算编排；本轮只增加预测读缓存完成后的显式写保护。

### 8.2 M1 下一 leader 预测与预留

#### 算子清单

| op_id | op_name | op_type | inputs | outputs | side_effect | resource_hint |
| --- | --- | --- | --- | --- | --- | --- |
| P0h | 历史范围/anchor 整理 | compute | 请求长度、query 数 | history、MTP anchor | 排除本轮 query/draft | Vector |
| P0 | hidden 仿射预测 | compute | 源 hidden、alpha/beta | predicted hidden | 无 | Vector/HBM |
| P1 | Q projection / RMSNorm / Indexer | compute | predicted hidden、历史 key | candidates | 只读目标 Indexer | Cube、Vector |
| P2 | TopK 预算整理 | compute | candidates、预算 | prediction indices | 使用稳定 scratch | Vector |
| P3 | `dsa_lookup_prepare_plan` predict | state | prediction indices、请求状态 | prediction plan | 预留槽位，不替代正式 Lookup | Vector/HBM |

#### 算子依赖清单

| from | to | dependency_type | reason |
| --- | --- | --- | --- |
| main 源输入 ready | P0 | event | 预测流先等待输入生产者 |
| P0h | P1 | data | Indexer 仅搜索本轮 query/draft 之前的历史 |
| P0 | P1 | data | 预测 Q/Indexer 使用预测 hidden |
| P1 | P2 | data | 整理预算内候选，MTP 仅预测保证有效的 anchor 行 |
| P2 | P3 | data | Lookup 预留最终 resident slots |

#### 算子 DAG

```mermaid
flowchart LR
    E["main input ready"] -.->|event| P0["P0 affine"]
    E -.->|event| B["P0h history / anchor"]
    B -->|data| P1["P1 predicted Q / TopK"]
    P0 -->|data| P1["P1 predicted Q / TopK"]
    P1 -->|data| P2["P2 budget"]
    P2 -->|data| P3["P3 prediction Lookup"]
    P1 -.->|event| K["keys_read"]
    P3 -.->|event| R["plan_ready"]
```

#### 算子并行性结论

- 模块内主串行链：P0 → P1 → P2 → P3。
- 模块内可并行算子组：本轮不把预测内部再拆到额外流。
- 模块内待验证算子组：P1 对主路径 Cube/Vector 的资源影响。
- 模块内建议流分组：`hidden.stream`；`keys_read` 与 `plan_ready` 分别发布不同依赖。

#### 模块内结论

预测仅处理可承诺的历史范围，不包含本次尚未接受的 query/draft KV；正式 Lookup 仍处理全部行。

### 8.3 M2 正式 Lookup 与预测协调

#### 算子清单

| op_id | op_name | op_type | inputs | outputs | side_effect | resource_hint |
| --- | --- | --- | --- | --- | --- | --- |
| L0 | Lookup 状态等待 | control | maintain/payload events | 可读写的状态 | 消费对应 generation event | stream event |
| L1 | 正式 prepare/reconcile | state | 正式 TopK、反向表/空闲表 | shared plan、leader membership | 更新 resident 状态 | Vector/HBM |
| L2 | token-row 元数据视图 | metadata | packed plan | prefix、页表、有效长度 | 无 | host shape/view |

#### 算子依赖清单

| from | to | dependency_type | reason |
| --- | --- | --- | --- |
| L0 | L1 | event/state | 预测 payload/前次 maintain 可见后才协调槽位 |
| L1 | L2 | data | packed plan 提供正式 token-row 元数据 |

#### 算子 DAG

```mermaid
flowchart LR
    E["maintain_done / payload_ready"] -.->|event| L0["L0 state wait"]
    L0 -->|state| L1["L1 formal prepare / reconcile"]
    L1 -->|data| L2["L2 token-row plan views"]
```

#### 算子并行性结论

- 模块内主串行链：状态等待 → Lookup/协调 → 元数据视图。
- 模块内可并行算子组：无；共享反向表和 free-list 不允许并发更新。
- 模块内待验证算子组：跨 capture-generation 的等待/reset 边界。
- 模块内建议流分组：正式调用在 `main`；预测调用在 `hidden.stream`，沿用状态事件协议。

#### 模块内结论

命中的预测槽位在协调后可直接成为 ready；剩余 miss 必须进入 demand Gather。

### 8.4 M3 KVIO Gather

#### 算子清单

| op_id | op_name | op_type | inputs | outputs | side_effect | resource_hint |
| --- | --- | --- | --- | --- | --- | --- |
| G0 | 描述符 plan | state | membership、TopK、页表 | dense 描述符、private ready | 复用共享 workspace | Vector/HBM |
| G1 | 提交错误锁存 | state | plan error、context latch | sticky status | 禁止失败后的 GET | Vector |
| G2 | mock GET / 完成 | transfer | 描述符、MR、远端段 | 热缓存 payload | 写目标 resident KV | Vector/HBM |
| G3 | finalize | state | status、io_nums、private ready | 可消费 plan | sticky error、目的分类计数 | Vector |

#### 算子依赖清单

| from | to | dependency_type | reason |
| --- | --- | --- | --- |
| caller input event | G0 | event | `kvio_stream.wait_event(caller.record_event())` |
| G0 | G1 | state | 先发布描述符/plan error |
| G1 | G2 | state | poisoned context 不执行后续搬运 |
| G2 | G3 | state | payload 完成后发布最终 ready/status |
| G3 | caller 后续任务 | event | `finally` 中 caller 等待 KVIO 完成事件 |

#### 算子 DAG

```mermaid
flowchart LR
    C["caller record"] -.->|event| G0["G0 plan"]
    G0 -->|state| G1["G1 latch"]
    G1 -->|state| G2["G2 GET / complete"]
    G2 -->|state| G3["G3 finalize"]
    G3 -.->|event: finally handoff| J["caller wait"]
```

#### 算子并行性结论

- 模块内主串行链：G0 → G1 → G2 → G3；不同 Gather 同样串行。
- 模块内可并行算子组：无；只允许与模块外、不消费目标缓存的主计算并行。
- 模块内待验证算子组：mock 数据面与计算争用、真实数据面替换后的时延分布。
- 模块内建议流分组：全部在唯一 `manager.kvio_stream`。

#### 模块内结论

`consumer_plan` 必须为独立、连续、同设备 `int16[rows,1,2096]`，禁止与 membership 共享 storage。
purpose 为 `demand`、`hidden_state`、`indexshare`，只选择现有 finalize 的计数输出；不增加并行 workspace。

### 8.5 M4 Resident Attention

#### 算子清单

| op_id | op_name | op_type | inputs | outputs | side_effect | resource_hint |
| --- | --- | --- | --- | --- | --- | --- |
| S0 | `resident_plan_inputs` | compute | private ready、pool table | resident indices/页表 | 无 | Vector |
| S1 | 原生 Sparse Attention | compute | Q、热缓存、resident metadata | Attention 输出 | 无 | Cube、Vector、HBM |
| S2 | KVIO output guard | compute | 输出、sticky error | 输出或有限零值 | 错误最终由 host boundary 拒绝 | Vector |
| S3 | follower/预测传输提交 | control | leader complete、prediction plan | done/payload events | 生成后续跨流依赖 | host/event |

#### 算子依赖清单

| from | to | dependency_type | reason |
| --- | --- | --- | --- |
| Gather done | S0 | event/state | ready 和热缓存均完成 |
| S0 | S1 | data | SFA 使用驻留槽位和页表 |
| S1 | S2 | data | guard 清除失败时可能出现的 NaN |
| S2 | S3 | event | leader reader 完成后开放后续传输与 ready 复用 |

#### 算子 DAG

```mermaid
flowchart LR
    R["consumer wait: demand / follower"] -.->|event| S0["S0 resident metadata"]
    S0 -->|data| S1["S1 native SFA"]
    S1 -->|data| S2["S2 guard"]
    S2 -.->|event| S3["S3 submit followers / prediction"]
```

#### 算子并行性结论

- 模块内主串行链：ready 等待 → resident metadata → SFA → guard。
- 模块内可并行算子组：无；本轮不拆分原生 Attention。
- 模块内待验证算子组：后续预取能否覆盖 O projection/MLP/下一层计算窗口。
- 模块内建议流分组：消费者在 `main`，S3 仅提交到对应预取控制流。

#### 模块内结论

leader 补读后才消费；follower 直接消费其 private ready。缺失 follower pending 时显式失败，避免读取未完成数据。

### 8.6 M5 步骤收尾与请求池复用

#### 算子清单

| op_id | op_name | op_type | inputs | outputs | side_effect | resource_hint |
| --- | --- | --- | --- | --- | --- | --- |
| C0 | step 错误边界 | control | sticky status | 允许提交或 engine error | 错误不自动清除 | host 边界同步 |
| C1 | accepted-tail commit | state | accepted 数、dirty/valid 标记 | 已确认 KV 页 | 更新远端段与 dirty 状态 | Vector/HBM |
| C2 | pending drain / pool reset | control/state | pending、pool owner、writeback event | 可复用 pool | 等待预取、必要时 reset | stream/event |

#### 算子依赖清单

| from | to | dependency_type | reason |
| --- | --- | --- | --- |
| 已完成前向/采样 | C0、C1 | data/event | accepted 边界必须真实有效 |
| C0 | C1 | state | poisoned forward 不发布 accepted KV |
| 预取控制流 | C2 | event | drain 传递等待 Gather 的 finally handoff |
| C1 | C2 | state/event | owner 改变前满足 tail writeback 等待条件 |

#### 算子 DAG

```mermaid
flowchart LR
    C0["C0 check step"] -->|state| C1["C1 accepted-tail commit"]
    C1 -.->|event: writeback_done if needed| C2["C2 pool reuse / reset"]
    P["pending prefetch streams"] -.->|event: drain| C2
```

#### 算子并行性结论

- 模块内主串行链：错误检查 → accepted commit；有复用条件时再等待写回/drain。
- 模块内可并行算子组：本轮未新增。
- 模块内待验证算子组：中断前向、取消请求、capture 放弃后的复用边界。
- 模块内建议流分组：保持既有步骤边界；不能以 Python `pending.clear()` 替代设备等待。

#### 模块内结论

图内事件和 allocator 生命周期解决不同问题；异常退出仍需完成传输汇合，再允许 owner 重分配。

## 9. 实施记录

### 9.1 方案选择

- 主 API：`torch_npu.npu.Stream/stream`、`record_event/wait_event/wait_stream`、`record_stream`。
- 开关：`transfer_backend="kvio"`、`kvio_mock=true`、`use_gather_sfa`、
  `prefetch_indexshare_kv`、`enable_prefetch_with_hidden_states` 与 `prefetch_top_k`。
- 回退：关闭预取时保留原 KVIO demand Gather；MemFabric 路径保留原自定义 Gather 调用。
- 关键同步：caller → KVIO → caller 的双向事件；follower done、keys_read、plan_ready、payload_ready 分别承担不同依赖。
- 本轮使能 KV 预取，不增加控核或 stream limit。

### 9.2 关键改动

| 状态 | 内容 | 文件 |
| --- | --- | --- |
| 已实现 | caller-private ready、三类设备计数，额外计数常驻内存 32 B | `native_storage.py` |
| 已实现 | KVIO 分支初始化两类预取；统一串行 Gather，finally 回传完成事件 | `sparse_kv_offload_manager.py` |
| 已实现 | 预取分支经 manager 提交，保留独立输出与既有事件 | `dsa_prefetch.py` |
| 已实现 | leader demand 补读、follower 直接消费已完成私有 ready | `sfa_kv_offload.py` |

### 9.3 当前实现结论

- 时间线已观察到完整 KVIO 管线及 copy 与所选不同流计算 kernel 重叠，详见第 11.4 节；尚未证明主路径等待改善。
- 同一个 Gather 内部、不同目的的共享描述符提交均不并行。
- manager 输入与显式 private 输出向 KVIO 流 `record_stream`；预取侧继续记录其计算/控制流使用。
  注册 MR、remote pool、描述符及默认 ready 是 worker 常驻对象。
- 主机提交由现有单个模型执行线程驱动；本轮没有提供多主机线程并发提交的互斥协议。

## 10. 调试记录

### 10.1 依赖 / 同步问题

- 已静态核对：Gather 的 `finally` 在 backend 提交异常时也发布回 caller 的事件。
- indexshare/hidden transfer 的完成事件位于该等待之后，故其 drain 能传递等待 KVIO work。
- Capture finalizer 将预取流汇回捕获主流；跨 generation 的状态沿用 Lookup 的事件/reset 协议。

### 10.2 精度 / 功能问题

- private ready 不得别名 shared membership；不同目的不能覆写其他未消费输出。
- 预测 miss 仍由正式 Lookup/demand Gather 处理；错误锁存在所有目的间共享。
- 与参考比较须使用相同 resident Attention 路径、checkpoint、请求顺序和 warmup 条件。

### 10.3 性能无收益问题

无 profile 的单轮观察中，dual eager 的平均 ITL 比关闭预取慢 9.4034%；FULL 下各预取配置的变化见第 11.3 节。
三类设备计数只能证明 work 执行，不能证明 overlap；这些单轮变化不构成稳定性能收益结论。

### 10.4 图模式 / runtime 限制

只采用 aclgraph 显式流方式；不在 replay 热路径读回 `io_nums` 或按 host 数值分支。
统计在捕获外合并读取；稳定输出 buffer 地址与动态设备有效数保持分离。

### 10.5 当前调试结论

- Backend CPU 回归已覆盖独立输出、双行、共享 workspace、三类计数、全命中、边界拒绝与 sticky error。
- 834 项组合 CPU 回归、10 项设备用例已通过。真实模型的 hidden/indexshare/dual 六种 eager/FULL 配置均已严格匹配。
- hidden eager/FULL 在 KV 仍加载时断开 HTTP 后，都完成资源释放并继续健康服务。
- Profile 已确认 eager dual 增加 128 次相关管线调用，并观察到跨流 copy/计算重叠；尚不能完整归因墙钟变化。
- 下一步：重复无 profiler 测量并分析关键路径；默认保持预取关闭。

## 11. 验收结果

### 11.1 功能验收

2026-11-08 在 GLM-5.2 W4A8C8 reduced checkpoint 上通过：8 个 main layer；FULL/MTP3
额外使用原始 checkpoint 的真实 MTP 权重，将 layer 78 改名为 8，tensor payload 不变。
P/D 为独立进程与独立 NPU，每个 role 一张卡，TP/PP/CP1；P eager，D 按表运行。
这不是完整 78 层模型或原生 RDMA 验收。

每种配置使用同模式、同 checkpoint、同请求顺序的独立 resident golden。
四个请求的 prompt 分别为 2177、4095、4096、4225 token，每个输出 128 token，逐 token ID 严格匹配。
最后两个客户端存在实际 `running=1, waiting=1` 队列证据，设备 `max_num_seqs=1`。
本轮 `prefetch_top_k=256`。

| D 模式 | 预取 | 严格匹配 | hidden GET 描述符 | IndexShare GET 描述符 | native replay |
| --- | --- | --- | --- | --- | --- |
| eager / MTP0 | hidden | 4 × 128 | 1254 | 0 | 不适用 |
| eager / MTP0 | indexshare | 4 × 128 | 0 | 47774 | 不适用 |
| eager / MTP0 | dual | 4 × 128 | 998 | 47774 | 不适用 |
| FULL / MTP3 | hidden | 4 × 128 | 1248 | 0 | 已观察到 |
| FULL / MTP3 | indexshare | 4 × 128 | 0 | 148438 | 已观察到 |
| FULL / MTP3 | dual | 4 × 128 | 992 | 148438 | 已观察到 |

上述为设备 finalizer 的实际累计；hidden 两行包含正式比较之外的取消/恢复请求，不能据此比较 GET 节省率。
启用的 pipeline 均有真实 GET，关闭的 pipeline 为零；完成请求的发送/目标读回 component SHA256 全部匹配，
P/D 无 MemFabric 模块、无传输失败。FULL 真正产生 draft token，但接受数为 0，覆盖拒绝/回退而非接受数大于 0 的模型路径。

分层验证为 834 项 CPU 回归及 10 项 NPU 用例；设备用例覆盖 BF16/C8、rows 1/4、eager/Graph、
预测 hit/miss 协调、私有 ready、共享 workspace、原生 resident SFA 对照及取消后的 pool 复用。
本地证据归档为 `benchmarks/sparse_kv_offload/results/kvio_prefetch_20261108`，不随本次代码提交发布。
原始容器目录为 `/tmp/kvio-prefetch-20261108`。

### 11.2 同步验收

静态 review 与设备/模型功能验收均通过；三类描述符在同一 KVIO 流串行提交，caller-private ready
在各自消费者前等待完成。三个 FULL 预取配置均有原生 replay 证据。设备 case 的 rows 固定为 1/4，
replay 改变预测 token 的有效数及描述符数量，覆盖动态预测/有效描述符与重复 replay。

hidden eager/FULL 的独立 HTTP probe 分别在 D 已收 167936 / 251904 字节且 KV 组件未完成时断开。
两侧各记录一次取消、0 次失败、session 不变；随后分别完成 128-token 健康请求，13 / 15 对 component hash 匹配。
最终 D active requests/owned blocks 与 P active requests/sessions/progress/cancelled state 全部归零。
该恢复请求只证明生命周期与字节完整性，不计入四请求 golden 或性能结论。

前序 `test_dsa_kvio_mock_tail.py` 有独立 accepted-tail 边界证据；本轮预取模型实际接受数为 0，
不把旧用例作为本轮接受数大于 0 的新模型证据。多卡、设备 batching、完整模型和原生传输尚未覆盖。

### 11.3 性能验收

| 场景 | 预取关闭平均 ITL/ms | 预取开启平均 ITL/ms | 相对变化 | 配置 |
| --- | --- | --- | --- | --- |
| eager / MTP0 | 34.362792 | 37.594059 | +9.4034% | dual |
| FULL / MTP3 | 68.214820 | 68.965177 | +1.1000% | hidden |
| FULL / MTP3 | 68.214820 | 64.980492 | -4.7414% | indexshare |
| FULL / MTP3 | 68.214820 | 66.186778 | -2.9730% | dual |

这是无 profiler 的单轮四请求观察：Prometheus ITL `sum`/`count` 的前后增量，共 `4 × 127 = 508` 个间隔。
hidden FULL 由原始增量 `35.034309809983824 s / 508` 换算，不以包含取消/恢复的后续指标计算。
正值代表变慢；eager MTP0 与 FULL MTP3 不能跨模式比较。
没有重复轮次/置信区间，也没有真实 RDMA 数据面性能证据；不声明稳定收益或 eager 提升，默认关闭两类预取。

### 11.4 Profile 验收

三组独立侵入式采集均退出成功，每组四请求仍为 `4 × 128` golden 严格匹配。
仅采集 D 的首条 `2177 prompt × 128 output` 请求；其余三条仍做正式输出比较。
原始目录分别为 `/tmp/kvio-prefetch-20261108/off-eager-profile-r1`、
`/tmp/kvio-prefetch-20261108/dual-eager-profile-r1`、
`/tmp/kvio-prefetch-20261108/dual-full-profile-r1`，不纳入第 11.3 节的收益计时。

下表将 `_copy` 时间区间求并集，再与不同流上选定的 matmul/prolog 等计算 kernel 求交集。
比例的分母为 copy 时间并集，不是整网时间，也不是所有主路径工作。

| Profile | native task 条数 | copy 次数 | copy union/µs | 有交集的 copy 次数 | 交集 union/µs | 交集占 copy union |
| --- | --- | --- | --- | --- | --- | --- |
| off eager/MTP0 | 44814 | 1024 | 6748.746 | 0 | 0 | 0% |
| dual eager/MTP0 | 48270 | 1152 | 7592.363 | 255 | 2144.487 | 28.245% |
| dual FULL/MTP3 | 90554 | 1536 | 11194.464 | 113 | 367.827 | 3.286% |

off eager 的 copy 在 stream 41、主计算在 stream 47，但所选计算区间交集为 0，说明分流本身不等于 overlap。
FULL 的一个实测区间为 stream 11 `_copy [1958879.358,1958885.478] µs`，与 stream 13
`MatMulV2 [1958877.258,1958883.758] µs` 交集 4.4 µs。

进一步将完整 KVIO 管线的 Plan + Validate + Copy native interval 求并集，
再与同一 device、不同 stream 上的所选计算区间求交集；该指标包含算法/校验工作，不能称为纯传输 overlap。

| Profile | pipeline task 条数 | pipeline union/µs | 有交集的 pipeline task | 交集 union/µs | 交集占 pipeline union |
| --- | --- | --- | --- | --- | --- |
| off eager/MTP0 | 3072 | 1659545.200 | 0 | 0 | 0% |
| dual eager/MTP0 | 3456 | 1864712.691 | 638 | 54668.193 | 2.9317% |
| dual FULL/MTP3 | 4608 | 5550570.735 | 880 | 441805.756 | 7.9596% |

eager dual 增加 384 个 pipeline task（12.5%），pipeline 活动时间并集增加 205167.491 µs（12.36%）。
这同时证明实际并行窗口与额外设备工作；活动时间并集的增量不等于整网墙钟或关键路径增量。
原始分析分别保存在本地各 profile 目录的 `native-pipeline-overlap.json`。

eager off → dual 的 plan 调用数为 1024 → 1152，增加 12.5%；累计 plan 为
914.308 → 1026.967 ms，validate 为 738.488 → 830.153 ms，copy 为 6.749 → 7.592 ms。
单次 plan/validate median 几乎不变，已证实存在额外管线工作。
FULL/MTP3 的 plan 累计为 4426.315 ms、median 3495.670 µs；validate 为 1113.062 ms、median
724.275 µs；copy 为 11.194 ms、median 6.060 µs。FULL/MTP3 与 eager/MTP0 不做算子成本横比。

`_copy` 包含零 `io_nums` 调用，GET/PUT 也共用名称，不能按该 kernel 名归因单个 purpose 或有效 GET。
有效目的分类使用第 11.1 节的设备计数。各 kernel duration 总和不等于关键路径；本轮未证明主路径等待缩短，
也未证明 CPU bound 或带宽冲突的根因。已证明的范围是所选 kernel 的跨流区间重叠与额外工作数量。

本轮 NPU 验证进程已释放，最终设备状态保存在容器
`/tmp/kvio-prefetch-20261108/cleanup/npu-smi-final.txt`。

## 12. 最终结论

- 本轮切入点是目标 KV 消费前的独立预测与提前搬运窗口。
- 模块级依赖通过明确事件汇合；算子级 Gather 保持 plan → GET → completion 串行。
- 方案保留可关闭开关与 demand 补读，以正式 TopK 和 accepted 边界决定最终消费/提交。
- eager/FULL 的功能、字节完整性、请求队列和取消后继续服务已通过当前 TP1 reduced-model mock 验收。
- 默认保持预取关闭：eager 单轮变慢，FULL 的小幅变化尚无重复测量和 profile 归因，不能推广为稳定收益。
- Profile 证实完整 KVIO 管线及所选 copy/计算区间 overlap，同时 eager dual 增加设备工作；未证明主路径等待改善。
- 后续先完成重复对照及关键路径归因，再决定是否调节编排；完整模型、多卡和原生 RDMA 需独立验证。

## 13. 功能闭环补充：accepted-tail 描述符 PUT

本节补充后续功能闭环，前述预取性能数字保留为对应历史实现的观测，不能作为本次 PUT 的性能结果。
整网 M0–M4 的流分组与消费者私有 ready plan 不变，M5 改为以下有序提交：

```mermaid
flowchart LR
    S["前向与真实采样完成"] --> E["主流记录 event"]
    E --> P["KVIO 流：accepted-tail plan"]
    P --> T["GetPutBatch mock PUT"]
    T --> W["SendWait"]
    W --> V["全批次 generation 校验"]
    V --> C["成功才清 dirty / 更新 PUT 字节计数"]
    C --> J["finally event 汇合到主流"]
    J --> B["错误边界检查"]
    B --> O["样本发布 / tail_writeback_done / pool 复用"]
```

| 阶段 | 输入与输出 | 依赖与资源 |
| --- | --- | --- |
| plan | confirmed、真实 sampled IDs、dirty/valid/tag、host 页 → 稠密页描述符与 generation snapshot | KVIO 流；Vector；不预先拷贝远端 payload |
| GetPutBatch | local MR、hash 表、动态 io_nums → mock 远端池 | 与 GET 共用稳定 workspace，必须串行；HBM 搬运 |
| SendWait | 本次 PUT → 完成状态 | 同流等待后才校验、提交 |
| validate / commit | snapshot 与当前状态一致、sticky error 为零 → 清 dirty、成功字节数 | 独立校验 kernel 完成后才允许任何 dirty 发布 |
| handoff / check | finally event → 主流；错误 → engine failure | sampled tensor 记录 KVIO 流生命周期；失败不发布本轮样本 |

主串行链是 plan → PUT → Wait → validate → commit。GET 与 PUT 复用同一描述符空间，
不允许在不同流并发提交。中途 Python 异常也必须在 finally 传回事件，不能提前释放采样 tensor 或复用 pool。
MemFabric 保留既有直接提交和 TP 可见性等待路径；KVIO 不引入 MemFabric 初始化或地址映射。

算子内部 accepted 数、io_nums 和 generation 校验保留在设备端；整网输出边界仍执行既有 host 错误检查。
FULL 模型的 Attention 使用原生 Graph replay，步骤收尾由 manager 提交；另有独立设备用例验证同一 PUT Graph
在 replay 时更新采样/confirmed/请求顺序，无需重新捕获。本轮先验收功能，不声明图模式性能收益。

mock PUT opcode `0x45` 仅为本实现约定，远端段仍是设备内存模拟，不能据此宣称原生 URMA PUT 已验证。

### 13.1 功能验收结果

最终代码通过 911 项 CPU 回归、55 项 NPU 回归。设备验证包含 BF16/C8、多请求与不等宽输入、
换池复用、有效 sampled 宽度 0–4（含 bonus）、Wait 失败保留 dirty，以及相同 Graph 的动态 PUT replay。
真实注册路径的四维 cache 与紧凑三维 view 均有字节级 PUT→GET 回归。

真实模型使用各自新引擎的同模式 MemFabric resident 参考，完成以下严格对照：

| 场景 | 正式请求数 | 完整匹配 token | PUT 描述符 / 字节 |
| --- | --- | --- | --- |
| FULL/MTP3，自然提示词真实正接受 | 1 | 128 | 9 / 755712 |
| FULL/MTP3，设备 B2 | 2 | 256 | 18 / 1511424 |
| FULL/MTP3，设备 B4 | 4 | 512 | 36 / 3022848 |
| eager/MTP0，设备 B4 | 4 | 512 | 32 / 2686976 |

共 11 条正式请求、1408 个输出 token 完全一致；所有场景开启两类预取，purpose GET 计数均为正。
B2/B4 的同 rank、同 decode step 实际请求 ID 和 scheduled token 均有记录，区别于 HTTP 排队。
自然提示词在新参考和 KVIO 中各真实接受 1 个 draft token，CPU 采样前缀与运行时 metric 均一致；
设备用例的人工 sampled 宽度边界与模型的自然正接受分别记录，不混为同一证据。

所有 KVIO P/D 运行均无 MemFabric 模块加载，组件发送/读回 hash 一致，结束后请求资源归零。
本次结果只覆盖 TP1、真实八主层模型及 FULL 的真实 draft 层，传输保持 HBM/socket mock。
原生 RDMA、多 TP 和完整模型在线 P/D 仍待验收；本节没有新增性能采集，不改变第 11 节的历史性能结论。

## 14. TP2 eager 共享冷存储与整组提交

TP2 首批关闭预取和 MTP，P/D 各为 TP2/DP1/EP2，保持同步 eager 调度。
本节沿用 M0–M5 模块划分，改变远端存储与 M5 的完成协议，不引用前述 TP1 的性能数字。

| 模块 | TP2 数据与资源 | 有序依赖 |
| --- | --- | --- |
| P/D ingress | P0→D0 传 main KV；每个 rank 单独传 indexer/scale | rank 端口、session、generation 与 ACK 校验后写入 |
| 冷存储 | 一个 CPU mmap；各 NPU 独立 HostRegister 与映射地址 | 只广播 file identity/布局，不跨进程借用虚拟地址 |
| M0–M3 plan/GET | 各 rank 的 Lookup、MR、描述符、热缓存均独立 | 原 KVIO 流 fork → Plan/GET/Wait → join |
| M4 Attention | 每个 rank 消费本地热缓存 | 整组接收完成后才进入 decode |
| M5 accepted-tail | TP0 单独 PUT；各 rank 校验本地 generation | 所有 rank 同意成功后才清本地 dirty、发布样本 |
| shutdown | 停止 receiver，释放借用视图，同步 NPU 后 unregister/unmap | 不在 shutdown 做 collective；最后一个 mapping 释放物理页 |

```mermaid
flowchart LR
    P0["P TP0 main KV"] --> C["D 单份共享冷池"]
    P["P 各 rank indexer/scale"] --> I["D 各 rank 本地 HBM"]
    C --> R["全部 rank 接收完成交集"]
    I --> R
    R --> G["各 rank Lookup → GET → Wait → 热缓存 Attention"]
    G --> E["整组前向错误检查"]
    E --> W["TP0 PUT/Wait；peer 仅 plan"]
    W --> V["各 rank generation 校验与 stream join"]
    V --> A["CPU group 汇总错误"]
    A --> D["全组成功才清 dirty / 发布样本"]
```

接收和发送线程不执行 TP collective；engine 调用边界交换状态。早完成 rank 保留 pending 完成集合，
按内部 request ID 与 generation 求全组交集，不能提前清空一次性通知。任一 rank 的正常传输错误或
状态校验错误先交换，再一致失败，避免部分 rank 离开后其他 rank 进入下一个集合通信。
硬件致命异常或进程消失仍交由进程组超时及 engine teardown 处理，不声明同引擎自动恢复。

模块主串行链为接收 → 全组 ready → 本地 plan/GET/Wait/Attention → owner PUT/Wait →
全组 generation/错误确认 → dirty publication。本批不增加并行窗口；CPU 状态交换和 host 错误读回
是明确的 eager 功能边界，不能用这些结果宣称图模式性能改善。TP1 的原生 FULL、MTP 和预取路径保留。

共享冷池审计按 DP 组校验两个 rank 的 st_dev/st_ino/size 一致；各进程 CPU/NPU 虚拟地址允许不同。
单卡映射读取与双独立进程/双 NPU owner PUT→CPU/peer GET 可见性探针已通过；整网与最终回归结果
记录在 KVIO_ONLINE_PD 文档及本地 TP2 验收产物中。

### 14.1 TP2 eager 验收结果

真实八主层 GLM C8 模型完成两组 P2→D2 对照：4096 输入的单请求，以及
2177/4095/4096/4225 输入的四个顺序请求，每条输出 128 token。
共 5 条请求、640 token 与新采集的同 TP MemFabric Gather/resident 参考完全一致。
参考通过既有预取配置选择 resident 路径，KVIO 仍关闭预取；不据此比较耗时。
两组均为 BS1、MTP0、同步 eager，不属于多请求设备批处理。

四请求组中两个 D rank 的物理 backing identity 完全一致，文件大小为 48369664 字节；
各自提交 97413 条 GET 描述符。仅 owner 提交 32 条 PUT，实际写回 2686976 字节，
peer 的 PUT 调用、描述符和字节均为零。owner 的 52 个组件与 peer 的 20 个 indexer/scale
组件发送/读回 hash 全部匹配。全部 P/D rank 有真实 forward 记录，无 MemFabric 加载、
无失败、无遗留请求分配。

1041 项 CPU 回归、55 项既有 TP1 NPU 回归和 2 项新双卡 BF16/C8 manager 验证通过。
双卡用例覆盖 CPU/设备/peer 可见性、组完成前保留 dirty、单 rank 错误一致失败及 sticky poison。
另跑 TP1 FULL/MTP3 双预取兼容性：128 token 完全一致、实际接受 1 个 draft、观察到原生 replay。
这项兼容性结果不等于 TP2 FULL 验收。25 文件范围 CI 通过；全仓仅有原有 7 处 C++ codespell 问题。

本批保持传输 mock 与 MemFabric 兼容。TP2 FULL、预取/MTP、多请求批处理、更大 TP、完整模型及
原生 RDMA 待后续逐步验收；图模式性能另行采集。本地原始记录与代码快照位于
`benchmarks/sparse_kv_offload/results/kvio_tp2_20261108`。

## 15. TP2 FULL 的捕获与提交边界

本阶段先验证 TP2、MTP0、关闭预取、单请求容量的 FULL Decode；P 保持 eager。
沿用第 14 节的单份共享冷池、独立本地 MR 和 owner-only PUT，传输保持 mock。
模型主路径使用仓库既有 ACLGraph wrapper，不新增 model runner 行为或图内 CPU collective。

```mermaid
flowchart LR
    A["图外：整组接收 ready / 更新稳定输入"] --> B
    subgraph B["各 rank 的模型 FULL Graph"]
        L["Lookup / 本地 plan"] --> F["主流 record → KVIO 流 wait"]
        F --> G["Plan → 动态 io_nums GET → Wait"]
        G --> J["KVIO 流 record → 主流 wait"]
        J --> T["本地热缓存 Attention / 模型 TP 通信"]
    end
    B --> S["图外：采样 / forward 整组错误检查"]
    S --> P["TP0 PUT/Wait；各 rank generation 校验"]
    P --> C["图外：整组成功才清 dirty / 发布输出"]
```

| 模块 | 图内外边界与资源 | 验证重点 |
| --- | --- | --- |
| ingress / readiness | 图外 socket mock、CPU group；main 冷池只写一次 | session/generation 与全组完成协议保持 |
| Lookup / GET | 图内本地计划、动态设备计数、稳定 MR/描述符/映射地址 | 同一 Graph 下 miss 数量、page table 与 CPU 源内容变化 |
| KVIO 流 | 图内主流 fork、KVIO GET/Wait、join | event 在同一捕获图内闭环；ready 属于独立 consumer |
| Attention / TP | 图内本地热缓存 SFA 与模型既有通信 | 两个 D rank 均执行真实 native replay |
| accepted-tail | 图外共享 KVIO 流，owner PUT 与 peer 校验 | replay 后 PUT→CPU/peer GET 可见，全组成功才发布 dirty |
| failure / shutdown | 图外读取 sticky latch、交换状态，停止 receiver 后 drain/unmap | 失败不发布样本、下轮仍拒绝，Graph 生命周期覆盖映射生命周期 |

主串行链是整组 ready → 各 rank 模型 Graph → 采样后整组校验 → owner PUT →
整组提交。本阶段不增加并行窗口，不把 CPU 状态交换移入捕获，也不根据逻辑分流宣称性能收益。
TP1 的既有 eager/FULL、MTP、预取与 MemFabric 路径保持兼容。

验收工具在实际 `UpdatableGraph.replay` 返回后记录事件，并绑定到成功完成的模型 forward。
每个 D rank 必须对每条正式请求有 replay 记录；capture、warmup、配置标签和单条日志均不能替代该证据。
参考仍要求同 TP、同 FULL、同输入及独立 resident 引擎，性能评估在功能与规模验收后另行进行。

参考已刷新至 TorchAir `92e1e967bd35ebc37a442b4a969730bf3cf77a3c` 的
[多流规则](https://gitcode.com/Ascend/torchair/blob/92e1e967bd35ebc37a442b4a969730bf3cf77a3c/docs/zh/npugraph_ex/advanced/multi_stream.md)
及[集合通信入图说明](https://gitcode.com/Ascend/torchair/blob/92e1e967bd35ebc37a442b4a969730bf3cf77a3c/docs/zh/npugraph_ex/basic/communication_graph.md)，
具体调用以当前安装 `torch_npu` 的 Graph/stream API 和仓库 ACLGraph 实现为准。

### 15.1 编译前端与 native FULL 分开记录

本机 PyTorch 2.10 的 `ShapeEnv.produce_guards_verbose` 在编译 TP2 参考模型时，
因单符号 guard 的来源列表为空而抛出 `IndexError`；失败发生在捕获前。
关闭 AOT 导出并使用全新缓存仍复现，因此不能把 AOT 开关视为修复。
纯 CPU 用例已复现来源映射问题；本阶段不修改系统 Torch 或删除 shape guards。

验收工具通过显式 `--compilation-mode 0` 选择 native ACLGraph FULL，保留
`FULL_DECODE_ONLY`、capture sizes 和逐 rank replay 校验，只关闭 `torch.compile` 前端。
默认 `--compilation-mode 3` 保持既有编译路径；两种模式的参考不能混用。
缺失该字段的历史参考仅兼容默认 mode 3，不能用于证明 mode 0 的结果。
native FULL 与编译前端的正确性及性能结论分别记录。

### 15.2 TP2 native FULL 验收结果

八主层 GLM C8 模型的 P2→D2 已通过：P eager，D mode 0 native FULL，
TP2/DP1/EP2、MTP0、关闭预取、BS1。四个顺序请求的输入长度为
2177/4095/4096/4225，每条输出 128 token；共 512 token 与新采集的同模式
TP2 MemFabric Gather/resident 参考完全一致，不属于设备批处理。

参考与 KVIO 的两个 D rank 均各执行 512 次真实 native replay，每条正式请求各
128 次，排除 capture/warmup。KVIO 两个 rank 使用同一物理 CPU backing：
`st_dev=64`、`st_ino=156963757`、48369664 字节；每 rank 提交 97413 条 GET。
仅 owner 提交 32 条 PUT、2686976 字节；peer PUT 为零。52 个 owner 与
20 个 peer 组件 hash 匹配，全 worker 无失败、无 MemFabric 加载、无遗留请求资源。

同时修复共享 MC2 mask 的容量边界：按 TP 倍数向上预留，避免 token budget=1
而 TP2 hidden/router 补齐到 2 行时，rank 1 得到空 mask。最多新增 TP−1 个 bool，
保留 padding=false 和稳定地址，两个 backend 共用，不增加逐次 forward 工作。

最终 1172 项 CPU、59 项 NPU 回归通过，含 BF16/C8 双卡动态 replay、CPU 源变化、
owner PUT→peer GET 与失败保留 dirty。独立复核重新比对原始 token、逐请求/逐 rank
replay、hash 与释放状态，并确认错误编译模式及缺失 replay 的参考被拒绝。
14 文件范围 CI 通过；全仓仅遗留原有 7 处 C++ codespell 问题。

本结果只验证 mode 0 的原生 FULL，mode 3 的 ShapeEnv 编译失败见 15.1。
传输继续 mock，未形成图模式性能结论。更大 TP、TP2 预取/MTP/批处理、完整模型与
原生 RDMA 分别验收。本地产物：
`benchmarks/sparse_kv_offload/results/kvio_tp2_full_20261109`。

## 16. TP4/TP8 的受控扩展

对称 P4→D4、P8→D8 沿用第 14/15 节的数据布局和图边界，每个角色 DP1，
EP 与 TP 相同；MTP0、关闭预取、BS1、PP/CP1。P 保持 eager，D 分别验收
全 eager 和 mode 0 native FULL。未扩展到非对称 TP 或跨节点共享内存。

扩展代码仅放开配置/协议白名单，并将 manager 的共享冷池、映射 tail 地址及
整组写回入口从 TP2 推广到 TP>1。冷 main KV 仍只有一份共享 CPU mmap，
每个 rank 独立注册映射、保留本地热缓存及模型原有 indexer/scale 布局；不按 TP
手动切分 indexer，也不复制完整冷 HBM。TP0 发送 main 并唯一 PUT，各 rank
发送自己的 indexer/scale。逐 rank 路由、generation 交集及错误一致发布机制复用。

参考必须重新按同 TP/DP/EP 与同编译模式采集，不能用 TP2 golden 替代 TP4/8。
整网验证要求每个 P/D rank 均有正式请求的实际 forward，FULL 要求每个 D rank
均有逐请求 native replay。物理 backing、component hash、GET、owner-only PUT、
资源释放和无 MemFabric 加载均逐 rank 核对。端口检查覆盖 `kv_port+rank`
的整个范围，包含最高 rank 碰撞及越界。

设备用例单独对 TP4 的 3 个 peer、TP8 的 7 个 peer 注入故障，结合 BF16/C8 与
两种执行模式共 40 例；验证动态描述符、共享数据可见性、跨页 owner PUT 和失败拒绝。
此类数据通路测试不包含模型 HCCL/Lookup/SFA，仍需真实模型 token 对照。
finalization 本身失败时全组 poison 并重建 engine，不承诺已清 dirty 的逐 rank 回滚。

图性能在功能与规模验收完成后单独采集。正式计时保留生产 hash、传输完成与整组
提交语义；移出 benchmark 逐步额外设备计数读回和 JSON 日志，保留轻量 replay
证据。主要对比相同 KVIO 配置的 eager/FULL，不能把 resident MemFabric 配置差异
或 socket/mapped-host mock 的数字当作原生 RDMA 性能。

### 16.1 TP4/TP8 功能验收结果

真实八主层 GLM W4A8C8 模型的 P4→D4、P8→D8 均完成 eager 与 native FULL
整网对照。每组 DP1、EP=TP、BS1、MTP0、关闭预取；P eager，D 显式 mode 0。
每组四条输入长度 2177/4095/4096/4225 的顺序请求，各输出 128 token，
四组共 16 请求、2048 token 与独立同 TP/同模式 MemFabric Gather/resident 参考完全一致。

| Decode 配置 | 精确输出 token | 每 D rank GET 描述符 | 每 D rank 正式 native replay | owner PUT 描述符 / 字节 |
| --- | --- | --- | --- | --- |
| TP4 eager | 512/512 | 97303 | 0 | 32 / 2686976 |
| TP4 FULL | 512/512 | 97303 | 512 | 32 / 2686976 |
| TP8 eager | 512/512 | 97147 | 0 | 32 / 2686976 |
| TP8 FULL | 512/512 | 97147 | 512 | 32 / 2686976 |

每个 P rank 均有 16 次正式 forward，每个 D rank 均有 512 次。FULL 的每个
D rank、每条正式请求均有 128 次真实 replay，capture/warmup 不计入。
同组全部 D rank 的物理 CPU backing 一致，文件大小 48369664 字节；owner 的
52 个组件及每个 peer 的 20 个 indexer/scale 组件 P/D hash 全部匹配。
peer PUT 调用、描述符和字节均为零；各 worker 完成四请求、失败零、资源闲置，
未加载 MemFabric。最终四组进程退出后，16 张卡无遗留验收进程。

1484 项 CPU、44 项多卡 NPU 验证通过且零跳过；后者包含 4 项 TP2 兼容性及全部
40 项 TP4/8 BF16/C8 eager/FULL 非 owner 故障位置。独立复核重新读取原始 token、
worker 审计和逐 rank JSONL；19 文件范围 CI 通过，全仓仅遗留原有 7 处 C++ 拼写问题。
本地代码快照与证据位于 `benchmarks/sparse_kv_offload/results/kvio_tp_scale_20261109`。

本阶段是 mode 0 native FULL 的功能及 TP 规模验收，保留 mode 3 编译问题边界。
传输继续 mock；TP>1 预取/MTP/设备批处理、完整 78 层、非对称 TP、多节点及
原生 RDMA 未由本结果验证。图模式性能另行测量，不能从功能审计日志耗时推导。

## 17. 独立 TP4 图模式性能测量

功能与规模验收后，固定 KVIO 配置比较 eager 与 native FULL。测量源码为
`b5369d44b9f1061d0d6303d47f2f4b0cebf0a44b`：真实八主层 GLM W4A8C8，
对称 P4→D4，DP1/EP4、BS1、MTP0、关闭预取；P eager，D 显式 mode 0，
FULL capture size=1。传输仍为 socket/mapped-host mock。

实际启动顺序为 `eager-h1 → full-h1 → full-h2 → eager-h2`。每组先执行四条
不计时 warmup，再执行三轮四种输入、每条输出 128 token 的正式请求；每种模式、
每个输入长度共六个正式样本，来自两次服务启动。下表均为客户端/代理 SSE 到达时间
的中位数；稳定 TPOT 取输出 token 16–112，E2E 包含 TTFT，不代表算子或服务端耗时。

| 输入 token | Eager 稳定 TPOT (ms/token) | FULL 稳定 TPOT (ms/token) | TPOT 降低 | Eager / FULL E2E (ms) |
| --- | --- | --- | --- | --- |
| 2177 | 56.797 | 25.168 | 55.69% | 7852.042 / 3808.056 |
| 4095 | 57.282 | 25.160 | 56.08% | 8273.188 / 4151.246 |
| 4096 | 57.959 | 25.215 | 56.49% | 8338.040 / 4153.622 |
| 4225 | 58.768 | 25.189 | 57.14% | 8563.060 / 4243.074 |

独立复核通过 48 条正式请求、6144 个精确输出 token。每个 FULL D rank 在每组均有
1536 次正式 forward 和 1536 次真实 native replay；eager 与 P replay 为零。
四组实际传输工作量相同：每 D rank 均为 291343 条 GET，只有 owner 提交
96 条 PUT、8060928 字节，peer PUT 为零；每组 336 对 P/D 组件 hash 全匹配。
四组前后及跨组 runtime snapshot 在记录范围内一致。

计时保留生产 hash/readback、错误检查与整组完成协议。仅移出 benchmark 逐步额外
设备计数读回和 JSON 写入，通过内存计数及请求边界 RPC 核对真实 replay，仍有少量
Python 观察开销。计时控制器通过 87 项 CPU 测试，独立复核器通过 21 项。

参考按相同模式和完整 16 次请求历史逐 occurrence 校验，包含四次 warmup。
最初使用四请求参考的重复输入尝试失败，未纳入统计；resident 参考自身在前四次后
亦出现输出变化。重新采集历史对齐的 eager/FULL 参考后，所有输入与输出严格匹配，
未修改生产代码或放宽 token 标准。原始 SSE、全样本分布、失败诊断、运行时快照和
复核报告保留于 `benchmarks/sparse_kv_offload/results/kvio_graph_performance_20261109`，
不随代码提交。

这是同一 KVIO 配置的受控客户端测量，不构成普遍性能保证或 MemFabric 对比。
快照只覆盖选定源码/vendor/binding hash 和权重文件身份，未穷尽框架/CANN 二进制及
环境变量。完整 78 层、原生 RDMA 性能及 mode 3 编译仍需单独验收。

## 18. 多 TP 预取接入与验收边界

TP2/4/8 分别支持 hidden states 预取、IndexShare 跨层预取和双预取，默认均关闭。
继续使用对称 TP、DP1、PP/CP1、BS1、MTP0 与 mock 数据面，保留 MemFabric 分支。
不改变共享冷池、逐 rank 热缓存、owner-only PUT 和整组完成协议。

模块依赖沿用前文：source hidden → 预测 Q/只读 Indexer → prediction Lookup →
预测 Gather；source Attention → follower 精确 Gather；target Indexer 与预测
payload 在 formal Reconcile 汇合，剩余 miss 经 demand Gather 完成后进入 resident
Attention。预测计算可以与主模型计算并行；所有目的的 Plan/GET/Wait 在同一个
worker KVIO stream 上串行，并向各调用流返回完成事件。leader miss 补读仍在
Attention 的依赖链上。每个 rank 使用自己的预测、Lookup 状态和私有 consumer plan。

hidden-state 预测继续按 TP rank 读取既有 GLM 系数，未针对 TP2/4/8 重新拟合。
预测质量影响额外搬运，正确性由正式 Reconcile 和 miss 补读保证。IndexShare 使用
精确 TopK，follower ready plan 与共享 membership 保持独立。

本次修复 capture 异常清理：只汇合本次已实际 fork 的 prediction/transfer stream。
如果 Q 投影或 prediction plan 提前失败，transfer stream 尚未参与 capture，就不应
等待该流；正常路径仍汇合两条流，未完成预测继续触发 reset/drain 后才复用 pool。
不增加生产热路径设备读回、collective 或算子接口。

整网功能审计逐 rank 记录真实开关、实例、成功 start/transfer/consume/reconcile 和
pending 清零；逐正式 forward 读取 purpose 设备计数前后差值。每条正式请求、每个
rank 均要求 demand 与已开启预取有真实调用/描述符增量，关闭项始终为零。FULL
还要求同一成功 forward 内真实 native replay 返回，warmup/capture-only 不计入。
当前 BS1 拒绝一条 forward 包含多个 request ID，避免重复归属同一份设备工作量。

这些额外同步仅由功能验收 bootstrap 开启，不进入独立性能计时控制器；不能据此证明
逐算子 overlap 或性能收益。设备集成用例提供显式预测 ID，真实模型对照负责预测
计算与 TP 模型执行；每种 TP/模式采集新 resident 参考，各变体使用相同四请求历史。

### 18.1 TP2 真实模型验收

八主层 GLM W4A8C8 模型已通过 hidden-only、IndexShare-only、dual 的 eager 与
native FULL mode 0 六配置，预测预算 256；另补默认预算 2048 的 dual FULL。
每个 fresh engine 按相同四请求历史处理 2177/4095/4096/4225 输入，各输出 128 token，
无额外性能 warmup。共 28 请求、3584 token 与新采集的同 TP/模式/history
MemFabric Gather/resident 参考精确一致。

独立复核重新读取 raw round、逐 rank forward/replay JSONL 和 worker audit。
每个 FULL 变体的每 D rank 均有 512 次正式 native replay，每请求 128 次；
每请求/每 rank 的已开启 purpose 均有实际设备计数增量，关闭项为零。每组 72 对
组件 hash 全匹配，仅 owner PUT 32 描述符/2686976 字节，peer PUT 为零；
冷池 inode 一致、请求释放、失败为零，KVIO worker 未加载 MemFabric。

12 项 TP2 BF16/C8 eager/FULL 设备矩阵及原有 10 项 TP1 预取回归全部通过，
集成 CPU 回归 1593 项通过；12 个代码/测试文件范围 CI 通过，全仓保留原有
7 处 C++ codespell 问题。本结果仅证明功能，TP4/TP8 扩展须通过各自独立门槛。

### 18.2 TP4/TP8 扩展与本批闭环

TP4、TP8 均以默认预测预算 2048，通过 hidden-only、IndexShare-only、dual 的
eager/native FULL mode 0 六配置，各使用新采集的同 TP/模式/四请求历史参考。

| 拓扑 | 预测预算 | 变体数 | 精确输出 token | 每 FULL 变体每 D rank 正式 replay |
| --- | --- | --- | --- | --- |
| TP2 | 256 | 6 | 3072/3072 | 512 |
| TP2 dual FULL 补充 | 2048 | 1 | 512/512 | 512 |
| TP4 | 2048 | 6 | 3072/3072 | 512 |
| TP8 | 2048 | 6 | 3072/3072 | 512 |

共 76 请求、9728 token 精确匹配。独立复核重新读取原始请求/参考 token、逐 rank
正式 forward 和 purpose 计数增量、native replay、组件 hash 与资源释放。
每条 FULL 请求在每 D rank 均有 128 次真实 replay；capture/warmup 不计入，
已开启 purpose 每请求/每 rank 有实际设备工作量，关闭项为零，仅 TP0 提交 PUT。

TP4/TP8 另 24 项 BF16/C8 eager/native Graph 设备用例全部通过且零跳过；
本批共 36 项新增多卡与 10 项原有 TP1 设备测试通过。最终八块双芯片设备、
16 个计算设备均无运行进程。代码快照、原始结果和独立复核本地保留在
`benchmarks/sparse_kv_offload/results/kvio_tp_prefetch_20261109`，不随提交上传。

范围仍为八主层 W4A8C8、BS1/MTP0、对称 TP、DP1/EP=TP 和 mock 传输。
本批完成预取功能闭环，未形成预取性能收益、原生 RDMA、mode 3、MTP/批处理
或完整 78 层的验收结论。后续各阶段重新冻结源码、采集对应参考并单独验收。

## 19. MTP/batch、planner 修复与完整模型验收

多 TP 预取已通过 `72ec661ade13100274da29b3aa4445412ebcad44` 发布。
MTP/batch 支持对称 TP2/4/8、MTP3、BS2/4；实际模型通过范围以下表为准。
fresh reference/KVIO 必须匹配模型、拓扑、模式、MTP、HTTP child 分组及完整请求历史。
联合核对响应、round、真实 batch forward 与采样；设备增量和物理 replay 按 rank/step
计一次。自然接受只计 draft prefix，排除 bonus/padding，与 canonical TP0 metrics
一次对应，正式 MTP 组必须正接受。TP0 是 main PUT 唯一 owner，全部 rank 完成
generation 校验后才发布；prompt hash 不能替代 accepted-tail byte/readback 验证。

### 19.1 消除逐层 planner 特化

mock `_plan` 的 `HOST_K/HOST_V/KEY_MR/VALUE_MR` 改为显式 int64 runtime scalar，
并使用 `do_not_specialize`；形状/geometry 仍为 constexpr，接口、GET/PUT/Wait 和设备
动态 `io_nums` 不变，Graph 每层节点保留该层稳定标量。必要修复及两项测试已通过
`b81ddd4f1` 发布。

旧完整模型 BS2 尝试在约 562 秒持续生成 150 个完整 binary/151 个 IR，IR 含逐层
offset/MR，随后触发原 HTTP 600 秒期限。这证明持续逐层编译，不构成已证明的
deadlock。修复后 fresh eager 在同一期限内完成严格验收；闭合 eager 窗口见四个
binary/四个 IR，ROWS 1/2/4/8 各一，均含四个动态 i64 参数。窗口内 cache 统计证明
特化变化，不构成延迟 benchmark 或整网加速比。

### 19.2 十四组实际 reference/KVIO 通过

| 模型 | TP | MTP | BS | D 模式 | KVIO 预取 | KV-ready 屏障 | 每 pair 精确输出 token | 自然接受 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reduced target | 2 | 0 | 2 | eager/FULL | off | 关闭 | 256/256 | 不适用 |
| reduced target | 2 | 0 | 4 | eager/FULL | dual | 关闭 | 512/512 | 不适用 |
| reduced + 真实 draft | 2 | 3 | 1 | eager/FULL | off | 关闭 | 128/128 | 1/1 |
| 原始 78 层 | 8 | 0 | 1 | eager/FULL | off | 关闭 | 512/512 | 不适用 |
| 原始 78 层 + 真实 draft78 | 8 | 3 | 2 | eager | off | 关闭 | 256 | 182 |
| reduced target | 4 | 0 | 4 | eager | dual | 关闭 | 512 | 不适用 |
| 原始 78 层 + 真实 draft78 | 8 | 3 | 2 | eager/FULL | off | 仅验收启用 | 256/256 | 182/182 |
| 原始 78 层 + 真实 draft78 | 8 | 3 | 4 | eager/FULL | dual | 仅验收启用 | 512/512 | 365/365 |

十四组独立 raw review 通过，共 40 请求、5120 输出 ID 与各自 fresh 参考一致，统计范围
为本轮 MTP/batch/完整模型工作，不与前节 BS1 预取阶段混计。原始 78 层为 P8+D8、
EP8/DP1；MTP0 FULL mode 0 每 D rank 有 512 次正式 native replay。四请求 owner
共 460 对组件 hash、每 peer 148 对；MTP3 BS2 eager 的 owner 234 对、每 peer 76 对，
包含真实 draft 层。权重 payload 仍为 stat 身份记录，未全量 hash。旧/新源码冻结分别
保留，不把旧通过改写为最新源码已通过。

完整 78 层加真实 draft78 的 BS2/off 验收屏障 eager/FULL 是另两组 fresh pair，各有
256 个精确输出 token、182 个自然接受 draft。全部八个 D rank 均有真实 batch 与
真实 KV-ready 整组放行，FULL 另有同一成功 batch forward 内的 native replay。
此前未启用屏障的 eager pair 单独保留，不能把受控屏障结果解释成默认在线自然
batching 或性能通过。

完整 78 层加真实 draft78 的 BS4/dual 也通过屏障 eager/FULL 两组 fresh pair，各有
四请求、512 个精确输出 token、365 个自然接受 draft。全部八个 rank 均有真实整组
batch、KV-ready 放行及 demand/hidden/IndexShare 正 GET，FULL 有成功 batch
forward 内的 native replay。child 共享的描述符增量和物理 replay 按 rank/step 只计
一次；受控 BS4 仍不构成默认自然调度或性能验收。

postfix CPU 为 1751 项集成加两项 scalar binder 通过；原有 27 项 NPU 及新增六项
scalar/cache/Graph 用例通过，首轮六个 int16-arange fixture 失败保留。最终源码
transport 矩阵 24 case/112 rank 通过、零跳过；独立复核核对 tuple/JUnit 身份、source
前后冻结、原始 rank SHA、共享 backing、逐 rank GET 与 owner-only PUT。

后续屏障 benchmark 接入后的 `admission-1` 源码快照包含 662 个选定源文件，1813 项
CPU 测试全部通过，失败、错误、跳过均为零。该结果属于新源码 epoch；十四组模型
pair 和 24 case/112 rank 设备结果保留各自先前源码/runtime 归属，未在新快照下重跑，
不能改记为新源码的模型或 NPU 通过。

另有六项临时 plan-diagnostic 观察器 NPU 用例通过 eager/native capture 验证，采集
device valid/hit/miss/invalid、IO/error 和 ready/slot 证据，未修改生产算子或接口。
它们不属于生产测试矩阵，也不替尚未观测的模型组合取得验收。首轮 PATH 环境错误
保留，纠正后的六项全部通过；其耗时不代表生产算子或传输性能。

另一次固定窗口 TP4 FULL 模型诊断实际最大 batch 为三，rows4 plan snapshot 为零，
没有生成完整 device-batch evidence 文件。该尝试失败且保持
`model_acceptance=false`，不增加正式 pair 数。后续诊断重跑须单独绑定源码/runtime，
始终与正式模型验收区分。

在集成后的 `admission-1` 新源码快照上，fresh TP4 FULL BS4/dual 受控诊断另完成
512 个精确输出 token，四个 D rank 各有 128 次物理成功 forward 和原生整组 replay；
原有正 GET 门槛经独立重算也通过。plan 证明仅覆盖预声明的 96–127 步，窗口外虽有
纯 decode 执行观测，也不能扩展 plan 证明域。报告保持 `model_acceptance=false`，
单独记录，不增加十四组正式 pair 数。逐 rank GET 计数为 demand 48463–48549、
hidden 1001–1119、IndexShare 47988；固定 32 步窗口在四 rank 共导出 128 份真实
设备 plan 记录，不宣称窗口之外完整 plan 证明。

### 19.3 自然排队、验收屏障与覆盖边界

HTTP prompt 数组和 `max_num_seqs` 不保证 Decode 同步执行。默认在线自然排队时，
一个 child 的 KV 可能先到并先开始执行；完整 HTTP 输出不能证明真实 device batch。
仍须在全部 rank 上找到同一组全部 child 的成功 forward，每个 prompt KV 已就绪，
并联合核对执行模式、真实 replay 和传输证据。

显式启用的验收 bootstrap 可暂存**真实已完成的 KV receive 通知**，等一个 HTTP
parent 的全部 child 均已就绪再整组放行。fresh resident 参考与 KVIO 目标同样启用。
它不伪造完成、不改 token、不强制接受 draft；部分完成、取消、身份冲突及超时均
失败。逐 rank received/released 原始日志须匹配实际响应 child 和独立真实 batch
审计。此屏障仅用于控制功能覆盖，不证明自然服务 batching、吞吐、延迟或预取收益。

benchmark 选项 `--batch-admission-barrier` 默认关闭，受控验收时在 resident 参考
`run_online_pd_resident.py` 和目标 `run_online_pd.py` 同时启用；仅支持完整满容量
BS2/BS4 分组、单 HTTP client、每侧 DP1，拒绝与 `--cancel-probe` 同用。参考加载
严格匹配屏障模式并重验每个
rank 的 received/released 历史；旧参考缺失该字段时视为默认自然调度，不能用于
启用屏障的目标。

先前 TP4 FULL BS4 dual 和 TP8 eager BS4 dual 尝试未通过 hidden-state 纯 decode
搬运覆盖门槛，原未取得覆盖的结果仍与后续受控诊断分别保留。TP8 已返回 512 个输出 token，但合格纯 decode hidden GET 为零，不能记为
完整通过。admission 步 GET 和整轮总量不能替代纯 decode miss。零 GET 可能来自全
命中，不能单独认定计算或传输故障；全命中结论须有对应 device valid/hit/miss/invalid、
IO/error、ready/slot 证据，证据缺失仍未取得覆盖。全命中也不能替代独立的正 miss、
GET/Wait 用例。

默认调度下完整 78+draft78 BS2 FULL 或 BS4 dual、其余 reduced TP4/TP8 batch/预取
组合及 TP2 MTP3 BS4 不在正式通过表中；后续 TP4 诊断单独记录，受控 BS2/off、
BS4/dual 通过不覆盖其他组合。
先前完整模型 FULL-only 尝试未收齐参考侧逐 rank batch 审计，保留失败，不标为模型
通过。reduced MTP3 BS2/BS4 fresh 参考自然零接受，以及 screen 正接受后 fresh 零接受
均如实保留，不以筛选输出或构造接受宽度代替正式模型验收。

数据面仍为 socket/device-copy mock；KVIO worker 不依赖 MemFabric，独立 resident
参考使用 MemFabric。原生 RDMA、普遍预取收益、profiler 证明的 overlap、draft 入图
及 compiled mode 3 仍不在本次验收范围内。
