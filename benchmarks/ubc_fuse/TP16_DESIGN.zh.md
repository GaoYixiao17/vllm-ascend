# 在 fuse 分支上接入双机 TP16 的设计

**决策**　以 `dsa-offload-develop-kvio-ubc-fuse@083b5ee27` 为开发基线，让 Decode 历史 miss 继续走设备侧 fused URMA Gather，SFA 消费本地 HBM。由 `dsa-offload-develop-kvio-ubc-tp16@a1ea4eed3` 引入对称 TP 的 P/D 接收、组件所有权、跨机路由和验收工具。先交付十主层模型的可重复数值对齐，再评估全深度、长上下文和预取。两分支共同祖先为 `915a1c1f6`，两端共有 339 个差异文件，按接口移植比合并整棵运行时更容易定位数值变化。

## 实测基线与可行性

| 路径 | 已有证据 | 能支持的决定 |
| --- | --- | --- |
| fuse 的 URMA Gather | 单卡真机 78 项通过，覆盖 packed 655/656 B、分离双 plane、0 至 2048 个 miss、Graph 改变 miss 数、队列回绕和预置错误。独立存储夹具在 Eager 和 Graph 下验证了 Prefill PUT、历史 tail GET、完整页 PUT 和不完整页保留 | 保留 kernel、持久注册、独立 ready plan 和完成处理。仍需验证模型多流和跨 rank 所有权 |
| fuse 的模型实测 | node03，10 主层，TP8，MemFabric 的 65536 输入、128 输出与 node04 HBM 的 128 个 token 一致。MemFabric 一轮正式 TPOT 为 29.113 ms。fused UBC 经过 Decode Graph 捕获，首个 64K Prefill 超过 8 分钟无输出，TP0/TP7 的 host 栈在等 shared-expert 的 `router_output_ready` | 保留 MemFabric 的精度回归。单独排查 colocated Prefill 等待链。等待位置不能确定 URMA 或 shared expert 为根因 |
| tp16 的模型实测 | 双机各 8 卡，GLM-5.2 十主层加原始 MTP，4096 输入、128 输出、主模型 FULL_DECODE_ONLY、draft Eager。16 rank 各有 50,037 个 GET descriptor，只有 rank 0 有 11 个完整块 PUT，共 923,648 B。首个分歧为零基索引 7，HBM 为 61484，UBC 为 29516 | 可沿用拓扑、快照和协议。该记录来自 TP16 工作区的 descriptor 路径。数值验收仍需独立完成 |

两条 TP16 运行均为 127 次 draft、381 个 proposed token、0 个 accepted。该用例可以覆盖 MTP3 调度，不能覆盖接受多个草稿的写回。上述 11 个 PUT 是 Decode 完整块写回统计，与导入 Prefill 数据时的 PUT 分开核算。旧 GET descriptor 总数也不适合用作 fused Gather 的 WQE 计数期望值。实验条件和复现入口见[分支记录](../../summary.md#2026-11-18-hbm-memfabric-与-kvio-ubc-复现入口)。

## 保留的数据通路

1. **热路径**　Turbo Lookup 为每行输出 TopK、membership、稳定前缀和页表。Gather 压缩负 route，对稳定历史中的 miss 计算远端物理页内位置和 HBM 目标 slot。AIV 在 Gather 内构造 WQE、按 window 敲 SQ doorbell 并收 CQ。成功后发布私有 ready plan，独立 finish kernel 汇总每个 AIV 的错误并在失败时使整份 plan 失效。resident SFA 读取 HBM。Lookup 可继续维护原 membership。保留零 miss 无远端读的行为。[Gather 共用实现](../../csrc/attention/dsa_kv_gather/op_kernel/dsa_kv_gather_impl.h) · [URMA 实现](../../csrc/kvio_urma/fused_kernel.h) · [SFA 调用点](../../vllm_ascend/attention/sfa_kv_offload.py)
2. **请求入口与 tail**　接收方用 scheduler 分配的物理块做 Prefill 导入。未对齐的历史尾页只恢复已确认的前缀。Decode 新产生的行先驻留本地 tail；采样之后按实际接受长度选出完整页，完成远端 PUT、验证页的代际和归属、确认 TP 一致成功，最后才清除 dirty 标记。导入、tail GET 和整页 PUT 均可复用 fuse 已有的批传输接口；设备侧历史 miss 保留专用 Gather。[模型存储](../../vllm_ascend/distributed/kv_transfer/sparse_kv_offload/urma_model.py) · [写回实现](../../vllm_ascend/ops/triton/kvio_writeback.py)
3. **Graph 与资源**　每个 rank 保有自己的队列、注册区、工作区和错误锁存，多个 rank 可以访问同一远端 main KV。注册发生在 capture 外，地址和队列的生命期覆盖全部 replay。第一版关闭 IndexShare KV 预取和 hidden-state 预取，沿用单提交流；接收流与 Decode 入口做显式完成交接。step 边界统一读错误，保留设备侧 attention guard。异常时只有在 provider 能证明在途 DMA 已退役后才允许回收注册缓冲和远端页。[队列所有权](../../vllm_ascend/ops/urma_gather.py) · [Graph 包装](../../vllm_ascend/compilation/acl_graph.py)

## 在 fuse 上的改动顺序

### 1. 先统一地址和写者

对当前模型的复制型 main KV，colocated Prefill 和 P/D 统一沿用 tp16 的布局。每个模型实例的每个 DP 副本只分配一份远端 main KV，组内所有 TP rank 使用相同的 `arena_base`，Prefill 导入、历史 GET、tail GET 和完整页写回复用同一套 layer/plane 地址。若每份 main KV 的容量为 S，TP16 的远端容量需求从 16S 降至 S，节省 93.75%。各卡仍将所需数据读入自己的 HBM。

colocated 时由组内 rank 0 从本地 Prefill cache 提交 PUT；P/D 时由组内 rank 0 接收 main 组件并提交 PUT。owner 的 PUT 完成后，通过请求或批次的完成状态向全组发布相应页可读，再允许依赖这些页的 Gather 和 tail GET。混合批按请求及已完成的页范围交接。Decode 写回同样只由 owner 发 PUT，各 rank 都参与成功或失败的确认。

| 数据 | 目标布局和访问规则 |
| --- | --- |
| 当前模型的复制型 main KV | 每个模型实例、DP 副本有独占远端区。同一 TP 组所有 rank 读同一个基址，组内 rank 0 负责初始导入和完整页写回。先校验复制关系；分片模型需另行定义所有权 |
| indexer 和 scale | 数据写入本 rank 的对应 HBM 组件，按 indexer 的块表恢复，覆盖 MTP 的组件。仅当逐组件 SHA、dtype、shape 都一致时，测试回放才可复用 rank 0 的文件 |
| 热 KV、tail、ready plan、队列 | 各 rank 私有，注册本 rank 的 hot/staging 地址。所有 rank 各自验证和提交本地 tail 状态，物理写回只记到 owner |

以 scheduler 分配的物理页计算 main 地址：`arena_base + plane_offset + (physical_page * page_size + row_in_page) * token_bytes`。验证整个 plane 的上界，跳过空 V。每个实例/DP 可使用独占 exporter 或显式不重叠的基址。十层快照有 11 个 packed main K、5 个 indexer、5 个 scale；rank 0 接收 21 个组件，其余每 rank 接收 10 个。当前测试中每个 main 块为 `128 × 656` B，11 页正好对应审计里的 923,648 B。将现有按 TP rank 断言基址互不重叠的用例改为验证组内基址相等、不同实例或 DP 区间互不重叠；分别对 colocated 和 P/D 验证仅 owner 写入、rank 8/15 在完成通知后读回相同 payload。测试应延迟 owner 的完成通知，检查 follower 首次读取时序。[现有布局测试](../../tests/ut/ops/test_urma_model_layout.py)

在 `sparse_kv_offload_manager.py` 增加原生远端存储初始化分支。当前路径先初始化 MemFabric SHARED、广播 TP0 的 GVA，并在其他 rank 恢复 Host tensor，再创建 `UrmaModelStorage`。借用 tp16 manager 的 meta plane 和形状注册方式，改为只传逻辑页数、每行字节数和容量。逐一改造 Gather 和 tail 的调用者，避免为取 shape 分配完整 Host 池或解引用 meta 地址。冷入口预注册有界 staging；P/D Decode 不保留完整 main HBM，colocated 模式按需注册 Prefill 源 cache。内存预算分别核算共享远端池、单卡 hot/tail、每 rank 队列、staging 和 Graph 工作区。[现有初始化](../../vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py)

### 2. 移植 P/D 接收协议，接到 fuse 的池

- 从 tp16 的 `kvio_pd_protocol.py`、`kvio_pd_transport.py`、`kvio_pd_worker.py` 及 connector/scheduler 移入按全局 TP rank 的 host/port 路由、组件枚举、generation/session、分块序号、租约、重复帧幂等及全 rank 完成协议。首版限定对称 TP、PP=PCP=DCP=1，与已测拓扑一致。
- 为 fuse storage 实现接收方所需的 `remote_caches(layer)` 布局查询和 `upload_remote_bytes(layer, plane, offset, payload)`。rank 0 用注册的 staging 做 native PUT，按目标物理块读回校验；非完整页只修改指定字节。各 rank 将 indexer/scale 写入各自 HBM 后校验。接收线程完成本地拷贝，engine 线程汇总同一 generation 的完成集后发布 ready。取消时保留仍有在途读写的页，重复完成查询不重复发布。
- 在上述接口具备后，允许 `urma_fused + turbo_lookup + gather_sfa + keep_device_kv_cache=false` 的 P/D consumer 配置。启动检查要验证真实 companion/kernel 能加载 fused 入口、设备映射使用物理卡号、各 rank 布局指纹和池容量一致。冻结快照仅替换测试 producer；线上 producer 走相同协议。回放脚本现有 `sys.path` 指向 tp16 工作区，且断言 `UbcRuntimeAdapter`，迁移后须断言实际加载的 fuse 源码路径、构建版本和 fused 算子调用。[现有限制](../../vllm_ascend/ascend_config.py) · [现有回放钩子](../sparse_kv_offload/a5/reproduction_20261118/tp16/ubc_sitecustomize.py)
- A5 FP8 Prefill 按 tp16 的 dtype 判断移植 indexer scatter 回退（`13780c1d1`），覆盖新启动的真实 producer。fuse 上的 packed FP8 字节布局、空 V、MemFabric 656 B 行成对复制和边界行精确复制继续纳入回归。

### 3. 修正失败传播，并锁定 SFA 输入语义

**跨 rank 写回。** fuse 的 `writeback()` 调用 `m.tp_group.all_reduce(failed)` 后继续读旧的 `failed`。不同 communicator 实现可能返回新张量。显式使用返回值，或使用约定为原地操作的 collective。每个 rank 都做本地代际校验，仅 owner 提交 PUT，所有 rank 走相同次数和顺序的归约；只有全组成功才能清 dirty 和发布可复用状态。给 rank 0 和一个 follower 分别注入错误，并使用返回新张量的测试替身，验证所有 rank 保留 dirty、拒绝复用、上报失败。这个问题影响异常路径，目前没有证据把它归为 token 分歧原因。

**Attention 口径。** fuse 的 `resident_plan_inputs` 取 `route - 1` 为本地 slot，按行生成 query 长度和正 route 数量，并显式设置 `sparse_mode=0`。tp16 对应位置使用 `common.full_q_actual_seq`、缓存 stride 长度和默认 `sparse_mode=3`。两者的 query 分组、可见行数和 slot 范围需成套验证。固定同一 query、KV、TopK，用 HBM 选出逻辑 token 的小型参考实现核对输出。专测高编号离散 slot、padding、前缀截断、首个 Decode 行及 MTP 的四行。先确认实际 kernel 对 index、长度、mask 的解释，再决定是否调整 fuse 的 SFA 参数。[fuse 行级转换](../../vllm_ascend/ops/triton/sparse_offload_plan.py) · [设备 SFA 入口](../../vllm_ascend/device/device_op.py)

## 验收顺序与放行条件

| 阶段 | 固定条件与动作 | 通过条件 |
| --- | --- | --- |
| 存储与协议 | 单卡后做双机 16 rank。打乱 scheduler 物理页号，包含半页、空 V、非 owner 错误、取消重试、重用 block ID、连续 Graph replay | 所有 rank 按逻辑顺序读回相同 main 字节；每 rank 的 indexer/scale 符合其源摘要；失败不发布 ready、不清 dirty；成功后页可安全复用 |
| 对称数值对照 | 相同权重、输入 token ID、冻结 Prefill、block 分配语义和确定性采样。A 为 colocated HBM，B 为同一 P/D 接收流程恢复到 HBM，C 为同入口、同 Lookup、同 resident SFA 的 mapped Gather（给 mapped 与远端池填入相同快照），D 为 fused URMA Gather。C 和 D 只切换 Gather 实现。先 Eager 无 MTP，再恢复主模型 Graph、draft Eager/MTP3 | A/B 先对齐以排除 handoff 和首 token 重算偏移；B/C 校验 Lookup 与 resident SFA；C/D 校验搬运。最终十层双机 TP16 走真实 fused kernel、4096→128 全 token ID 一致，16 rank 均有完成证据；同输入重复运行并跨请求复用页 |
| 定位首个分歧 | teacher forcing 喂同一 HBM 已接受前缀，优先记录零基索引 6、7、8 对应步骤；同一层同一 rank 对齐 token 位置与 MTP 行号。逐层比较 indexer/scale、TopK、membership、物理块/slot、码流、私有 ready、SFA 输出、logits top-2 与差值 | 记录首个出现差异的层与张量。整数索引和搬运字节逐项相等；浮点输出相对同路径重复运行的误差基线比较。若 B 已分歧，先修入口；若仅 D 的 hot KV 不同，优先查地址和 CQ 完成；若字节相同而 SFA 分歧，优先查长度、mask 和量化参数 |
| 扩展覆盖 | 追加 4095/4097-token 非整页输入、跨页 Decode、混合批、真正接受 1 至 3 个 draft 的夹具，以及独立的 64K colocated Prefill。对 64K 卡住样例记录每 chunk、每层的 PUT 提交/完成和 shared-expert event 生产/等待关系，单独切换 shared-expert 多流定位 | 无脏页提早提交、跨请求串页或首 token 停顿。冻结快照通过后再测真实在线 P/D，然后扩展至完整权重与长上下文 |
| 性能放行 | 同节点、拓扑、模型、输入、Graph、MTP 和预取配置，分别测 HBM、MemFabric、tp16 descriptor 与 fuse。预热后做多轮，区分同引擎连续请求和每轮重启。单独采 profile | 报告 client TTFT/TPOT 中位数和 P95、峰值 HBM、每层 Gather/finish/SFA、WQE 数、传输字节、CQ 等待和 step 同步。按同条件 descriptor 对照评估融合收益，按 HBM/MemFabric 评估端到端代价；无同条件测量前不设加速比 |

首版单流正确后，再按 profiler 中的等待占比决定是否测试预取。当前队列集跨流用 event 串行化，Graph capture 限制一个提交流；若要实测重叠，需要设计独立队列和 workspace，明确 follower 的完成事件、ready plan 复用及 Graph 退出时的 drain。READ 请求上限已按既有 A5/Host 能力查询记录调整为 256 MiB，656 B 的单行 GET 编码为一条 WQE。超出上限的逻辑传输仍分块。原 78 项真机记录使用旧的 576 B 分块，修改后的 kernel 需要重新构建，并验证完整 payload、边界 guard、Graph 与队列回绕；队列成本和 SFA 消费时间在真机复测中记录。

**交付边界**　这个设计以 fuse 的算子真机证据和 tp16 的跨机协议实测为依据。模型正确性、全深度容量和融合后的性能分别按上表验收。当前可用的证据支持在 fuse 上实施集成，尚不足以作为 TP16 fused 模型上线结论。
