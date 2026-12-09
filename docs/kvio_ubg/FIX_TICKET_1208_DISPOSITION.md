# [处置单] 12-08 修复单两项:dsa_kv_gather 契约恢复与 host_server 编译态

- **日期**:2026-12-13
- **分支**:`dsa-offload-develop-kvio-ubg`
- **对象**:机器侧修复单《[修复单] dsa_kv_gather host/kernel 签名断档 +
  host_server.c 编译错误》(2026-12-08)
- **处置 commit**:`435bd43`(双 fork 已验证);关联前置 `3b2c28a`(文档)
- **本机验证边界**:Windows 无 CANN/编译器——结构校验(签名比对、
  引用链、include 自包含性)在本机完成;**编译门在机器侧**,复验命令
  见 §5。

---

## 1. 修复单问题一:dsa_kv_gather host/kernel 签名断档

### 1.1 断档核实(与修复单描述逐条对上)

| 项 | 修复单描述 | 本机核实结果 |
|---|---|---|
| op_host 形态 | def 12 in / 3 out,生成 17 参调用 | ✅ `dsa_kv_gather_def.cpp`:query/prefix/table(INT32)、membership(INT16)、key/value(UINT8)+ io_nums/mr_ids/block_ids/mr_offsets/block_lengths/hash_table(INT64)=12 入;key_out/value_out + ready = 3 出;attrs 7 必 + 5 选 |
| kernel 实际形态 | 11 参 | ✅ 5325d2f 版 `dsa_kv_gather.cpp`:query/prefix/table/membership/key/value/keyOut/valueOut/ready/workspace/tiling = 11 参,include `dsa_kv_gather_impl.h` |
| 断档根因 | `5325d2fef` 只改 op_kernel 未同步 op_host | ✅ `git log --oneline c6a50cb..HEAD -- .../dsa_kv_gather.cpp` 仅 5325d2f 一笔;`git show 5325d2f --stat` 只含 op_kernel 两文件 |
| torch adapter | 停在 plan-only | ✅ `dsa_kv_gather_torch_adpt.h` 全文按 io_nums/mr_ids 描述符缓冲区语义构造(plan-only 契约) |

结论:断档属实,方向按方案 A(恢复 plan-only)执行。

### 1.2 修复动作(与修复单方案 A 的差异见 §1.3)

```bash
git checkout c6a50cb3d -- csrc/attention/dsa_kv_gather/op_kernel/dsa_kv_gather.cpp
```

恢复后核实:

- **签名 17 参**:`dsa_kv_gather(GM_ADDR query, prefix, table, membership,
  key, value, ioNums, mrIds, blockIds, mrOffsets, blockLengths,
  hashTable, keyOut, valueOut, ready, workspace, tiling)` —— 与 def
  的 12 in / 3 out 及 workspace/tiling 完全配套;
- **自包含**:include 仅 `kernel_operator.h`,不依赖 impl.h /
  urma_transport.h(恢复后的 plan-only kernel 与融合路径零交互);
- 形态:WriteDescriptor 输出 GetPutBatch 搬运描述符,`(void)keyOut;
  (void)valueOut; (void)workspace;` 显式压未用参数警告;
- 文件 251 行,与 c6a50cb 版逐字一致(checkout 恢复,非手工重写)。

### 1.3 ⚠️ 对方案 A 的必要偏离:孤立文件不删

修复单建议一并删除:

- `op_kernel/dsa_kv_gather_impl.h`(5325 新增的拆分文件)
- `op_kernel/urma_transport.h`(“kernel 只 include kernel_operator.h,
  变为孤立文件”)

**本机核实结论:二者不是孤立的,删除会断 B 栈**:

```
csrc/kvio_urma/fused_kernel.h   (B 栈主路径,UB-G 交付链)
  └─ #include "../attention/dsa_kv_gather/op_kernel/urma_transport.h"
       ├─ #include kvio_urma/{fused.hpp, async_queue.hpp, gather_wqe.hpp}
       ├─ #include "dsa_kv_gather_impl.h"        ← KernelDsaKvGather 模板
       └─ 定义 dsa_kv_gather_urma_v2 / _wait_v2 / _finish_v3 融合核
```

`git grep` 全树引用核实:impl.h 被 dsa_kv_gather.cpp(旧版)与
urma_transport.h 引用;urma_transport.h 被 `csrc/kvio_urma/fused_kernel.h`
引用——后者是 B 栈(`csrc/kvio_urma`,URMA 单边 IO 交付路径)的活文件。
修复单的“孤立”判断针对的是 11 参 kernel 不再引用它们的旧状态;恢复
plan-only 后 17 参 kernel 同样不引用,但 **B 栈仍在引用**,不能删。

处置:两文件保留原样;commit message 记录偏离与理由。副作用为零
(它们与恢复后的 kernel 无编译期交互;编译产物不进本目录——见 §1.4)。

### 1.4 该目录的编译归属

`csrc/attention/dsa_kv_gather/CMakeLists.txt` 头注释:DsaKvGather
(aclnnDsaKvGather / aclnnGetPutBatch / aclnnSendWait)从 NIDS 仓构建为
vendor OPP 包(`ASCEND_CUSTOM_OPP_PATH`),本目录 op_host/op_kernel
源码保留作参考、**不在本仓 CMake 编译**;torch adapter 头仍被
`torch_binding.cpp` include 注册 `torch.ops._C_ascend.dsa_kv_gather`
绑定,调用预装 aclnn 算子。

因此签名断档的真实作用面 = `build_aclnn.sh` / `pip install -e .`
(machine 侧 vendor 算子包全量编译),即修复单所述“阻塞一切依赖
vendor 算子包的全量编译”;UB-G 主线(B 栈 + host_server)不受影响。

## 2. 修复单问题二:host_server.c 编译错误(-Werror)

修复单列出两错误(g_cur 使用先于声明;line 1578 finish 标签无到达
路径),本机核实**当前 HEAD 均已不存在**——被 12-08 之后的握手/
双路径系列重构顺带修掉:

| 修复单错误 | 当前 HEAD 状态 |
|---|---|
| `g_cur` undeclared(ctrl_sendf 内 line 111 使用,line 213 才声明) | ✅ 已修:`static ctrl_conn *g_cur;` 声明在 line 155,首用 line 168,顺序正确 |
| `finish` 标签 defined but not used(-Werror=unused-label) | ✅ 已无:`^\s*finish:` 与 `goto finish` 在全文件 0 命中(重构删标签) |

无新增动作。复验命令见 §5(机器侧跑 `build_e2e.sh --stage server`
确认)。

## 3. 本机结构校验过程(无编译环境下的验证清单)

```
1. 断档定位
   git log --oneline c6a50cb..HEAD -- .../op_kernel/dsa_kv_gather.cpp
   → 5325d2f(唯一一笔,即断档点)
   git show 5325d2f --stat -- csrc/attention/dsa_kv_gather/
   → 只含 op_kernel/dsa_kv_gather.cpp(-158) + dsa_kv_gather_impl.h(+164),
     无 op_host 文件 → host/kernel 契约拆开实锤

2. 恢复后签名比对
   Get-Content .../dsa_kv_gather.cpp | Select-String "void dsa_kv_gather"
   → 17 参(q/p/t/m/k/v + 6 plan-only 输入 + 3 输出 + workspace + tiling),
     与 def.cpp Input()/Output() 逐一对应

3. include 自包含
   恢复版 #include 仅 kernel_operator.h → 不依赖 impl/urma_transport

4. 删除安全性核查(修复单建议的删除被否决的依据)
   git grep -l "urma_transport" → csrc/kvio_urma/fused_kernel.h(B 栈)
   git grep -l "dsa_kv_gather_impl" → urma_transport.h(被 B 栈引用链)
   → 两文件是 B 栈融合核(urma_v2/_wait_v2/_finish)的宿主,保留

5. host_server.c 两错误复查
   Select-String "static ctrl_conn \*g_cur|g_cur->" → 155 声明/168 首用 ✅
   Select-String "^\s*finish:|goto finish" → 0 命中 ✅

6. 括号平衡(host_server.c 双路径+errno 探针后)
   { } 计数 405/405 ✅
```

## 4. commit 链(本轮推送)

| commit | 内容 |
|---|---|
| `3b2c28a` | docs:缺陷二分析评审修订(errno 透传性假设、决策树 F5 分支、F3 证据截断标注) |
| `435bd43` | **fix:恢复 dsa_kv_gather op_kernel 至 plan-only 契约(12-08 修复单问题一,方案 A + 保留 B 栈依赖文件的偏离说明)** |

双 fork(pengwwang / GaoYixiao17)ls-remote 已核对 = local HEAD。

## 5. 机器侧复验(唯一权威编译门)

```bash
# 问题一复验(修复单原文命令)
pip install -e .
#   或:bash csrc/build_aclnn.sh <repo_root> ascend950dt_9582
#   预期:DsaKvGather 目标编过(17 参 kernel ↔ def 配套),ninja 全部 done,
#         不再出现 "no matching function for call to 'dsa_kv_gather'" /
#         "ld.lld: cannot open DsaKvGather_..._0.o"

# 问题二复验
bash benchmarks/ub_kvio_minimal/build_e2e.sh --stage server
#   预期:CPU contract tests + host_server 编译 + ASU tarball 打包通过
#         (g_cur/finish 两错误已在链上消失;errno 探针新增 strerror 使用,
#          已 include <errno.h> 与 <string.h> 前置)

# 建议追加(结合根因分析文档 §4)
# 复验通过后顺手采基线:
uname -r && rpm -qa | grep -E 'kernel|umdk' > /tmp/kvio_stack_baseline.txt
#   → 喂给 docs/kvio_ubg/DEFECT2_GET_TP_LIST_POISONING.md §5 决策树切分诊断路径
```

## 6. 遗留与风险

- **plan-only vs fuse 路线裁决仍未闭合**(修复单原问):5325d2f/
  060ab41 的 fuse 演进是否废弃,本次未裁决——恢复动作只解除编译
  阻塞,不选边。若后续确认 fuse 是目标形态,需按修复单方案 B 反向
  改 op_host(删 6 输入 + 改 proto 下标 + 改 tiling/torch_adpt)。
- B 栈融合核(`urma_v2` 系)依赖 impl.h 的模板形态,若未来重构
  impl.h 需同时核 fused_kernel.h 编译。
- `build_aclnn.sh` 的 vendor OPP 包与仓内源码的一致性由机器侧
  `pip install -e .` 把关;本机无法替代。
