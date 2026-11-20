# vllm-ascend 编译安装步骤记录

- 记录时间：2026-11-10
- 工程目录：`/home/h00932900/vllm-ascend`
- 分支 / 提交：`dsa-offload-develop-kvio-gyx` / `8035e02b0`
- 结果：编译安装成功

## 1. 环境确认

| 项目 | 值 |
| --- | --- |
| 平台 | Linux aarch64 (openEuler 24.03 SP4, kernel 6.6.0) |
| Python | 3.12.13 (`/usr/local/python3.12.13`) |
| pip | 26.2.1 |
| gcc/g++ | 11.4.0 |
| cmake | 4.4.4 |
| pybind11 | 3.1.0 |
| torch | 2.10.0+cpu |
| torch-npu | 2.10.0.post4 |
| vLLM | 0.29.0 (`/vllm-workspace/vllm`) |
| CANN | `/usr/local/Ascend/cann-9.1.0` |
| NPU | 8 卡，`npu-smi info -l` 正常 |
| 关键环境变量 | `SOC_VERSION=ascend950dt_9582`（A5）、`ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.1.0` |

环境变量 `SOC_VERSION` 已在 shell 中设置，因此 `setup.py` 跳过 `npu-smi` 自动探测芯片型号。
若未设置，`setup.py` 会通过 `npu-smi info -t board` 自动识别；纯 CPU 环境必须手动 `export SOC_VERSION=...`。

## 2. 编译安装命令

```bash
cd /home/h00932900/vllm-ascend
pip install -e . --no-deps --no-build-isolation
```

参数说明：

- `-e`：editable 安装，纯 Python 改动无需重新安装；`*.cpp/*.h/csrc/` 改动需要重新编译。
- `--no-deps`：不解析/安装依赖，复用环境中已装好的 torch、torch-npu、vllm 等。
- `--no-build-isolation`：在系统环境内构建，避免隔离环境拉取到与已装 torch-npu 冲突的依赖。

构建流程（由 `setup.py` / `CMakeLists.txt` 驱动）：

1. 生成 `vllm_ascend/_build_info.py`（写入 `__device_type__`，本次为 `A5`）。
2. 执行 `csrc/build_aclnn.sh` 生成 AscendC 自定义算子（aclnn）。
3. CMake 配置到 `build/` 临时目录，参数包含 `ASCEND_HOME_PATH`、`SOC_VERSION`、
   `TORCH_NPU_PATH`、`CMAKE_INSTALL_PREFIX=<repo>/vllm_ascend`、`CMAKE_PREFIX_PATH=<pybind11 cmake dir>`。
4. 编译目标 `vllm_ascend_C`，产物安装为 `vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so`。

## 3. 首次编译失败及修复

首次执行报错（`/tmp/vllm_ascend_build.log`）：

```
csrc/attention/dsa_kv_gather/dsa_kv_gather_torch_adpt.h:132:59: error:
  cannot bind non-const lvalue reference of type 'at::Tensor&' to an rvalue of type 'at::Tensor'
csrc/aclnn_torch_adapter/op_api_common.h:755:27: error: 'converted_params' is not captured
```

原因：`EXEC_NPU_CMD` 宏通过 `ConvertTypes(Ts &... args)` 以 **非 const 左值引用** 绑定参数，
而 `aclnnGetPutBatch` 调用处把 `scalar(...)` 产生的临时 `at::Tensor` 直接作为实参传入，
临时对象无法绑定到非 const 左值引用，且导致宏内部 lambda 捕获 `converted_params` 失败。

修复：在 `csrc/attention/dsa_kv_gather/dsa_kv_gather_torch_adpt.h` 中把三个标量参数提升为具名局部变量：

```cpp
auto modelIdArg = scalar(detail::kModelId);
auto namespaceIdArg = scalar(detail::kNamespaceId);
auto getOpcodeArg = scalar(detail::kGetOpcode);
auto errorCode = at::empty({1}, int32Options);
EXEC_NPU_CMD(aclnnGetPutBatch, *transferTaskId, modelIdArg, namespaceIdArg, ioCount,
    getOpcodeArg, mrIds, blockIds, mrOffsets,
    storageOffsets, blockLengths, hashArg, errorCode);
```

## 4. 重新编译

```bash
pip install -e . --no-deps --no-build-isolation
```

输出（`/tmp/vllm_ascend_build2.log`）关键行：

```
Building editable for vllm_ascend (pyproject.toml): finished with status 'done'
Created wheel for vllm_ascend: vllm_ascend-1107.dev5+g8035e02b0.d20261110-0.editable-cp312-cp312-linux_aarch64.whl
Uninstalling vllm_ascend-1107.dev16+g5e07e7745.d20261109
Successfully installed vllm_ascend-1107.dev5+g8035e02b0.d20261110
```

## 5. 安装验证

```bash
cd /tmp && python -c "import vllm_ascend, vllm_ascend._build_info as b; print(vllm_ascend.__file__); print(b.__device_type__)"
```

输出：

```
Platform plugin ascend is activated
/home/h00932900/vllm-ascend/vllm_ascend/__init__.py
A5
```

扩展模块 `vllm_ascend/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so` 已重新生成（约 1.1 MB）。

## 6. 后续增量编译提示

- 只改 Python：无需重装，editable 安装直接生效。
- 改 `csrc/**`、`CMakeLists.txt`、`setup.py`：重新执行上面的 `pip install -e . --no-deps --no-build-isolation`。
- 并行度由 `MAX_JOBS` 控制（未设置时取 `os.sched_getaffinity(0)`）。
- 需要调试符号时设置 `CMAKE_BUILD_TYPE=Debug`；`VERBOSE=1` 可打开 `CMAKE_VERBOSE_MAKEFILE`。
