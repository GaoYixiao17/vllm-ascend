# NIDS dsa_kv_gather E2E Container Deploy

四算子（dsa_kv_gather + dsa_kv_gather_local + get_put_batch + send_wait）端到端部署包，不含源码。

## 布局
```
nids_container_e2e/
├── lib/                                  # NIDS 核心 + bridge + tiling 库
│   ├── libumc.so
│   ├── libumc_kv.so
│   ├── libub_resource_bridge.so
│   ├── libub_init_bridge.so
│   └── libcust_opmaster_rt2.0.so
├── python/                               # pybind 模块 + torch extension
│   ├── ub_kv_ops.cpython-*.so            # ub_init/aiv_init/ub_destroy
│   └── ub_kvio_ext.cpython-*.so          # npu_get_put_batch/npu_send_wait (import)
├── test/                                 # 端到端测试
│   ├── dsa_kv_gather_test.so             # 测试扩展
│   ├── run_e2e_test.py                   # 端到端测试（需 server）
│   ├── run_ub_test.py                    # L1-L6 分级测试入口
│   └── run_plan_test.py ...              # L2-L5 子测试
├── vendors/vllm-ascend_transformer/      # CANN 算子 vendor 目录
├── env.sh                                # 环境变量配置
└── install.sh                            # 一键安装脚本
```

## 快速使用
```bash
# 1. 解压
tar xzf nids_container_e2e.tar.gz
cd nids_container_e2e

# 2. source CANN 环境（容器里 CANN 已装）
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# 3. source 本包 env
source ./env.sh

# 4. 验证模块加载
python3 -c "import ub_kv_ops; print('ub_kv_ops OK')"
python3 -c "import ub_kvio_ext; print('ub_kvio_ext OK')"
python3 -c "import dsa_kv_gather_test; print('test ext OK')"

# 5. 跑测试（不需要 server 的 L1-L5）
python3 test/run_ub_test.py --level all --device 2 --skip-init

# 6. 端到端测试（需要 server）
python3 test/run_ub_test.py --level 6 --device 2 \
    --server-ip <SERVER_IP> --local-ip <LOCAL_IP>
```

## 一键安装到系统目录
```bash
sudo bash install.sh --prefix /usr/local
```

## 注意
- `UMC_URMA_DEVICE_NAME` 默认 udmac0d1e4，按 NPU 实际 EID 改
- CANN 版本必须与 build 机器一致（build 用 9.1.0）
- SoC 必须一致（build 用 ascend950）
- 四算子由 vllm-ascend 框架统一编译，vendor 目录名为 vllm-ascend_transformer
