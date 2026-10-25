import benchmark_emit_stamp  # noqa: F401 - installs send timestamps
from dp16_coord_client import read_control, ready as dp16_ready
# ruff: noqa: I001, E402
# Import order installs experiment hooks before importing vLLM/NPU modules.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json

import a5_offload_compat  # noqa: F401 - installs import hooks

import graph_audit
import head_weight_compare
import staged_kv_restore as restore
from benchmark_paths import BINDING_DIR, RUN, CACHE_MODE

import vllm_ascend

if BINDING_DIR is not None:
    vllm_ascend.__path__.insert(0, str(BINDING_DIR))
original_patch = restore.patch


def patch(module):
    if module.__name__.endswith(".connector"):
        if CACHE_MODE == "hbm":
            import inspect
            import textwrap

            cls = module.SfaRemoteD2HConnector
            source = textwrap.dedent(inspect.getsource(cls.__init__))
            old = "assert decode_offload_enabled, ("
            assert source.count(old) == 1
            source = source.replace(old, "assert not decode_offload_enabled, (").replace(
                "consumer (D) must run with sparse_kv_offload_config.enabled=true.",
                "full-HBM snapshot fixture requires offload disabled.",
            )
            namespace = dict(module.__dict__)
            exec(compile(source, __file__, "exec"), namespace)
            # The standalone function has no __class__ cell; use explicit super instead.
            source = source.replace("super().__init__(", "super(SfaRemoteD2HConnector, self).__init__(")
            exec(compile(source, __file__, "exec"), namespace)
            cls.__init__ = namespace["__init__"]
        return
    if CACHE_MODE == "hbm" and module.__name__.endswith(".worker"):
        import regex as re
        import torch
        from benchmark_paths import SNAPSHOT

        def register_hbm(self, kv_caches):
            manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
            self._main_names = [row["layer"] for row in manifest["layers"]]
            self._main_name_to_idx = {name: i for i, name in enumerate(self._main_names)}
            indexers = {
                int(re.search(r"layers\.(\d+)", name).group(1)): value
                for name, value in kv_caches.items()
                if "indexer" in name
            }
            self._cpu_pools = []  # Compatibility field; all targets below are HBM.
            self._indexer_tensors = []
            self._indexer_scale_tensors = []
            for name in self._main_names:
                tensors = kv_caches[name]
                tensors = tensors if isinstance(tensors, (tuple, list)) else (tensors,)
                k = tensors[0]
                assert k.device.type == "npu" and k.dtype == torch.float8_e4m3fn
                v = tensors[1] if len(tensors) > 1 else torch.empty(0, dtype=k.dtype, device=k.device)
                self._cpu_pools.append((k, v))
                idx = indexers.get(int(re.search(r"layers\.(\d+)", name).group(1)))
                idx = idx if isinstance(idx, (tuple, list)) else (() if idx is None else (idx,))
                self._indexer_tensors.append(idx[0] if idx else None)
                self._indexer_scale_tensors.append(idx[1] if len(idx) > 1 else None)
            print("DSA_FULL_HBM_REGISTERED", len(self._main_names), flush=True)

        module.SFAPDRD2HConsumerWorker.register_kv_caches = register_hbm
    original_patch(module)
    if not module.__name__.endswith(".worker"):
        return
    cls = module.SFAPDRD2HConsumerWorker
    original_register = cls.register_kv_caches

    def register(self, kv_caches):
        original_register(self, kv_caches)
        self._benchmark_local_bs = read_control()["bs"]
        from vllm_ascend.ascend_config import get_ascend_config

        c = get_ascend_config()
        assert c.enable_sparse_li_c8 and c.enable_sparse_sfa_c8
        rows = []
        for i, name in enumerate(self._main_names):
            indexer = self._indexer_tensors[i]
            if indexer is not None:
                enabled = c.is_sparse_li_c8_layer(name)
                assert str(indexer.dtype) == ("torch.float8_e4m3fn" if enabled else "torch.bfloat16"), (
                    name,
                    indexer.dtype,
                    enabled,
                )
                scale = self._indexer_scale_tensors[i]
                assert not enabled or scale is not None
                rows.append(
                    {
                        "layer": name,
                        "c8": enabled,
                        "dtype": str(indexer.dtype),
                        "shape": list(indexer.shape),
                        "scale_dtype": str(scale.dtype) if scale is not None else None,
                    }
                )
        import os
        import sys
        import torch
        from pathlib import Path

        package = sys.modules["vllm_ascend"]
        extension = sys.modules.get("vllm_ascend.vllm_ascend_C")
        maps = [
            line
            for line in Path("/proc/self/maps").read_text().splitlines()
            if any(
                name in line for name in ["libcust_opapi", "libcust_opmaster", "vllm_ascend_C", "sfa_opt_binding.so"]
            )
        ]
        evidence = {
            "source": package.__file__,
            "binding": getattr(extension, "__file__", None),
            "opp_env": os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
            "maps": maps,
            "maintain_schema": str(torch.ops._C_ascend.dsa_maintain.default._schema),
        }
        import hashlib
        import inspect

        evidence["sfa_opt_schema"] = None  # Full HBM does not import the offload attention module.
        evidence["fp8_port_loaded"] = "fp8_port" in sys.modules
        evidence["compatibility_overlays"] = {}
        for overlay in sorted(sys.modules["fp8_port"].ROOT.glob("*.py")):
            module = sys.modules.get(overlay.stem)
            code_paths = set()
            if module is not None:
                for obj in vars(module).values():
                    if inspect.isfunction(obj):
                        code_paths.add(obj.__code__.co_filename)
                    elif inspect.isclass(obj):
                        for member in vars(obj).values():
                            if inspect.isfunction(member):
                                code_paths.add(member.__code__.co_filename)
            evidence["compatibility_overlays"][overlay.name] = {
                "path": str(overlay),
                "sha256": hashlib.sha256(overlay.read_bytes()).hexdigest(),
                "module_loaded": module is not None,
                "compiled_functions_from_overlay": str(overlay) in code_paths,
            }
        (RUN / f"loaded-artifacts-dp{self.vllm_config.parallel_config.data_parallel_rank}.json").write_text(
            json.dumps(evidence, indent=2)
        )
        result = {
            "enable_sparse_li_c8": c.enable_sparse_li_c8,
            "enable_sparse_sfa_c8": c.enable_sparse_sfa_c8,
            "dp_rank": self.vllm_config.parallel_config.data_parallel_rank,
            "indexer_layers": rows,
        }
        (RUN / f"runtime-c8-dp{result['dp_rank']}.json").write_text(json.dumps(result, indent=2))
        print("DSA_RUNTIME_LI_C8_VERIFIED", result["dp_rank"], flush=True)

    cls.register_kv_caches = register
    original_start = cls.start_load_kv

    def start(self, metadata):
        if any(req.req_id not in getattr(self, "_staged_restored", set()) for req in metadata.requests):
            control = read_control()
            self._benchmark_local_bs = control["bs"]
            self._benchmark_round = control["label"]
        return original_start(self, metadata)

    cls.start_load_kv = start
    original_finished = cls.get_finished

    def finished(self, finished_req_ids=None):
        ready = getattr(self, "_staged_ready", set())
        bs = self._benchmark_local_bs
        if ready and len(ready) < bs:
            return set(), set()
        if ready:
            assert len(ready) == bs, len(ready)
            if self._benchmark_round.startswith("bs"):
                parallel = self.vllm_config.parallel_config
                folder = RUN / "ready" / self._benchmark_round
                folder.mkdir(parents=True, exist_ok=True)
                marker = folder / f"dp{parallel.data_parallel_rank}"
                if not marker.exists():
                    marker.touch()
                # Keep polling so workers can still participate in EP dummy
                # forwards while other DPs finish restoring their snapshots.
                if getattr(self, "_dp16_ready_label", None) != self._benchmark_round and not dp16_ready(
                    self._benchmark_round, parallel.data_parallel_rank
                ):
                    return set(), set()
                self._dp16_ready_label = self._benchmark_round
        return original_finished(self, finished_req_ids)

    cls.get_finished = finished


restore.patch = patch
restore.install()

head_weight_compare.install()


graph_audit.install()
