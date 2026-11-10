# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import json

import graph_audit
import head_weight_compare
import staged_kv_restore as restore
from benchmark_paths import BINDING_DIR, RUN

import vllm_ascend

if BINDING_DIR is not None:
    vllm_ascend.__path__.insert(0, str(BINDING_DIR))
original_patch = restore.patch


def patch(module):
    original_patch(module)
    if not module.__name__.endswith(".worker"):
        return
    cls = module.SFAPDRD2HConsumerWorker
    original_register = cls.register_kv_caches

    def register(self, kv_caches):
        original_register(self, kv_caches)
        self._benchmark_local_bs = json.loads((RUN / "control.json").read_text())["bs"]
        from vllm_ascend.ascend_config import get_ascend_config

        c = get_ascend_config()
        assert c.enable_sparse_li_c8 and c.enable_sparse_sfa_c8
        rows = []
        for i, name in enumerate(self._main_names):
            indexer = self._indexer_tensors[i]
            if indexer is not None:
                enabled = c.is_sparse_li_c8_layer(name)
                expected = ("torch.int8", "torch.float8_e4m3fn") if enabled else ("torch.bfloat16",)
                assert str(indexer.dtype) in expected, (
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
            control = json.loads((RUN / "control.json").read_text())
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
                if not all((folder / f"dp{rank}").is_file() for rank in range(parallel.data_parallel_size)):
                    return set(), set()
        return original_finished(self, finished_req_ids)

    cls.get_finished = finished


restore.patch = patch
restore.install()

head_weight_compare.install()


graph_audit.install()
