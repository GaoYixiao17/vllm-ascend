# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
import importlib.abc
import importlib.machinery
import json
import sys

from benchmark_paths import RUN
from dp16_coord_client import read_control

TARGET = "vllm_ascend.worker.worker"


def patch(module):
    import profile_hook

    profile_hook.patch(module)
    cls = module.NPUWorker
    original = cls.execute_model

    def execute(self, scheduler_output, *args, **kwargs):
        if self.parallel_config.data_parallel_rank == 0 and scheduler_output.scheduled_new_reqs:
            control = read_control()
            if control["label"].endswith("-r0") and control["label"] != getattr(self, "_exact_audit_label", None):
                self._exact_audit_label = control["label"]
                runner = self.model_runner
                previous = runner._determine_batch_execution_and_padding
                bs = control["bs"]

                candidates = []

                def determine(*a, **kw):
                    result = previous(*a, **kw)
                    tokens = kw.get("num_tokens", a[0] if a else None)
                    reqs = kw.get("num_reqs", a[1] if len(a) > 1 else None)
                    if tokens == 4 * bs and reqs == bs and not kw.get("force_eager", False):
                        mode, desc = result[:2]
                        record = dict(
                            bs=bs,
                            actual_tokens=tokens,
                            actual_requests=reqs,
                            graph_mode=str(mode),
                            graph_tokens=desc.num_tokens,
                            graph_requests=desc.num_reqs,
                            capture_sizes=self.vllm_config.compilation_config.cudagraph_capture_sizes,
                            phase="warmup; observer removed before measured rounds",
                        )
                        record["max_scheduled_tokens"] = int(
                            kw.get("max_num_scheduled_tokens", a[3] if len(a) > 3 else 0)
                        )
                        record["scheduled_tokens"] = (
                            kw.get("num_scheduled_tokens_np", a[2] if len(a) > 2 else None)
                        ).tolist()
                        record["computed_tokens"] = runner.input_batch.num_computed_tokens_cpu[:reqs].tolist()
                        dp_tokens = result[3]
                        record["dp_padded_tokens"] = dp_tokens.cpu().tolist() if dp_tokens is not None else None
                        candidates.append(record)
                        (RUN / f"graph-warmup-candidates-bs{bs}-dp0.json").write_text(json.dumps(candidates, indent=2))
                        if "FULL" not in str(mode):
                            return result
                        record["observed_candidate_count"] = len(candidates)
                        (RUN / f"graph-bs{bs}-dp0.json").write_text(json.dumps(record, indent=2))
                        print("DSA_EXACT_GRAPH_AUDIT", json.dumps(record), flush=True)
                        runner._determine_batch_execution_and_padding = previous
                    return result

                runner._determine_batch_execution_and_padding = determine
        return original(self, scheduler_output, *args, **kwargs)

    cls.execute_model = execute


class Loader(importlib.abc.Loader):
    def __init__(self, base):
        self.base = base

    def create_module(self, spec):
        return self.base.create_module(spec)

    def exec_module(self, module):
        self.base.exec_module(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = Loader(spec.loader)
        return spec


def install():
    sys.meta_path.insert(0, Finder())
    if TARGET in sys.modules:
        patch(sys.modules[TARGET])
