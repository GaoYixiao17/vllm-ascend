# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import importlib.abc
import importlib.machinery
import json
import sys

from benchmark_paths import RUN

TARGET = "vllm_ascend.worker.worker"


def patch(module):
    import profile_hook

    profile_hook.patch(module)
    cls = module.NPUWorker
    original = cls.execute_model

    def execute(self, scheduler_output, *args, **kwargs):
        if self.parallel_config.data_parallel_rank == 0 and scheduler_output.scheduled_new_reqs:
            control = json.loads((RUN / "control.json").read_text())
            if control["label"].endswith("-r0") and control["label"] != getattr(self, "_exact_audit_label", None):
                self._exact_audit_label = control["label"]
                runner = self.model_runner
                previous = runner._determine_batch_execution_and_padding
                bs = control["bs"]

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
