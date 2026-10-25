# ruff: noqa: E402
# Experiment hooks must install before loading the engine modules.
from dp16_coord_client import read_control

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Temporary full-model profiling hook; parsed offline by a non-daemon parent."""

import importlib.abc
import importlib.machinery
import json
import sys
import time

from benchmark_paths import RUN

TARGET = "vllm_ascend.worker.worker"


def patch(module):
    cls = module.NPUWorker
    original = cls.execute_model

    def execute(self, scheduler_output, *args, **kwargs):
        rank = self.parallel_config.data_parallel_rank
        if not hasattr(self, "_benchmark_control") or scheduler_output.scheduled_new_reqs:
            control = read_control()
            if control != getattr(self, "_benchmark_control", None):
                assert getattr(self, "_benchmark_profiler", None) is None
                self._benchmark_control = control
                self._benchmark_profile_step = 0
        control = self._benchmark_control
        selected = rank in control.get("profile_ranks", [0])
        valid = (
            control["profile"]
            and scheduler_output.total_num_scheduled_tokens == 4 * control["bs"]
            and len(scheduler_output.num_scheduled_tokens) == control["bs"]
        )
        step = self._benchmark_profile_step + int(valid)
        self._benchmark_profile_step = step
        folder = RUN / control["label"] / "profile" / f"dp{rank}"
        if selected and valid and step == 25:
            import torch_npu

            folder.mkdir(parents=True, exist_ok=True)
            profiler = torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                record_shapes=False,
                with_stack=False,
                profile_memory=False,
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    data_simplification=False,
                ),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                    str(folder), worker_name=f"dp{rank}", analyse_flag=False
                ),
            )
            profiler.start()
            self._benchmark_profiler = profiler
        # Recreate the outer graph with profiling active so CANN records its
        # task metadata. All DP ranks recapture the same EP collective schedule.
        monitor = None
        if valid and step == 25:
            import torch
            from vllm.compilation import monitor

            from vllm_ascend.compilation.acl_graph import ACLGraphWrapper, _acl_graph_wrappers

            torch.npu.synchronize()
            self._benchmark_old_graph_entries = [(w, w.concrete_aclgraph_entries) for w in list(_acl_graph_wrappers)]
            for wrapper in list(_acl_graph_wrappers):
                wrapper.concrete_aclgraph_entries = {}
            previous_graph_call = ACLGraphWrapper.__call__

            def capture_then_execute(wrapper, *a, **kw):
                empty = not wrapper.concrete_aclgraph_entries
                output = previous_graph_call(wrapper, *a, **kw)
                if empty and wrapper.concrete_aclgraph_entries:
                    output = previous_graph_call(wrapper, *a, **kw)
                return output

            ACLGraphWrapper.__call__ = capture_then_execute
            previous_capture = monitor.cudagraph_capturing_enabled
            monitor.set_cudagraph_capturing_enabled(True)
            print("DSA_PROFILE_RECAPTURE", rank, len(self._benchmark_old_graph_entries), flush=True)
        profiler = getattr(self, "_benchmark_profiler", None)
        if profiler is not None:
            import torch

            with torch.profiler.record_function(f"DSA_FULL_STEP_{step}"):
                result = original(self, scheduler_output, *args, **kwargs)
            profiler.step()
            with (folder / "steps.jsonl").open("a") as output:
                output.write(
                    json.dumps(
                        {
                            "step": step,
                            "scheduled": scheduler_output.total_num_scheduled_tokens,
                            "requests": len(scheduler_output.num_scheduled_tokens),
                            "time": time.time(),
                        }
                    )
                    + "\n"
                )
        else:
            result = original(self, scheduler_output, *args, **kwargs)
        if monitor is not None:
            for wrapper, previous_entries in self._benchmark_old_graph_entries:
                for descriptor, entry in previous_entries.items():
                    wrapper.concrete_aclgraph_entries.setdefault(descriptor, entry)
            ACLGraphWrapper.__call__ = previous_graph_call
            monitor.set_cudagraph_capturing_enabled(previous_capture)
        if valid and step == 40 and profiler is not None:
            profiler.stop()
            self._benchmark_profiler = None
            (folder / "collection.done").write_text("done")
        return result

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
