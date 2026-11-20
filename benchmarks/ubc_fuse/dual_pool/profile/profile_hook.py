# SPDX-License-Identifier: Apache-2.0
"""Collect only DP0 at full DP8 BS16 Decode, including the MTP sampling RPC."""

import json
import time
from pathlib import Path

RUN = Path.cwd()


def patch(module):
    cls = module.NPUWorker
    execute = cls.execute_model
    sample = cls.sample_tokens

    def execute_one(self, scheduler_output, *args, **kwargs):
        if self.parallel_config.data_parallel_rank != 0:
            return execute(self, scheduler_output, *args, **kwargs)
        control_file = RUN / "control.json"
        if not control_file.is_file() or not json.loads(control_file.read_text()).get("profile"):
            return execute(self, scheduler_output, *args, **kwargs)
        valid = (
            scheduler_output.total_num_scheduled_tokens == 64
            and len(scheduler_output.num_scheduled_tokens) == 16
            and not scheduler_output.scheduled_new_reqs
            and all(len(ids) == 3 for ids in scheduler_output.scheduled_spec_decode_tokens.values())
            and len(scheduler_output.scheduled_spec_decode_tokens) == 16
        )
        if not valid:
            return execute(self, scheduler_output, *args, **kwargs)
        import torch

        step = getattr(self, "_dp8_profile_step", 0) + 1
        self._dp8_profile_step = step
        if step == 12:
            import torch_npu

            folder = RUN / "profile-bs16" / "profile" / "dp0"
            folder.mkdir(parents=True, exist_ok=True)
            self._dp8_profile_path = folder
            self._dp8_profiler = torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
                record_shapes=False,
                with_stack=False,
                profile_memory=False,
                experimental_config=torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    data_simplification=False,
                ),
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                    str(folder), worker_name="dp0", analyse_flag=False
                ),
            )
            self._dp8_profiler.start()
            print("DP8_PROFILE_START", step, flush=True)
        if getattr(self, "_dp8_profiler", None) is None:
            return execute(self, scheduler_output, *args, **kwargs)
        self._dp8_profile_this_step = step
        with torch.profiler.record_function(f"DP8_TARGET_GRAPH_{step}"):
            return execute(self, scheduler_output, *args, **kwargs)

    def sample_one(self, *args, **kwargs):
        step = getattr(self, "_dp8_profile_this_step", None)
        if step is None:
            return sample(self, *args, **kwargs)
        import torch

        with torch.profiler.record_function(f"DP8_MTP_SAMPLE_{step}"):
            result = sample(self, *args, **kwargs)
        self._dp8_profile_this_step = None
        self._dp8_profiler.step()
        folder = self._dp8_profile_path
        with (folder / "steps.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(step=step, scheduled_tokens=64, requests=16, unix=time.time())) + "\n")
        if step == 19:
            self._dp8_profiler.stop()
            self._dp8_profiler = None
            (folder / "collection.done").touch()
            print("DP8_PROFILE_DONE", step, flush=True)
        return result

    cls.execute_model = execute_one
    cls.sample_tokens = sample_one
