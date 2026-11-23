# SPDX-License-Identifier: Apache-2.0
"""Optional admission barrier and DP0 profiler for a single BS16 replay."""

import importlib.abc
import importlib.machinery
import json
import sys
from pathlib import Path

root = Path.cwd()
targets = {
    "vllm_ascend.worker.worker",
    "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.urma_model",
    "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.worker",
}


def patch(module):
    if module.__name__.endswith(".urma_model"):
        cls = module.UrmaModelStorage
        init, put = cls.__init__, cls.put_snapshot_blocks

        def initialize(self, manager, caches):
            init(self, manager, caches)
            rank = manager.vllm_config.parallel_config.data_parallel_rank
            self._evidence = root / f"loopback-rank{rank}.json"
            opts = self._pool_options
            self._evidence.write_text(
                json.dumps(
                    dict(
                        rank=rank,
                        device=opts["device_name"],
                        endpoint=opts["endpoint"],
                        arena_bytes=self.arena_bytes,
                        remote_end=opts["remote_bytes"],
                    )
                )
            )

        def restore(self, layer, plane, ids, payload):
            result = put(self, layer, plane, ids, payload)
            if not hasattr(self, "_first_write_checked"):
                self._first_write_checked = True
                evidence = json.loads(self._evidence.read_text())
                evidence.update(checked_urma_write_bytes=payload.numel() * payload.element_size())
                self._evidence.write_text(json.dumps(evidence))
            return result

        cls.__init__, cls.put_snapshot_blocks = initialize, restore
        return
    if module.__name__ == "vllm_ascend.worker.worker":
        import profile_hook

        profile_hook.patch(module)
        return

    cls = module.SFAPDRD2HConsumerWorker
    original = cls.get_finished

    def finished(self, completed=None):
        sending, ready = original(self, completed)
        if self._snapshot_restore is None:
            return sending, ready
        pending = getattr(self, "_benchmark_restore_pending", None)
        if pending is None:
            pending = self._benchmark_restore_pending = set()
        pending.update(ready)
        pending.difference_update(completed or ())
        if not pending:
            return sending, set()
        control = json.loads((root / "control.json").read_text())
        gate = root / control["label"] / "ready"
        rank = self.vllm_config.parallel_config.data_parallel_rank
        if len(pending) == control["bs"]:
            (gate / str(rank)).touch()
        if all((gate / str(i)).is_file() for i in range(8)):
            self._benchmark_restore_pending = set()
            return sending, pending
        return sending, set()

    cls.get_finished = finished


class Loader(importlib.abc.Loader):
    def __init__(self, base):
        self.base = base

    def create_module(self, spec):
        return self.base.create_module(spec)

    def exec_module(self, module):
        self.base.exec_module(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name in targets:
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec and spec.loader:
                spec.loader = Loader(spec.loader)
                return spec


if (root / "control.json").is_file():
    sys.meta_path.insert(0, Finder())
