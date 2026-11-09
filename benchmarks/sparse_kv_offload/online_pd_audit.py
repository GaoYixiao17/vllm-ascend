# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Compose benchmark observers around the existing model runner import."""

import importlib.abc
import importlib.machinery
import sys

RUNNER_MODULE = "vllm_ascend.worker.model_runner_v1"


def install_runner_observer(observer):
    """Apply all enabled observers when the existing runner module loads."""
    if RUNNER_MODULE in sys.modules:
        observer(sys.modules[RUNNER_MODULE].NPUModelRunner)
        return
    for finder in sys.meta_path:
        callbacks = getattr(finder, "kvio_benchmark_runner_observers", None)
        if callbacks is not None:
            finder.kvio_benchmark_runner_observers = (*callbacks, observer)
            return

    class Loader(importlib.abc.Loader):
        def __init__(self, base, finder):
            self.base, self.finder = base, finder

        def create_module(self, spec):
            return self.base.create_module(spec)

        def exec_module(self, module):
            self.base.exec_module(module)
            for callback in self.finder.kvio_benchmark_runner_observers:
                callback(module.NPUModelRunner)

    class Finder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self.kvio_benchmark_runner_observers = (observer,)

        def find_spec(self, fullname, path=None, target=None):
            if fullname != RUNNER_MODULE:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec and spec.loader:
                spec.loader = Loader(spec.loader, self)
            return spec

    sys.meta_path.insert(0, Finder())


def formal_request_ids(rounds):
    identifiers = []
    for record in rounds:
        parent, choice = record.get("response_id"), record.get("choice_index")
        if not isinstance(parent, str) or not parent.startswith("cmpl-") or type(choice) is not int or choice < 0:
            raise ValueError("MTP acceptance requires each actual response ID and exact child choice index")
        identifiers.append(f"{parent}-{choice}")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Formal MTP request identities must be unique")
    return identifiers
