"""Experiment-only SSE send timestamp, inserted after normal JSON serialization."""

import importlib.abc
import importlib.machinery
import sys
import time

TARGET = "vllm.entrypoints.openai.chat_completion.protocol"


def patch(m):
    c = m.ChatCompletionStreamResponse
    if getattr(c, "_benchmark_stamped", False):
        return
    original = c.model_dump_json

    def dump(self, *a, **kw):
        value = original(self, *a, **kw)
        assert value.endswith("}")
        return value[:-1] + ',"benchmark_emit_ns":' + str(time.perf_counter_ns()) + "}"

    c.model_dump_json = dump
    c._benchmark_stamped = True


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
        s = importlib.machinery.PathFinder.find_spec(fullname, path)
        if s and s.loader:
            s.loader = Loader(s.loader)
        return s


sys.meta_path.insert(0, Finder())
if TARGET in sys.modules:
    patch(sys.modules[TARGET])
