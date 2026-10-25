"""Experiment-only FP8 cache support; weight conversion stays in the original source."""

import importlib.abc
import importlib.machinery
import sys
from pathlib import Path

ROOT = Path(__file__).parent / "source_overrides"


class Loader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        source = ROOT / (module.__name__ + ".py")
        exec(compile(source.read_text(), str(source), "exec"), module.__dict__)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        source = ROOT / (fullname + ".py")
        if not source.exists():
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = Loader()
        return spec


sys.meta_path.insert(0, Finder())
