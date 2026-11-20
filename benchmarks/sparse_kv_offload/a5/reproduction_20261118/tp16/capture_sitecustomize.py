"""Isolated acceptance hook: save computed Prefill KV for the staged replay."""

import hashlib
import importlib.abc
import importlib.machinery
import json
import sys
from pathlib import Path

ROOT = Path("/tmp/kvio-tp16-20261118/capture")
REPO = Path("/mnt/sfs_turbo/kvio/vllm-ascend-tp16")
sys.path.insert(0, str(REPO))
TARGETS = {"vllm_ascend.worker.worker", "vllm_ascend.worker.model_runner_v1"}


def patch(module):
    assert Path(module.__file__).is_relative_to(REPO), module.__file__
    print("TP16_SOURCE", module.__file__, flush=True)
    if module.__name__.endswith("model_runner_v1"):
        cls = module.NPUModelRunner
        original = cls._reshape_kv_cache_tensors

        def reshape(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            self._capture_kv = result
            return result

        cls._reshape_kv_cache_tensors = reshape
        return
    cls = module.NPUWorker
    execute = cls.execute_model
    sample = cls.sample_tokens

    def wrapped_execute(self, scheduler_output, *args, **kwargs):
        self._capture_scheduled = scheduler_output.num_scheduled_tokens.copy()
        result = execute(self, scheduler_output, *args, **kwargs)
        self._capture_candidates = []
        runner = self.model_runner
        for req_id, count in self._capture_scheduled.items():
            req = runner.requests.get(req_id)
            if req is not None and req.num_prompt_tokens == 4096 and req.num_computed_tokens + count >= 4096:
                self._capture_candidates.append(req)
        return result

    def wrapped_sample(self, *args, **kwargs):
        result = sample(self, *args, **kwargs)
        if not getattr(self, "_capture_saved", False) and getattr(self, "_capture_candidates", []):
            save(self, self._capture_candidates[0])
            self._capture_saved = True
        return result

    cls.execute_model = wrapped_execute
    cls.sample_tokens = wrapped_sample


def save(worker, req):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank

    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import infer_sfa_component_group_ids

    torch.npu.synchronize()
    runner = worker.model_runner
    rank = get_tensor_model_parallel_rank()
    folder = ROOT / f"rank{rank}"
    folder.mkdir(parents=True, exist_ok=True)
    config = runner.kv_cache_config
    groups = infer_sfa_component_group_ids(config)
    caches = runner._capture_kv
    indexer_by_layer = {int(n.split(".layers.")[1].split(".")[0]): n for n in caches if "indexer" in n}
    (folder / "cache-inventory.json").write_text(
        json.dumps(
            {
                n: [
                    {"shape": list(t.shape), "dtype": str(t.dtype)}
                    for t in (v if isinstance(v, (tuple, list)) else (v,))
                ]
                for n, v in caches.items()
            },
            indent=2,
        )
    )
    layers = []
    for name in caches:
        if "indexer" in name:
            continue
        tensors = caches[name]
        tensors = tensors if isinstance(tensors, (tuple, list)) else (tensors,)
        entries = {"k": tensors[0]}
        if len(tensors) > 1 and tensors[1].numel():
            entries["v"] = tensors[1]
        index_name = indexer_by_layer.get(int(name.split(".layers.")[1].split(".")[0]))
        if index_name in caches:
            values = caches[index_name]
            values = values if isinstance(values, (tuple, list)) else (values,)
            entries["indexer"] = values[0]
            if len(values) > 1:
                entries["scale"] = values[1]
        payload, components = {}, {}
        for key, tensor in entries.items():
            group = groups[0 if key in ("k", "v") else 1]
            external = config.kv_cache_groups[group].kv_cache_spec.block_size
            scale = tensor.shape[0] // config.num_blocks
            count = 4096 // external
            ids = req.block_ids[group][:count]
            assert len(ids) == count, (name, key, len(ids), count)
            rows = [block * scale + offset for block in ids for offset in range(scale)]
            index = torch.tensor(rows, dtype=torch.int64, device=tensor.device)
            data = tensor.view(torch.uint8).index_select(0, index).cpu().contiguous().view(tensor.dtype)
            digest = hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()
            payload[key] = data
            components[key] = dict(
                external_block_size=external, scale=scale, shape=list(data.shape), dtype=str(data.dtype), sha256=digest
            )
        filename = f"layer{len(layers):03d}.pt"
        if rank == 0:
            torch.save(payload, folder / filename)
            file_hash = hashlib.sha256((folder / filename).read_bytes()).hexdigest()
        else:
            file_hash = None
        layers.append(dict(layer=name, file=filename, file_sha256=file_hash, components=components))
    assert len(layers) == 11, len(layers)
    indexer_count = sum("indexer" in x["components"] for x in layers)
    assert indexer_count == len(indexer_by_layer) and indexer_count > 0, (
        "Incomplete indexer KV",
        indexer_count,
        len(indexer_by_layer),
    )
    manifest = dict(
        prompt_tokens=4096,
        tp_rank=rank,
        layers=layers,
        source="real Prefill with ten-main-layer GLM-5.2 MXFP4 FP8 KV",
        request_id=req.req_id,
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("REAL_KV_CAPTURE_COMPLETE", rank, len(layers), flush=True)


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
        if fullname not in TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec and spec.loader:
            spec.loader = Loader(spec.loader)
        return spec


sys.meta_path.insert(0, Finder())
