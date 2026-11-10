"""Isolated acceptance hook: save computed Prefill KV for the staged replay."""

import importlib.abc
import importlib.machinery
import json
import sys
from pathlib import Path

ROOT = Path("/workspace/mxfp4-offload/capture")
TARGETS = {"vllm_ascend.worker.worker", "vllm_ascend.worker.model_runner_v1"}


def patch(module):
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
            if req is not None and req.num_prompt_tokens == 65536 and req.num_computed_tokens + count >= 65536:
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

    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.protocol import (
        infer_sfa_component_group_ids,
    )
    from vllm_ascend.distributed.kv_transfer.utils.kvio_transfer_engine import (
        KVIO_INDEXER_LAYER_OFFSET,
        KVIOTransferEngine,
    )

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

    # ---- Collect main K/V tensors and indexer tensors per layer ----
    main_layers = []          # list of (layer_name, layer_idx, (k_tensor, v_tensor), block_size, block_ids)
    indexer_layers = []       # list of (layer_name, layer_idx, indexer_tensor, block_size, block_ids, scale_tensor)
    for name in caches:
        if "indexer" in name:
            continue
        layer_idx = int(name.split(".layers.")[1].split(".")[0])
        tensors = caches[name]
        tensors = tensors if isinstance(tensors, (tuple, list)) else (tensors,)
        k_tensor = tensors[0]
        v_tensor = tensors[1] if len(tensors) > 1 and tensors[1].numel() else None
        main_group = groups[0]
        main_block_size = config.kv_cache_groups[main_group].kv_cache_spec.block_size
        main_count = 65536 // main_block_size
        main_ids = list(req.block_ids[main_group][:main_count])
        assert len(main_ids) == main_count, (name, len(main_ids), main_count)
        planes = (k_tensor, v_tensor) if v_tensor is not None else (k_tensor,)
        main_layers.append((name, layer_idx, planes, main_block_size, main_ids))

        index_name = indexer_by_layer.get(layer_idx)
        if index_name in caches:
            values = caches[index_name]
            values = values if isinstance(values, (tuple, list)) else (values,)
            indexer_tensor = values[0]
            scale_tensor = values[1] if len(values) > 1 else None
            indexer_group = groups[1]
            indexer_block_size = config.kv_cache_groups[indexer_group].kv_cache_spec.block_size
            indexer_count = 65536 // indexer_block_size
            indexer_ids = list(req.block_ids[indexer_group][:indexer_count])
            assert len(indexer_ids) == indexer_count, (name, len(indexer_ids), indexer_count)
            indexer_layers.append(
                (name, layer_idx, indexer_tensor, indexer_block_size, indexer_ids, scale_tensor)
            )

    # ---- PUT main K/V and indexer to remote storage via one NIDS UB engine ----
    # aiv_init is a process-wide singleton, so a second engine would skip
    # registration and its MRs would never reach the runtime. One engine covers
    # both; the runtime's single remote stride is the largest layer block.
    engine = KVIOTransferEngine(kvio_model_id=rank)
    for _name, layer_idx, planes, block_size, _ids in main_layers:
        engine.register_put_cache(
            layer_id=layer_idx, block_size=block_size, cache_planes=planes
        )
    for _name, layer_idx, indexer_tensor, block_size, _ids, scale_tensor in indexer_layers:
        planes = (indexer_tensor, scale_tensor) if scale_tensor is not None else (indexer_tensor,)
        engine.register_put_cache(
            layer_id=layer_idx + KVIO_INDEXER_LAYER_OFFSET,
            block_size=block_size,
            cache_planes=planes,
        )
    engine.finalize_registration()
    for _name, layer_idx, _planes, _block_size, ids in main_layers:
        block_ids_t = torch.tensor(ids, dtype=torch.int64, device=runner.device)
        engine.put_blocks(
            layer_id=layer_idx, storage_ids=block_ids_t.clone(), source_block_ids=block_ids_t
        )
    for _name, layer_idx, _tensor, _block_size, ids, _scale in indexer_layers:
        block_ids_t = torch.tensor(ids, dtype=torch.int64, device=runner.device)
        engine.put_blocks(
            layer_id=layer_idx + KVIO_INDEXER_LAYER_OFFSET,
            storage_ids=block_ids_t.clone(),
            source_block_ids=block_ids_t,
        )
    slot_map = engine.export_block_slots()
    engine.close()

    # ---- Write manifest with block_ids index (no .pt data files) ----
    layers = []
    for name, layer_idx, planes, block_size, ids in main_layers:
        components = {}
        k_tensor = planes[0]
        main_group = groups[0]
        external = config.kv_cache_groups[main_group].kv_cache_spec.block_size
        scale = k_tensor.shape[0] // config.num_blocks
        components["k"] = dict(
            external_block_size=external, scale=scale,
            shape=list(k_tensor.shape), dtype=str(k_tensor.dtype),
        )
        if len(planes) > 1:
            v_tensor = planes[1]
            components["v"] = dict(
                external_block_size=external, scale=v_tensor.shape[0] // config.num_blocks,
                shape=list(v_tensor.shape), dtype=str(v_tensor.dtype),
            )
        entry = dict(layer=name, block_ids=ids, components=components)
        # Attach indexer info to the same layer entry
        for _iname, _iidx, itensor, ibs, iids, iscale in indexer_layers:
            if _iidx == layer_idx:
                indexer_group = groups[1]
                iexternal = config.kv_cache_groups[indexer_group].kv_cache_spec.block_size
                iscale_factor = itensor.shape[0] // config.num_blocks
                components["indexer"] = dict(
                    external_block_size=iexternal, scale=iscale_factor,
                    shape=list(itensor.shape), dtype=str(itensor.dtype),
                )
                if iscale is not None:
                    components["scale"] = dict(
                        external_block_size=iexternal, scale=iscale.shape[0] // config.num_blocks,
                        shape=list(iscale.shape), dtype=str(iscale.dtype),
                    )
                entry["indexer_block_ids"] = iids
                break
        layers.append(entry)
    assert len(layers) == 79, len(layers)
    manifest = dict(
        prompt_tokens=65536,
        tp_rank=rank,
        layers=layers,
        source="real Prefill KV via NIDS UB put",
        request_id=req.req_id,
        storage_backend="kvio_ub",
        # Remote slots are process-local; the decoder must restore this exact
        # map instead of re-deriving it from its own call order.
        slot_map=slot_map,
        indexer_layer_offset=KVIO_INDEXER_LAYER_OFFSET,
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
