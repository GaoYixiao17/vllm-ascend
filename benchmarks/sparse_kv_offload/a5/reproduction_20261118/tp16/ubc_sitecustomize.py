"""Replay genuine Prefill snapshots through the existing KVIO ingress protocol.

Only the benchmark producer is replaced by a frozen Prefill recording. Receiver
allocation, NPU remote PUT/GET, lookup, Attention and sampling remain unchanged.
"""

import hashlib
import importlib.abc
import importlib.machinery
import json
import re
import sys
import threading
import time
import uuid
from pathlib import Path

ROOT = Path("/tmp/kvio-tp16-20261118")
RUN = ROOT / "ubc"
SNAPSHOT_ROOT = ROOT / "capture"
TARGET = "vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_worker"
sys.path.insert(0, "/mnt/sfs_turbo/kvio/vllm-ascend-tp16")


def record(worker, event, **fields):
    with (RUN / f"storage-rank{worker.tp_rank}.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(event=event, time=time.time(), **fields)) + "\n")


def patch(module):
    import torch
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_protocol import VERSION
    from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.kvio_pd_transport import Sender

    cls = module.KVIOPDConsumerWorker
    register, start, finished = cls.register_kv_caches, cls.start_load_kv, cls.get_finished

    def registered(self, caches):
        result = register(self, caches)
        SNAPSHOT = SNAPSHOT_ROOT / f"rank{self.tp_rank}"
        manifest = json.loads((SNAPSHOT / "manifest.json").read_text())
        assert manifest["tp_rank"] == self.tp_rank
        assert manifest["prompt_tokens"] == 4096 and len(manifest["layers"]) == 11
        self._frozen_components = {}
        for layer in manifest["layers"]:
            path = SNAPSHOT_ROOT / "rank0" / layer["file"]
            reference = json.loads((SNAPSHOT_ROOT / "rank0/manifest.json").read_text())
            reference = next(x for x in reference["layers"] if x["layer"] == layer["layer"])
            assert reference["components"] == layer["components"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == reference["file_sha256"]
            data = torch.load(path, map_location="cpu", weights_only=True)
            number = re.search(r"layers\.(\d+)", layer["layer"])[1]
            for name, tensor in data.items():
                key = (number, name)
                if key not in self._components:
                    continue
                payload = tensor.contiguous().view(torch.uint8).numpy().tobytes()
                component = self._components[key]
                assert hashlib.sha256(payload).hexdigest() == layer["components"][name]["sha256"]
                assert str(tensor.dtype) == str(component.tensor.dtype), (key, tensor.dtype, component.tensor.dtype)
                assert len(payload) == 4096 * component.token_bytes
                assert layer["components"][name]["external_block_size"] == component.block_size
                self._frozen_components[key] = payload
        assert self._frozen_components.keys() == self._components.keys()
        self._frozen_started = set()
        backend = self.offload_manager._get_storage_backend()
        assert type(backend).__name__ == "UrmaKVBackend"
        assert type(self._native_backend.primitive.runtime).__name__ == "UbcRuntimeAdapter"
        record(
            self,
            "registered",
            backend=type(backend).__name__,
            runtime=type(self._native_backend.primitive.runtime).__name__,
            components=sorted("/".join(k) for k in self._components),
            storage_identity=self._native_backend.audit_identity,
        )
        return result

    def feed(self, external, generation):
        try:
            sender = Sender(timeout_ms=300000, max_payload_bytes=self._chunk_bytes)
            producer_session = uuid.uuid4().hex
            base = dict(
                version=VERSION, request_id=external, generation=generation, tp_rank=self.tp_rank, tp_size=self.tp_size
            )
            opened = sender.send(
                self.endpoint,
                dict(
                    base,
                    op="open",
                    session=producer_session,
                    layer="",
                    component="",
                    seq=0,
                    layout_fingerprint=self.layout_fingerprint,
                ),
            )
            assert not opened.get("pending")
            receiver_session = opened["receiver_session"]
            for (layer, name), component in self._components.items():
                source = self._frozen_components[layer, name]
                position, sequence = 0, 0
                while position < 4096:
                    count = min(
                        4096 - position,
                        component.block_size - position % component.block_size,
                        self._chunk_bytes // component.token_bytes,
                    )
                    assert count > 0
                    end = position + count
                    payload = source[position * component.token_bytes : end * component.token_bytes]
                    header = dict(
                        base,
                        op="data",
                        session=receiver_session,
                        producer_session=producer_session,
                        layer=layer,
                        component=name,
                        seq=sequence,
                        start_token=position,
                        end_token=end,
                        dtype=str(component.tensor.dtype),
                        token_bytes=component.token_bytes,
                        final=end == 4096,
                    )
                    sender.send(self.endpoint, header, payload)
                    position, sequence = end, sequence + 1
            record(self, "snapshot_sent", request=external, generation=generation)
        except Exception as error:
            self._failure = error
            record(self, "snapshot_failed", error=repr(error))

    def started(self, metadata):
        result = start(self, metadata)
        for request in getattr(metadata, "requests", []):
            external = module.get_external_request_id(request.req_id)
            key = (external, request.kvio_generation)
            if key not in self._frozen_started:
                assert request.num_tokens == 4096
                self._frozen_started.add(key)
                threading.Thread(target=feed, args=(self, *key), daemon=True).start()
        return result

    def completed(self, finished_req_ids=None):
        result = finished(self, finished_req_ids)
        if finished_req_ids or result[1]:
            record(
                self,
                "boundary",
                finished=sorted(finished_req_ids or []),
                ready=sorted(result[1]),
                transport=self.audit_state(),
                stats=self._native_backend.stats,
            )
        return result

    cls.register_kv_caches = registered
    cls.start_load_kv = started
    cls.get_finished = completed


class Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        patch(module)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == TARGET:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec and spec.loader:
                spec.loader = Loader(spec.loader)
            return spec


sys.meta_path.insert(0, Finder())
