# SPDX-License-Identifier: Apache-2.0
"""Keep query-length pointers stable across partial Decode batches."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def adapter(monkeypatch):
    def jit(fn=None, **_kwargs):
        return fn if fn is not None else lambda wrapped: wrapped

    fake_triton = SimpleNamespace(
        jit=jit,
        cdiv=lambda value, divisor: (value + divisor - 1) // divisor,
        next_power_of_2=lambda value: 1 << (value - 1).bit_length(),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.triton_utils",
        SimpleNamespace(triton=fake_triton, tl=SimpleNamespace(constexpr=object())),
    )
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/sparse_offload_plan.py"
    spec = importlib.util.spec_from_file_location("resident_alignment_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class NoopKernel:
        def __getitem__(self, _grid):
            return lambda *_args, **_kwargs: None

    module._resident_plan_inputs = NoopKernel()
    return module


@pytest.mark.parametrize("rows", [1, 2, 3, 4, 15, 16, 31, 60, 61, 62, 63, 64, 65])
def test_partial_batches_keep_both_length_pointers_aligned(adapter, rows):
    topk = torch.empty((rows, 2048), dtype=torch.int32)
    membership = torch.empty((rows, 1, 2096), dtype=torch.int16)
    pools = torch.empty((128, 64), dtype=torch.int32)
    _, _, query, key = adapter.resident_plan_inputs(topk, membership, pools, 2080)

    # Alignment enters the Triton JIT specialization key. Both outputs must
    # retain the same alignment class when the last request has <4 tokens.
    assert query.data_ptr() % 16 == key.data_ptr() % 16 == 0
    assert query.shape == key.shape == (rows,)
    assert query.dtype == key.dtype == torch.int32
    assert query.is_contiguous() and key.is_contiguous()
    query.fill_(7)
    key.fill_(9)
    assert torch.all(query == 7) and torch.all(key == 9)


@pytest.mark.parametrize(
    "filename,kernel_name,dimensions",
    [
        (
            "sparse_offload_plan.py",
            "_prepare_positions_and_prolog_slots",
            [
                dict(TOKENS=64, ACTUAL=n, COPY=64, MAPPED=n, REQUESTS=(n + 3) // 4)
                for n in [64, 63, 62, 61, 60, 31, 16, 15, 7, 4, 3, 2, 1, 0]
            ],
        ),
        ("kvio_graph.py", "_guard_attention_output", [dict(N=n) for n in [393216, 387072, 16, 3, 2, 1, 0]]),
        ("sparse_offload_plan.py", "_prepare_tail_pages", [dict(TASKS=n * 2) for n in range(17)]),
        ("rope.py", "_triton_rope_siso", [dict(num_tokens=n) for n in [64, 52, 48, 16, 13, 4, 3, 2, 1, 0]]),
    ],
)
def test_tail_sizes_share_the_real_triton_binding_key(monkeypatch, filename, kernel_name, dimensions):
    triton = pytest.importorskip("triton")
    language = pytest.importorskip("triton.language")
    ascend = pytest.importorskip("triton.backends.ascend.compiler")
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", SimpleNamespace(triton=triton, tl=language))
    if filename == "rope.py":
        monkeypatch.setitem(
            sys.modules,
            "vllm_ascend.ops.triton.triton_utils",
            SimpleNamespace(get_vectorcore_num=lambda: 48, get_ub_size_bytes=lambda: 192 * 1024),
        )
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton" / filename
    spec = importlib.util.spec_from_file_location("dynamic_scalar_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = getattr(module, kernel_name)
    attributes = ascend.AscendBackend.compute_spec_key.__globals__["AttrsDescriptor"]
    kernel.create_binder(SimpleNamespace(compute_spec_key=lambda arg, align: attributes.get_property_key(arg, align)))
    tensor = torch.empty(64, dtype=torch.int32)
    constants = dict(
        WIDTH=4,
        STRIDE=2048,
        POOLS=16,
        PAGE=128,
        MAIN=True,
        ADVANCE=False,
        MAX_POSITION=0,
        BLOCK=128,
        NATIVE=True,
        DIRECT=True,
        BYTES=1,
        CAPACITY=32,
        HOST_PAGES=600,
        DIM=1,
        TABLE_WIDTH=513,
        TABLE_STRIDE=513,
        PUBLISH=True,
    )
    signatures = set()
    for size in dimensions:
        arguments = [
            size.get(param.name, constants.get(param.name, 1) if param.is_constexpr else tensor)
            for param in kernel.params
        ]
        bound = kernel.binder(*arguments)
        signatures.add(repr(bound[1:3]))
    # This calls the actual backend's specialization logic on CPU tensors,
    # without asking the runtime for an NPU device or compiling any kernel.
    assert len(signatures) == 1


def test_empty_tail_batch_does_not_prepare_arguments_or_launch(adapter):
    metadata = SimpleNamespace(num_decodes=0, cum_query_lens=torch.empty(0))
    # Empty ranks may not own a payload tensor or mapped Host address.
    assert (
        adapter.prepare_tail_pages(None, None, metadata, None, None, None, None, None, None, None, None, 128, True)
        is None
    )


def test_writeback_tail_sizes_reuse_the_persistent_pool_capacity(monkeypatch):
    triton = pytest.importorskip("triton")
    language = pytest.importorskip("triton.language")
    ascend = pytest.importorskip("triton.backends.ascend.compiler")
    monkeypatch.setitem(sys.modules, "vllm.triton_utils", SimpleNamespace(triton=triton, tl=language))
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.kvio_graph", SimpleNamespace(latch_submission_error=lambda *_: None)
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.triton.storage_block",
        SimpleNamespace(accepted_prefix=lambda *_: None, completed_block=lambda *_: None),
    )
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/triton/kvio_writeback.py"
    spec = importlib.util.spec_from_file_location("writeback_capacity_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    kernel = module._plan_writeback
    attributes = ascend.AscendBackend.compute_spec_key.__globals__["AttrsDescriptor"]
    kernel.create_binder(SimpleNamespace(compute_spec_key=lambda arg, align: attributes.get_property_key(arg, align)))
    signatures = set()

    class Capture:
        def __getitem__(self, _grid):
            def bind(*args):
                signatures.add(repr(kernel.binder(*args)[1:3]))

            return bind

    module._plan_writeback = Capture()
    vector = torch.empty(32, dtype=torch.int64)
    workspace = SimpleNamespace(
        io_nums=vector,
        mr_ids=vector,
        mr_offsets=vector,
        block_lengths=vector,
        error_code=vector,
        remote_offsets=vector,
    )
    geometry = torch.empty((2, 6), dtype=torch.int64)
    snapshot = torch.empty((32, 3), dtype=torch.int64)
    sampled = torch.empty((16, 4), dtype=torch.int32)
    for count in [16, 15, 9, 8, 7, 4, 3, 2, 1, 0]:
        module.plan_writeback(
            geometry,
            snapshot,
            vector,
            vector,
            vector,
            vector,
            vector,
            vector,
            sampled[:count],
            workspace,
            16,
            1,
            128,
            count,
        )
    assert len(signatures) == 1
