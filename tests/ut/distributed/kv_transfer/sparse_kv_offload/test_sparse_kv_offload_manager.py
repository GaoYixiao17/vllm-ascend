import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import dsa_plan_backend as plan_module
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload import (
    sparse_kv_offload_manager as manager_module,
)
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import DsaPlanBackend
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager import (
    SparseKVOffloadManager,
    get_sparse_kv_offload_cpu_pool_size_bytes,
    plan_sparse_kv_offload_memory,
)
from vllm_ascend.utils import AscendDeviceType


class _FakeKVCacheSpec:
    def __init__(
        self,
        *,
        page_size_bytes,
        max_blocks_per_request,
        store_on_host,
        block_size=128,
    ):
        self.page_size_bytes = page_size_bytes
        self.max_blocks_per_request = max_blocks_per_request
        self.store_on_host = store_on_host
        self.block_size = block_size

    def max_memory_usage_bytes(self, _vllm_config):
        return self.max_blocks_per_request * self.page_size_bytes


def _make_memory_plan_inputs(max_num_seqs=2):
    specs = {
        "host.0": _FakeKVCacheSpec(
            page_size_bytes=1024,
            max_blocks_per_request=100,
            store_on_host=True,
        ),
        "host.1": _FakeKVCacheSpec(
            page_size_bytes=1024,
            max_blocks_per_request=100,
            store_on_host=True,
        ),
        "device.0": _FakeKVCacheSpec(
            page_size_bytes=512,
            max_blocks_per_request=100,
            store_on_host=False,
        ),
    }
    vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))
    alignment_reserve = 2 * manager_module._CPU_CACHE_MAX_ALIGNMENT_OVERHEAD_PER_LAYER
    return specs, vllm_config, alignment_reserve


class TestSparseKVOffloadMemoryPlanning(unittest.TestCase):
    def test_kvio_failed_step_cannot_commit_accepted_tail_pages(self):
        manager = object.__new__(SparseKVOffloadManager)
        backend = MagicMock()
        backend.check_step.side_effect = RuntimeError("KVIO context is poisoned")
        manager.native_storage = backend
        manager.storage_backend = SimpleNamespace(check_step=backend.check_step)
        manager.tp_size = 1
        # No tail state is initialized: failure must be checked before
        # generating or submitting accepted-page PUT descriptors.
        with (
            patch("vllm_ascend.ops.triton.sparse_offload_plan.commit_completed_tail_blocks") as commit,
            self.assertRaisesRegex(RuntimeError, "poisoned"),
        ):
            manager.writeback_completed_blocks(SimpleNamespace(num_decodes=1), object())
        backend.check_step.assert_called_once_with()
        commit.assert_not_called()
        backend.writeback_completed_blocks.assert_not_called()

    def test_memfabric_load_failure_preserves_cause(self):
        with (
            patch.dict(sys.modules, {"memfabric_hybrid": None}),
            self.assertRaisesRegex(RuntimeError, "working memfabric_hybrid.offload") as raised,
        ):
            manager_module._memfabric_offload()
        self.assertIsInstance(raised.exception.__cause__, ImportError)

    def test_fused_lookup_waits_for_group_payload_before_next_lookup(self):
        manager = object.__new__(SparseKVOffloadManager)
        manager.plan_backend = object.__new__(DsaPlanBackend)
        manager.plan_backend.lookup_backend = "fused_lookup_update"
        state = SimpleNamespace(maintain_done=None, payload_ready=None)
        plan = SimpleNamespace(group=("owner", "follower"), next_layer=1, state=state)
        context = SimpleNamespace(_npu_sparse_offload_plans={"owner": plan}, capturing=False)
        stream = MagicMock()
        completion = object()
        stream.record_event.return_value = completion
        with (
            patch.object(plan_module, "get_forward_context", return_value=context),
            patch.object(plan_module.torch_npu.npu, "current_stream", return_value=stream),
        ):
            manager.finish_npu_fused_layer("follower", plan)
        self.assertIs(state.payload_ready, completion)
        self.assertNotIn("owner", context._npu_sparse_offload_plans)

    def test_fused_lookup_does_not_export_completion_event_from_graph_capture(self):
        manager = object.__new__(SparseKVOffloadManager)
        manager.plan_backend = object.__new__(DsaPlanBackend)
        manager.plan_backend.lookup_backend = "fused_lookup_update"
        state = SimpleNamespace(maintain_done=None, payload_ready=None)
        plan = SimpleNamespace(group=("owner", "follower"), next_layer=1, state=state)
        context = SimpleNamespace(_npu_sparse_offload_plans={"owner": plan}, capturing=True)
        stream = MagicMock()
        with (
            patch.object(plan_module, "get_forward_context", return_value=context),
            patch.object(plan_module.torch_npu.npu, "current_stream", return_value=stream),
        ):
            manager.finish_npu_fused_layer("follower", plan)
        stream.record_event.assert_not_called()
        self.assertIsNone(state.payload_ready)
        self.assertNotIn("owner", context._npu_sparse_offload_plans)

    def test_npu_current_store_defers_host_writeback_to_sfa(self):
        for backend in ("turbo_lookup", "fused_lookup_update"):
            for dtype in (manager_module.torch.int8, manager_module.torch.bfloat16):
                for tp_rank in (0, 1):
                    with self.subTest(backend=backend, dtype=dtype, tp_rank=tp_rank):
                        manager = SparseKVOffloadManager.__new__(SparseKVOffloadManager)
                        manager.lookup_backend = backend
                        manager.tp_rank = tp_rank
                        manager.npu_width, manager.npu_slot_count, manager.block_size = 4, 10240, 128
                        manager.topk_buffers_k = [SimpleNamespace(dtype=dtype)]
                        manager.topk_buffers_v = [object()]
                        manager._get_offload_layer_id = lambda name: 0
                        manager.get_fused_overlap_cpu_kv_inputs = MagicMock(return_value=(object(), object()))
                        manager.current_kv_by_layer = {}
                        metadata = SimpleNamespace(
                            token_to_req=object(), req_ids_tensor=object(), cum_query_lens=object(), seq_lens=object()
                        )
                        context = SimpleNamespace()
                        k, v = object(), object()
                        with (
                            patch("vllm_ascend.ops.triton.sparse_offload_plan.store_current") as store,
                        ):
                            manager.store_npu_current_kv("layer.0", k, v, metadata)
                        self.assertEqual(len(store.call_args.args), 9)
                        manager.get_fused_overlap_cpu_kv_inputs.assert_not_called()
                        self.assertEqual(manager.current_kv_by_layer, {})
                        self.assertFalse(hasattr(context, "_npu_current_kv_stored"))

    def test_tail_preparation_reuses_registered_device_addresses(self):
        torch = manager_module.torch
        for packed in (False, True):
            with self.subTest(packed=packed):
                manager = object.__new__(SparseKVOffloadManager)
                manager._get_offload_layer_id = MagicMock(return_value=1)
                manager.offload_layer_names = ["layer.0", "layer.1"]
                manager.block_size = 4
                key = torch.empty(1, 16)
                value = torch.empty(0) if packed else torch.empty(1, 16)
                manager.topk_buffers_k = [key, key]
                manager.topk_buffers_v = [value, value]
                manager.get_fused_overlap_cpu_kv_inputs = MagicMock(return_value=(key, value))
                manager.tail_addresses = torch.arange(8, dtype=torch.int64).view(4, 2)
                manager.tail_tags = torch.zeros(2, 2, 1, 2, dtype=torch.int32)
                manager.tail_valid = manager.tail_dirty = manager.tail_tags
                manager.tail_errors = torch.zeros(2, 1, dtype=torch.int32)
                manager.tail_confirmed = manager.tail_origin = torch.zeros(1, dtype=torch.int32)
                manager.tail_request_pools = manager.tail_host_blocks = manager.tail_confirmed
                with (
                    patch("vllm_ascend.ops.triton.sparse_offload_plan.prepare_tail_pages") as prepare,
                    patch.object(torch, "tensor", side_effect=AssertionError("Host copy during capture")),
                ):
                    manager.prepare_npu_tail_pages("layer.1", object())
                self.assertEqual(prepare.call_count, 1 if packed else 2)
                for plane, call in enumerate(prepare.call_args_list):
                    address = call.kwargs["host_address"]
                    self.assertEqual(address.shape, (1,))
                    self.assertEqual(address.dtype, torch.int64)
                    self.assertEqual(address.item(), manager.tail_addresses[plane + 2, 1].item())
                    self.assertEqual(
                        address.untyped_storage().data_ptr(), manager.tail_addresses.untyped_storage().data_ptr()
                    )

    def test_fused_lookup_geometry_reserves_alternating_tail_and_fallback(self):
        config = SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=3))
        for block_size, expected_stride in ((64, 10432), (128, 10624)):
            with self.subTest(block_size=block_size):
                width, slots, stride = manager_module._npu_cache_geometry(config, block_size, "fused_lookup_update")
                self.assertEqual((width, slots, stride), (4, 10240, expected_stride))
                self.assertGreaterEqual(stride, slots + 3 * block_size)

    def test_non_a3_is_rejected(self):
        with (
            patch.object(manager_module, "_SPARSE_KV_OFFLOAD_MANAGER", None),
            patch.object(manager_module, "get_ascend_device_type", return_value=AscendDeviceType.A2),
            self.assertRaisesRegex(RuntimeError, "Sparse KV offload requires A3"),
        ):
            manager_module.init_sparse_kv_offload_manager(None, None, None)

    def test_memory_plan_is_limited_by_active_workload(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        budget = plan_sparse_kv_offload_memory(
            kv_cache_spec=specs,
            vllm_config=vllm_config,
            available_device_memory_bytes=1000 * 512,
            dram_limit_bytes=alignment_reserve + 1000 * 2048,
            keep_device_kv_cache=False,
        )

        self.assertEqual(budget.npu_limit_blocks, 1000)
        self.assertEqual(budget.dram_limit_blocks, 1000)
        self.assertEqual(budget.workload_limit_blocks, 201)
        self.assertEqual(budget.final_num_blocks, 201)
        self.assertEqual(budget.final_planner_bytes, 201 * (2048 + 512))
        self.assertEqual(budget.planned_host_bytes, 201 * 2048)
        self.assertEqual(budget.planned_device_bytes, 201 * 512)
        self.assertEqual(budget.limiting_factor, "workload")

    def test_memory_plan_is_limited_by_dram_capacity(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        budget = plan_sparse_kv_offload_memory(
            kv_cache_spec=specs,
            vllm_config=vllm_config,
            available_device_memory_bytes=1000 * 512,
            dram_limit_bytes=alignment_reserve + 150 * 2048,
            keep_device_kv_cache=False,
        )

        self.assertEqual(budget.dram_limit_blocks, 150)
        self.assertEqual(budget.final_num_blocks, 150)
        self.assertEqual(budget.limiting_factor, "dram")

    def test_warning_when_dram_budget_caps_npu_utilization(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        with self.assertLogs(manager_module.logger, level="WARNING") as logs:
            plan_sparse_kv_offload_memory(
                kv_cache_spec=specs,
                vllm_config=vllm_config,
                available_device_memory_bytes=1000 * 512,
                dram_limit_bytes=alignment_reserve + 500 * 2048,
                keep_device_kv_cache=False,
            )
        self.assertTrue(any("dram_size_per_dp_GB" in line for line in logs.output))

    def test_no_warning_when_dram_budget_not_below_npu(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        with patch.object(manager_module.logger, "warning_once") as mock_warn:
            plan_sparse_kv_offload_memory(
                kv_cache_spec=specs,
                vllm_config=vllm_config,
                available_device_memory_bytes=1000 * 512,
                dram_limit_bytes=alignment_reserve + 1000 * 2048,
                keep_device_kv_cache=False,
            )
        mock_warn.assert_not_called()

    def test_keep_device_cache_counts_full_npu_page(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()
        total_page_size = 2048 + 512

        budget = plan_sparse_kv_offload_memory(
            kv_cache_spec=specs,
            vllm_config=vllm_config,
            available_device_memory_bytes=125 * total_page_size,
            dram_limit_bytes=alignment_reserve + 1000 * 2048,
            keep_device_kv_cache=True,
        )

        self.assertEqual(budget.npu_limit_blocks, 125)
        self.assertEqual(budget.final_num_blocks, 125)
        self.assertEqual(budget.planned_device_bytes, 125 * total_page_size)
        self.assertEqual(budget.limiting_factor, "npu")

    def test_non_positive_capacity_produces_zero_blocks(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()

        for available_device_memory, dram_limit, limiting_factor in (
            (-1, alignment_reserve + 1000 * 2048, "npu"),
            (1000 * 512, alignment_reserve - 1, "dram"),
        ):
            with self.subTest(limiting_factor=limiting_factor):
                budget = plan_sparse_kv_offload_memory(
                    kv_cache_spec=specs,
                    vllm_config=vllm_config,
                    available_device_memory_bytes=available_device_memory,
                    dram_limit_bytes=dram_limit,
                    keep_device_kv_cache=False,
                )
                self.assertEqual(budget.final_num_blocks, 0)
                self.assertEqual(budget.final_planner_bytes, 0)
                self.assertEqual(budget.limiting_factor, limiting_factor)

    def test_memory_plan_rejects_invalid_spec_layouts(self):
        specs, vllm_config, alignment_reserve = _make_memory_plan_inputs()
        invalid_cases = (
            ({"device.0": specs["device.0"]}, "at least one host"),
            ({"host.0": specs["host.0"]}, "at least one device"),
            (
                {
                    **specs,
                    "device.1": _FakeKVCacheSpec(
                        page_size_bytes=512,
                        max_blocks_per_request=100,
                        store_on_host=False,
                        block_size=64,
                    ),
                },
                "one shared block size",
            ),
        )

        for invalid_specs, message in invalid_cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                plan_sparse_kv_offload_memory(
                    kv_cache_spec=invalid_specs,
                    vllm_config=vllm_config,
                    available_device_memory_bytes=1000 * 512,
                    dram_limit_bytes=alignment_reserve + 1000 * 2048,
                    keep_device_kv_cache=False,
                )

    def test_cpu_pool_size_includes_per_layer_alignment_reserve(self):
        specs, _, alignment_reserve = _make_memory_plan_inputs()
        kv_cache_config = SimpleNamespace(
            num_blocks=200,
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=[name],
                    kv_cache_spec=spec,
                )
                for name, spec in specs.items()
            ],
        )

        self.assertEqual(
            get_sparse_kv_offload_cpu_pool_size_bytes(kv_cache_config),
            200 * 2048 + alignment_reserve,
        )

    def test_cpu_pool_size_supports_uniform_specs(self):
        specs, _, alignment_reserve = _make_memory_plan_inputs()
        uniform_specs = UniformTypeKVCacheSpecs(
            block_size=128,
            kv_cache_specs=specs,
        )
        kv_cache_config = SimpleNamespace(
            num_blocks=200,
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=list(specs),
                    kv_cache_spec=uniform_specs,
                )
            ],
        )

        self.assertEqual(
            get_sparse_kv_offload_cpu_pool_size_bytes(kv_cache_config),
            200 * 2048 + alignment_reserve,
        )

    def test_cpu_pool_size_rejects_missing_host_specs(self):
        specs, _, _ = _make_memory_plan_inputs()
        kv_cache_config = SimpleNamespace(
            num_blocks=200,
            kv_cache_groups=[
                SimpleNamespace(
                    layer_names=["device.0"],
                    kv_cache_spec=specs["device.0"],
                )
            ],
        )

        with self.assertRaisesRegex(ValueError, "host-resident"):
            get_sparse_kv_offload_cpu_pool_size_bytes(kv_cache_config)

    def _make_manager_init_inputs(self, dram_size_per_dp_gb=1):
        spec = _FakeKVCacheSpec(
            page_size_bytes=1024,
            max_blocks_per_request=100,
            store_on_host=True,
        )
        kv_cache_config = SimpleNamespace(
            num_blocks=200,
            kv_cache_groups=[SimpleNamespace(layer_names=["host.0"], kv_cache_spec=spec)],
        )
        vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(
                get_num_layers=MagicMock(return_value=1),
                max_model_len=128,
            ),
            parallel_config=SimpleNamespace(),
            scheduler_config=SimpleNamespace(
                max_num_seqs=1,
                max_num_batched_tokens=1,
            ),
            speculative_config=None,
        )
        offload_config = SimpleNamespace(
            lookup_backend="cpu",
            topk_buffer_size=1,
            topk=1,
            dram_size_per_dp_GB=dram_size_per_dp_gb,
        )
        return vllm_config, kv_cache_config, offload_config

    def test_manager_initializes_offload_with_planned_pool_size(self):
        vllm_config, kv_cache_config, offload_config = self._make_manager_init_inputs()
        planned_pool_size = 4096
        for rank, expected_alloc_size in ((0, planned_pool_size), (1, 0)):
            with self.subTest(rank=rank):
                offload_backend = SimpleNamespace(
                    OffloadConfig=lambda: SimpleNamespace(),
                    Scene=SimpleNamespace(SHARED="shared"),
                    initialize=MagicMock(return_value=0),
                )
                tp_group = SimpleNamespace(barrier=MagicMock())

                with (
                    patch.object(
                        manager_module,
                        "get_tensor_model_parallel_rank",
                        return_value=rank,
                    ),
                    patch.object(
                        manager_module,
                        "get_tensor_model_parallel_world_size",
                        return_value=2,
                    ),
                    patch.object(
                        manager_module,
                        "get_tp_group",
                        return_value=tp_group,
                    ),
                    patch.object(
                        manager_module,
                        "get_sparse_kv_offload_cpu_pool_size_bytes",
                        return_value=planned_pool_size,
                    ),
                    patch.object(
                        manager_module,
                        "_memfabric_offload",
                        return_value=offload_backend,
                    ),
                    patch.object(
                        manager_module.torch,
                        "zeros",
                        return_value=MagicMock(),
                    ),
                    patch.object(
                        manager_module.torch,
                        "empty",
                        return_value=MagicMock(),
                    ),
                    patch.object(manager_module, "_sparse_kv_ops", return_value=MagicMock()),
                ):
                    SparseKVOffloadManager(
                        vllm_config,
                        kv_cache_config,
                        offload_config,
                    )

                initialized_config = offload_backend.initialize.call_args.args[0]
                self.assertEqual(
                    initialized_config.reserve_size,
                    planned_pool_size,
                )
                self.assertEqual(
                    initialized_config.alloc_size,
                    expected_alloc_size,
                )
                self.assertEqual(initialized_config.world_size, 2)
                self.assertEqual(initialized_config.rank_id, rank)
                tp_group.barrier.assert_called_once_with()

    def test_manager_rejects_pool_larger_than_dram_limit(self):
        vllm_config, kv_cache_config, offload_config = self._make_manager_init_inputs()
        offload_backend = SimpleNamespace(
            OffloadConfig=MagicMock(),
            Scene=SimpleNamespace(SHARED="shared"),
            initialize=MagicMock(return_value=0),
        )

        with (
            patch.object(
                manager_module,
                "get_tensor_model_parallel_rank",
                return_value=0,
            ),
            patch.object(
                manager_module,
                "get_tensor_model_parallel_world_size",
                return_value=1,
            ),
            patch.object(
                manager_module,
                "get_tp_group",
                return_value=SimpleNamespace(),
            ),
            patch.object(
                manager_module,
                "get_sparse_kv_offload_cpu_pool_size_bytes",
                return_value=(1 << 30) + 1,
            ),
            patch.object(manager_module, "_memfabric_offload", return_value=offload_backend),
            patch.object(manager_module.torch, "zeros", return_value=MagicMock()),
            patch.object(manager_module.torch, "empty", return_value=MagicMock()),
            patch.object(manager_module, "_sparse_kv_ops", return_value=MagicMock()),
            self.assertRaisesRegex(ValueError, "exceeds DRAM limit"),
        ):
            SparseKVOffloadManager(
                vllm_config,
                kv_cache_config,
                offload_config,
            )

        offload_backend.OffloadConfig.assert_not_called()
        offload_backend.initialize.assert_not_called()


if __name__ == "__main__":
    unittest.main()
