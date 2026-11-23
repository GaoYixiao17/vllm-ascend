# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Prefetch each IndexShare follower's exact historical KV misses."""

import os
from dataclasses import dataclass, replace

import torch
import torch_npu
from vllm.forward_context import get_forward_context
from vllm.model_executor.models.utils import extract_layer_index

from vllm_ascend.attention.utils import wait_for_kv_layer_from_connector
from vllm_ascend.distributed.kv_transfer.sparse_kv_offload.dsa_plan_backend import (
    DSA_COMPACT_PLAN_CONTROL_OFFSET,
    DSA_TOPK,
)

_FULL_PLAN_CONTROL_OFFSET = 16 * 1024
_PLAN_CONTROL_WORDS = 16
_GATHER_CORES = 32


def indexshare_plan_width(backend):
    control = DSA_COMPACT_PLAN_CONTROL_OFFSET if backend == "turbo_lookup" else _FULL_PLAN_CONTROL_OFFSET
    return control + _PLAN_CONTROL_WORDS


def _gather_operator(manager):
    storage = getattr(manager, "urma_storage", None)
    return storage if storage is not None else torch.ops._C_ascend.dsa_kv_gather


class DsaIndexSharePrefetch:
    def __init__(self, manager):
        if not hasattr(torch.ops._C_ascend, "dsa_kv_gather"):
            raise RuntimeError("IndexShare prefetch requires the dsa_kv_gather custom op")
        self.manager = manager
        self.stream = torch_npu.npu.Stream()
        self.pending = {}
        config = getattr(manager, "sparse_kv_offload_config", None)
        self.prefetch_enabled = config is None or getattr(config, "prefetch_indexshare_kv", True)
        self.lookahead_one = (
            self.prefetch_enabled
            and getattr(config, "use_gather_sfa", False)
            and os.environ.get("KVIO_PREFETCH_LOOKAHEAD_ONE") == "1"
            and not getattr(config, "enable_prefetch_with_hidden_states", False)
        )
        if self.lookahead_one:
            torch_npu.npu.set_stream_limit(self.stream, vector_num=8)
            limits = torch_npu.npu.get_stream_limit(self.stream)
            if limits["vector_core_num"] != 8:
                raise RuntimeError(f"Unexpected IndexShare stream limits {limits}")
        followers = (
            max(len(group) - 1 for group in manager.plan_backend.npu_layer_groups.values())
            if self.prefetch_enabled
            else 0
        )
        storage = getattr(manager, "urma_storage", None)
        if followers and storage is not None:
            storage.bind_prefetch_stream(self.stream)
        self.consumer_plans = torch.empty(
            (followers, manager.max_num_topk_rows, 1, indexshare_plan_width(manager.lookup_backend)),
            dtype=torch.int16,
            device=manager.topk_buffers_k[0].device,
        )

        config = getattr(manager, "sparse_kv_offload_config", None)
        self.leader_consumer_plan = (
            torch.empty(
                (manager.max_num_topk_rows, 1, indexshare_plan_width(manager.lookup_backend)),
                dtype=torch.int16,
                device=manager.topk_buffers_k[0].device,
            )
            if config is not None and config.use_gather_sfa
            else None
        )

    def gather_leader(self, layer_name, plan, membership):
        """Complete formal leader misses without modifying the shared plan.

        Reconcile marks prediction hits ready in the private leader membership.
        Gather therefore copies only the remaining formal misses, including all
        MTP rows. The first/unpredicted/singleton leader uses the same path.
        """
        if layer_name != plan.group[0]:
            raise ValueError("Leader Gather requires an IndexShare group leader")
        return self.gather_layer(layer_name, plan, membership)

    def gather_layer(self, layer_name, plan, membership):
        """Complete this layer's misses synchronously into a private plan."""
        if self.leader_consumer_plan is None:
            raise RuntimeError("Independent Gather requires attention_backend='gather_sfa'")
        layer = self.manager._get_offload_layer_id(layer_name)
        host_k, host_v = self.manager.get_fused_overlap_cpu_kv_inputs(layer_name)
        return _gather_operator(self.manager)(
            plan.topk,
            membership,
            plan.common_inputs.stable_prefix_lens,
            plan.common_inputs.full_kv_block_table,
            self.manager.topk_buffers_k[layer],
            self.manager.topk_buffers_v[layer],
            host_k,
            host_v,
            self.leader_consumer_plan[: plan.topk.shape[0]],
            self.manager.block_size,
            plan.control_offset,
            _GATHER_CORES,
        )

    def _join_pending(self):
        torch_npu.npu.current_stream().wait_stream(self.stream)
        self.pending.clear()

    def drain(self):
        """Finish an interrupted forward before its pool rows can be reassigned."""
        self.stream.synchronize()
        self.pending.clear()

    def submit_group(self, layer_name, plan):
        """Queue separate follower copies after the leader SFA; return the last event."""
        if not self.prefetch_enabled or layer_name != plan.group[0] or len(plan.group) == 1:
            return None
        return self._submit_followers(plan, range(len(plan.group) - 1))

    def submit_next(self, layer_name, plan):
        """Issue the next follower after the current layer's Gather, before its SFA."""
        ordinal = plan.next_layer
        if ordinal + 1 >= len(plan.group):
            return
        if plan.group[ordinal] != layer_name:
            raise RuntimeError("IndexShare prefetch requires in-order consumption")
        self._submit_followers(plan, (ordinal,))

    def _submit_followers(self, plan, ordinals):
        context = get_forward_context()
        finalizers = getattr(context, "_graph_capture_finalizers", None)
        if context.capturing and finalizers is not None and not getattr(context, "_dsa_prefetch_finalizer", False):
            finalizers.callback(self._join_pending)
            context._dsa_prefetch_finalizer = True
        for tensor in (plan.topk, plan.membership, *plan.common_inputs):
            tensor.record_stream(self.stream)
        for ordinal in ordinals:
            follower = plan.group[ordinal + 1]
            self.pending[follower] = (None, None)
            wait_for_kv_layer_from_connector(follower)
            # Fork after the connector dependency, the plan producer and every
            # previous-group reader of this ordinal's private ready buffer.
            self.stream.wait_event(torch_npu.npu.current_stream().record_event())
            layer = self.manager._get_offload_layer_id(follower)
            host_k, host_v = self.manager.get_fused_overlap_cpu_kv_inputs(follower)
            with torch_npu.npu.stream(self.stream):
                ready = _gather_operator(self.manager)(
                    plan.topk,
                    plan.membership,
                    plan.common_inputs.stable_prefix_lens,
                    plan.common_inputs.full_kv_block_table,
                    self.manager.topk_buffers_k[layer],
                    self.manager.topk_buffers_v[layer],
                    host_k,
                    host_v,
                    self.consumer_plans[ordinal, : plan.topk.shape[0]],
                    self.manager.block_size,
                    plan.control_offset,
                    _GATHER_CORES,
                )
                done = self.stream.record_event()
            self.pending[follower] = (done, ready)
        return done

    def consume(self, layer_name, plan):
        pending = self.pending.pop(layer_name, None)
        if pending is None:
            return plan.membership
        done, ready = pending
        torch_npu.npu.current_stream().wait_event(done)
        storage = getattr(self.manager, "urma_storage", None)
        if storage is not None:
            storage.join_prefetch()
        return ready


def prediction_coefficients(quant_config, source_layer, tp_rank):
    description = getattr(quant_config, "quant_description", {})
    types = tuple(v.upper() for v in description.values() if isinstance(v, str))
    if any(v.startswith("W4A8") for v in types):
        fits = GLM52_W4A8_COEFFICIENTS
        alpha, beta = next((a, b) for layer, (a, b) in fits if layer == source_layer)
        if not 0 <= tp_rank < len(alpha):
            raise ValueError("hidden-state prefetch TP rank exceeds coefficient width")
        return alpha[tp_rank], beta[tp_rank]
    if any(v.startswith("W8A8") for v in types):
        fits = GLM52_W8A8_COEFFICIENTS
        pair = next(pair for layer, pair in fits if layer == source_layer)
        return pair if tp_rank == 0 else (1.0, 0.0)
    raise ValueError("hidden-state prefetch requires GLM-5.2 W4A8/W8A8 prediction coefficients")


def prediction_pairs(groups):
    """Keep only the reference's source leader -> next leader pairs on this worker."""
    leaders = {extract_layer_index(group[0]): group[0] for group in groups.values()}
    return {
        leaders[layer]: leaders[layer + 4] for layer in range(2, 71, 4) if layer in leaders and layer + 4 in leaders
    }


@dataclass
class _PredictionTarget:
    impl: object
    alpha: float
    beta: float
    layer_id: int
    consumer_plan: torch.Tensor
    indices: torch.Tensor


@dataclass
class _PendingPrediction:
    keys_read: object
    plan: object
    capture_generation: object = None
    plan_ready: object = None


class DsaHiddenStatePrefetch:
    def __init__(self, manager):
        self.manager = manager
        config = manager.vllm_config
        if manager.lookup_backend != "turbo_lookup":
            raise ValueError("hidden-state prefetch requires split turbo_lookup")
        if config.model_config.hf_text_config.model_type != "glm_moe_dsa":
            raise ValueError("hidden-state prefetch currently requires GLM-5.2")
        self.topk = manager.sparse_kv_offload_config.prefetch_top_k
        self.pairs = prediction_pairs(manager.plan_backend.npu_layer_groups)
        self.targets = {}
        context = config.compilation_config.static_forward_context
        for source, name in self.pairs.items():
            wrapper = context.get(name.removesuffix(".attn"))
            layer = context.get(name) if wrapper is None else wrapper.mla_attn
            impl = layer.impl
            if not impl.runtime_has_indexer or impl.skip_topk:
                raise ValueError(f"hidden-state prefetch target {name} must compute TopK")
            if impl.preprocess_type.name == "MLAPO":
                raise ValueError("hidden-state prefetch requires Native or Prolog V3 Q projection")
            if impl.preprocess_type.name == "PROLOG_V3" and impl.weight_dq.dtype not in (torch.int8, torch.bfloat16):
                raise ValueError("hidden-state prefetch Prolog Q projection requires INT8 or BF16 weights")
            alpha, beta = prediction_coefficients(config.quant_config, extract_layer_index(source), manager.tp_rank)
            layer_id = manager._get_offload_layer_id(name)
            cache = manager.topk_buffers_k[layer_id]
            self.targets[name] = _PredictionTarget(
                impl,
                alpha,
                beta,
                layer_id,
                torch.empty(
                    (manager.max_num_topk_rows, 1, DSA_COMPACT_PLAN_CONTROL_OFFSET + _PLAN_CONTROL_WORDS),
                    dtype=torch.int16,
                    device=cache.device,
                ),
                torch.empty((manager.max_num_topk_rows, DSA_TOPK), dtype=torch.int32, device=cache.device),
            )
        self.pending = {}
        self.stream = torch_npu.npu.Stream()
        self.transfer_stream = torch_npu.npu.Stream()

    def drain(self):
        self.stream.synchronize()
        self.transfer_stream.synchronize()
        self.pending.clear()

    def _join_pending(self):
        torch_npu.npu.current_stream().wait_stream(self.stream)
        torch_npu.npu.current_stream().wait_stream(self.transfer_stream)
        if self.pending:
            self.manager.plan_backend.npu_capture_needs_reset = True
        self.pending.clear()

    def before_layer(self, layer_name):
        pending = self.pending.get(layer_name)
        if pending is not None:
            # Join before the real Indexer writes keys read by prediction.
            generation = self.manager.plan_backend._capture_generation()
            if pending.capture_generation is generation:
                torch_npu.npu.current_stream().wait_event(pending.keys_read)
            elif generation is not None and pending.capture_generation is None:
                pending.keys_read.synchronize()

    @staticmethod
    def _query_lora(impl, hidden):
        if impl.preprocess_type.name == "PROLOG_V3":
            if impl.weight_dq.dtype == torch.int8:
                quant, scale = torch_npu.npu_dynamic_quant(hidden)
                query = torch_npu.npu_quant_matmul(
                    quant,
                    impl.weight_dq,
                    impl.dequant_scale_w_dq.reshape(-1),
                    pertoken_scale=scale,
                    output_dtype=hidden.dtype,
                )
            else:
                query = hidden @ impl.weight_dq
        else:
            query = impl.fused_qkv_a_proj(hidden)[0][..., : impl.q_lora_rank]
        return impl.q_a_layernorm(query)

    def start(self, layer_name, hidden_states):
        name = self.pairs.get(layer_name)
        if name is None:
            return
        target = self.targets[name]
        impl = target.impl
        metadata = get_forward_context().attn_metadata[name]
        if metadata.num_prefills:
            return
        if hidden_states.shape[0] < metadata.num_decode_tokens:
            raise ValueError("hidden-state prefetch requires aligned Decode hidden-state rows")
        hidden_states = hidden_states[: metadata.num_decode_tokens]
        wait_for_kv_layer_from_connector(name)
        if impl.layerwise_kv_cache_hook is not None:
            impl.layerwise_kv_cache_hook.wait_for_layer(name)
        indexer_metadata = impl._get_indexer_attn_metadata()
        indexer_metadata = replace(
            indexer_metadata,
            cos=indexer_metadata.cos[: hidden_states.shape[0]],
            sin=indexer_metadata.sin[: hidden_states.shape[0]],
        )
        cumulative = indexer_metadata.actual_seq_lengths_query
        # Exclude every verify/draft query, including partially committed tails.
        pending = self.pending
        context = get_forward_context()
        finalizers = getattr(context, "_graph_capture_finalizers", None)
        if (
            context.capturing
            and finalizers is not None
            and not getattr(context, "_dsa_hidden_prefetch_finalizer", False)
        ):
            finalizers.callback(self._join_pending)
            context._dsa_hidden_prefetch_finalizer = True
        if name in pending:
            raise RuntimeError("hidden-state prediction reentered before its target consumed it")
        # Register before submitting work so an interrupted plan/Gather is
        # drained before these pool rows are reassigned.
        prediction = _PendingPrediction(None, None, self.manager.plan_backend._capture_generation())
        pending[name] = prediction
        self.stream.wait_event(torch_npu.npu.current_stream().record_event())
        with torch_npu.npu.stream(self.stream):
            starts = torch.cat((torch.zeros_like(cumulative[:1]), cumulative[:-1]))
            history = indexer_metadata.actual_seq_lengths_key - (cumulative - starts)
            query_hidden = hidden_states
            if self.manager.npu_width > 1:
                # Predict one guaranteed verify row per request. Formal Lookup
                # still resolves all MTP rows using the original metadata.
                anchors = starts.clamp(max=hidden_states.shape[0] - 1)
                query_hidden = hidden_states.index_select(0, anchors)
                indexer_metadata = replace(
                    indexer_metadata,
                    actual_seq_lengths_query=torch.arange(
                        1, cumulative.numel() + 1, dtype=cumulative.dtype, device=cumulative.device
                    ),
                    cos=indexer_metadata.cos.index_select(0, anchors),
                    sin=indexer_metadata.sin.index_select(0, anchors),
                )
            indexer_metadata = replace(indexer_metadata, actual_seq_lengths_key=history)
            predicted = query_hidden * target.alpha + target.beta
            indices = impl.indexer.impl.compute_topk(predicted, self._query_lora(impl, predicted), indexer_metadata)
            candidates = indices.reshape(query_hidden.shape[0], -1)
            # Budget counts predicted candidates, as in the reference branch.
            # Prediction Lookup alone determines which candidates need Host KV.
            if self.topk == DSA_TOPK:
                indices = candidates.to(torch.int32).contiguous()
            else:
                indices = target.indices[: candidates.shape[0]]
                indices.fill_(-1)
                indices[:, : self.topk].copy_(candidates[:, : self.topk])
            keys_read = self.stream.record_event()
            prediction_plan = self.manager.plan_backend.prepare_npu_prediction_plan(
                name,
                indices,
                metadata.cum_query_lens,
                metadata.req_ids_tensor,
                metadata.seq_lens,
                metadata.block_table,
            )
            plan_ready = self.stream.record_event()
        prediction.keys_read, prediction.plan, prediction.plan_ready = keys_read, prediction_plan, plan_ready
        # Allocation lifetime is separate from the ready event dependency.
        for tensor in (
            hidden_states,
            candidates,
            indices,
            cumulative,
            history,
            indexer_metadata.cos,
            indexer_metadata.sin,
            metadata.token_to_req,
            metadata.req_ids_tensor,
            metadata.block_table,
        ):
            tensor.record_stream(self.stream)

    def submit_transfer(self, layer_name, after_event=None):
        """Copy the next leader KV after this group's last follower transfer."""
        name = self.pairs.get(layer_name)
        prediction = self.pending.get(name)
        if prediction is None:
            return
        target = self.targets[name]
        prediction_plan = prediction.plan
        host_k, host_v = self.manager.get_fused_overlap_cpu_kv_inputs(name)
        self.transfer_stream.wait_event(prediction.plan_ready)
        self.transfer_stream.wait_event(
            after_event if after_event is not None else torch_npu.npu.current_stream().record_event()
        )
        with torch_npu.npu.stream(self.transfer_stream):
            _gather_operator(self.manager)(
                prediction_plan.topk,
                prediction_plan.membership,
                prediction_plan.common_inputs.stable_prefix_lens,
                prediction_plan.common_inputs.full_kv_block_table,
                self.manager.topk_buffers_k[target.layer_id],
                self.manager.topk_buffers_v[target.layer_id],
                host_k,
                host_v,
                target.consumer_plan[: prediction_plan.topk.shape[0]],
                self.manager.block_size,
                prediction_plan.control_offset,
                _GATHER_CORES,
            )
            payload_ready = self.transfer_stream.record_event()
            self.manager.plan_backend.set_npu_payload_ready(prediction_plan, payload_ready)
        for tensor in (prediction_plan.topk, prediction_plan.membership, *prediction_plan.common_inputs):
            tensor.record_stream(self.transfer_stream)

    def consume(self, layer_name, plan):
        # The backend already joined prediction payload and reconciled slots.
        self.pending.pop(layer_name, None)
        return plan.leader_membership if plan.leader_membership is not None else plan.membership


# GLM-5.2 prediction fits from StorTecDev d853c93d8f5e.
# The rank dimension is TP/SP; each TP1 replica uses rank zero.
# fmt: off
GLM52_W4A8_COEFFICIENTS = (
    (2, (
        (
            1.426778885800295, 0.037143112479008, 0.033327967363529755, -0.004261125253864374,
            0.019485847794248026, 0.05727435658836409, 0.027361933223524416, -0.0036323077829250785,
            0.000280543273406769, 0.010417018821351707, 0.011617282282722014, 0.007138353227984421,
            0.018954875699368864, 0.005394515311024509, -0.017829617426570406, 0.004349649950514736,
        ),
        (
            -0.0014946481492795387, 0.0017293299924049557, -0.003757550026738509, 0.006110868518863128,
            0.00029074285022929943, 0.011150397098274851, -0.0032245531701284493, 0.004315062162432233,
            0.001623620800641261, 0.001183585432559926, -0.0011163395619780544, 0.004255024159683996,
            -0.006237471730109925, 0.003593219829335052, 0.0020536371254913054, 0.0012290489348305356,
        ),
    )),
    (6, (
        (
            0.26102348603862, 0.22936779351720535, 0.231822907568555, 0.23152884159220394,
            0.2292668783469626, 0.23276810577876747, 0.23353907365048218, 0.23182333310067033,
            0.23063458467851375, 0.23196606683447674, 0.23443254516005008, 0.22760223319342016,
            0.23550699444795228, 0.23053215256195084, 0.22648681182892108, 0.22731344325425873,
        ),
        (
            7.73963720220372e-05, 0.001114303420616893, 0.00043869108740582363, 0.0015281592356728407,
            0.00046182652803894843, 0.0020728245079103206, 0.0001996879944787963, 0.0007266980967634095,
            -0.0005018731887016486, -9.581192467574692e-05, 0.00029728134758705575, 0.0012200948824917033,
            -0.0012835037147276805, 0.0011946266241781816, 0.00035269874258506227, 0.00038094967530488374,
        ),
    )),
    (10, (
        (
            1.9887690841141923, 2.019694422936635, 2.108059033289864, 2.063318334559338,
            2.0853850535192158, 2.0836751944275025, 2.105814443230132, 2.070631730687373,
            2.0566668944112783, 2.0638763271543543, 2.0815436741765665, 2.069378910949901,
            2.081773691781798, 2.072068591365973, 2.069639600833103, 2.0911208312762892,
        ),
        (
            -0.00047918960169895155, 0.002040979459474344, 0.002059562142849123, 0.0030028049894638164,
            0.0011032924497583008, 0.0023996893004050767, 0.0006849307530600334, 0.001063900355331245,
            0.00042728712727237617, 0.00041806665066242295, 0.0007816916899463207, 0.0029296491741892996,
            -0.002380926219801693, 0.001888261192614702, 0.0011638828732248934, -0.0005220544865083276,
        ),
    )),
    (14, (
        (
            0.7455915754587825, 0.8291446890113008, 0.8327083455318001, 0.8291802710302988,
            0.8268700434475054, 0.8298418974241057, 0.8281725361778187, 0.8243056216443131,
            0.8272591520086472, 0.8288071736806518, 0.8330374637547794, 0.8253348154746496,
            0.8290353307661413, 0.8306108720237038, 0.8265898618784191, 0.8337793026590766,
        ),
        (
            -0.0006063264898248124, 0.0007772009847959547, 0.000910828474899095, 0.001140931249091499,
            0.00034166981374098764, 0.0007418836954844584, 0.00030064365851703454, 0.0001946756177428803,
            0.00023222479112320466, -0.0002596878967193203, 0.0006473066183400599, 0.0005235540364368441,
            -0.0007546588482231616, 0.0005673288408235399, 0.00022387112523815765, 7.246146208870474e-05,
        ),
    )),
    (18, (
        (
            0.902176090414075, 1.0016314284787848, 1.0375359301685678, 1.0370646269453636,
            1.0334019964898162, 1.0390811087663998, 1.0353601358861073, 1.0324782279417208,
            1.0319298665827865, 1.0360318832782964, 1.029636642853933, 1.0344814709093506,
            1.036779651907539, 1.0348147584825402, 1.0370474324011438, 1.0269510834796007,
        ),
        (
            0.0006383971613998221, -3.838242560516415e-05, 0.0001547931736027865, 0.00031024998427021575,
            0.00037536902435091393, -9.043864310921867e-05, -8.365760046087528e-05, -0.0006662756159315701,
            -0.00021944138260401134, -0.0003559245434235693, 0.0002735709507113784, 0.00019779491343420224,
            -0.00031625974735348893, -0.00011620334892125997, -5.6704933845211064e-05, -0.0006059552051226024,
        ),
    )),
    (22, (
        (
            0.7389755818789697, 0.8250060726370354, 0.8278527094238697, 0.8179499202007888,
            0.8284329135968783, 0.8338518892234467, 0.8288994308180238, 0.8333399579798406,
            0.8283279848181868, 0.831211492621734, 0.8365210638878483, 0.8339937252772777,
            0.8303237915724333, 0.8340959668013134, 0.8287526600182487, 0.8343032253986797,
        ),
        (
            0.000205106768309936, 9.423145214457818e-05, 5.104800031503103e-06, 0.0001721833472283939,
            -0.00011952366316156843, 5.207963586829888e-05, -0.00021019728747552146, 0.00035913719241091954,
            -3.660777224272575e-05, 0.00015303099775651707, 5.2186800467268334e-05, 8.399238425358829e-05,
            -7.788580731580383e-05, 0.00012160570471722485, 0.00011937688649305684, 0.0002242491928246413,
        ),
    )),
    (26, (
        (
            0.9300030269042178, 1.1383444568445467, 1.1342138218691726, 1.144138065446752,
            1.1316782310584754, 1.1379561462798673, 1.1265290509971402, 1.1354790855106454,
            1.1273721867714144, 1.1238058962697013, 1.1231689340962, 1.1350934020941827,
            1.1333635657352865, 1.1391860862530132, 1.1298747359127317, 1.1399119416601124,
        ),
        (
            -0.0005215919170037139, 0.0001783162092138927, 6.372806013334626e-05, 0.00018072640524192777,
            0.00020877367455844492, -0.0006899866177397841, 0.00010300996222810362, -0.00012921850656232064,
            -0.00010268818552220502, -0.00015241274322351422, -2.632969370047744e-06, 0.00047832574048008614,
            -0.00014844404761169631, -6.616961533349895e-05, -0.00016434227283133792, -0.00038126103788709345,
        ),
    )),
    (30, (
        (
            1.2357167632813024, 1.7187707137435142, 1.7482300821026184, 1.7522344858851084,
            1.7360364401366752, 1.758782899783294, 1.7464220867127376, 1.7500449126387096,
            1.7379592648724809, 1.7304609517771248, 1.7420057858318843, 1.7439759423632597,
            1.740143379104807, 1.740544161239673, 1.7552763333356878, 1.7370507716900938,
        ),
        (
            0.0013064642376206252, 0.00018420411975598425, -0.00022469928284302122, -0.00010107605957922657,
            2.807758185441378e-06, 0.00015210639320233367, 0.0003006731608332084, -0.00046113950212120253,
            -0.000885947005284202, 0.00037587846882308464, 0.00012652450150483068, 4.173877027010882e-05,
            0.0009974794025363251, 0.00018342505155386664, 0.0008840963640810194, -0.0005438295886159991,
        ),
    )),
    (34, (
        (
            0.369128463666096, 0.507276891642102, 0.5210277739059499, 0.5215617206802533,
            0.5203308838072712, 0.5206840853857185, 0.5192870555458933, 0.5182289849316489,
            0.5145609194879266, 0.5271543645047527, 0.5171126105376431, 0.5148709898616579,
            0.5184589649268757, 0.5203987792785363, 0.5181216383423672, 0.5228106292788957,
        ),
        (
            -0.00013840174488873082, 0.0004139425054725306, 0.0001613106794311634, 0.00017694913105492207,
            0.0001500588940034145, 0.0002751518781165366, 0.00047457810786139584, 0.00024148921517146236,
            0.00034577761678667053, -0.0002431659523117829, 0.00030381343531989434, 0.0004147650925307081,
            0.00034217713898957, 0.0004555030785173819, 0.0005258701125461338, -4.487866229103252e-05,
        ),
    )),
    (38, (
        (
            1.2674201972065646, 1.80371981289321, 1.7724494024888333, 1.7599565865466478,
            1.7704936168337349, 1.7672105740406423, 1.7648293110562465, 1.7707431597900445,
            1.7789300390691567, 1.7617155224957122, 1.7606284168570108, 1.7770094955236417,
            1.7791181045123012, 1.7780354003717085, 1.7666307853553807, 1.7740595428014778,
        ),
        (
            -0.0012299479422006978, 0.0002132813329716202, 0.0006170376662092857, -0.00047577601238955793,
            -0.0007090394374977044, 0.00013103980821459334, -0.0011894566994190582, -0.0008883184893525659,
            -0.0013865880979328448, -0.0010400858671453818, -0.0006717319944254819, -0.00033758438966968594,
            -0.0008511694398641937, -0.001257566072501485, -0.0011974486973461475, -0.00018415863505552894,
        ),
    )),
    (42, (
        (
            0.6701826111919978, 0.7767746992473417, 0.8747897014940883, 0.8634384821466852,
            0.8728941922169808, 0.8646028397180051, 0.8775863960683076, 0.8693510025589076,
            0.8683912047238818, 0.8698634836624121, 0.8775557473607128, 0.8705739204332994,
            0.8624383591022655, 0.8712224589498504, 0.8733769945094284, 0.859513079745031,
        ),
        (
            0.001062026323517398, -0.0006966636117946576, 1.481725264373577e-05, 0.0005604941747380088,
            -0.0014295846662926986, -0.00010161285092523426, -0.0005125648448915544, 0.0014618903319014447,
            -0.001602652486238984, 0.000547389780329436, -0.00010383866781951467, 0.0010161527068868028,
            -0.00045019033203923367, 0.00042110508787728565, -0.0005354043741404827, -0.0009163490807353883,
        ),
    )),
    (46, (
        (
            0.44115340025089267, 0.5389643741729769, 0.5539534941121271, 0.5566610831603049,
            0.5504045995279857, 0.5583355982756218, 0.5558258954899291, 0.5586222948995239,
            0.5553824502537001, 0.5560985988359339, 0.5539760373062844, 0.5528894579670003,
            0.5511767578176249, 0.5553588711279134, 0.5564338806927326, 0.5626882096913337,
        ),
        (
            -0.0004795701049644657, 0.0004331663537766614, -0.00019357019186427962, -0.0002420479431886129,
            -0.0002820538946895693, -0.00028492691662632786, -0.00036981586229591876, -0.0001834747239510853,
            -0.0003576418497104763, 0.0001253858053012856, 0.0002625876005880512, 0.0003754243974246128,
            -0.00020141588098943598, -0.0002205054172336881, 0.0001678575821780684, 9.745015409919027e-05,
        ),
    )),
    (50, (
        (
            0.8999007275291017, 1.0374461065323897, 1.0381215550195553, 0.9881534075293806,
            1.0253811939549833, 1.003716380275217, 1.0168355739575368, 1.0151249686116646,
            1.0122094725866846, 1.0108015017483927, 1.0146254824550487, 1.0143728477202651,
            1.0177097065629068, 1.0008807830764044, 1.014724079434089, 1.0030147089017616,
        ),
        (
            -7.062878093444821e-05, 0.00013437588283574347, -8.635425641493436e-05, -0.0007746915650806897,
            5.102029005535988e-05, 0.00034177493494542196, -0.00017119173703396222, -0.00013282264515516805,
            0.0013200051531580825, -9.003918553158116e-05, -0.000631039595756897, 0.0003110764946448106,
            0.0005415716948658806, -0.00015413823295343422, -0.00018534305862389226, 0.0002820639833434454,
        ),
    )),
    (54, (
        (
            0.9012897513232672, 0.9379949880743427, 0.9774250433926186, 0.9773241084481294,
            0.9786488259933321, 0.9758612276214083, 0.9884409476235196, 0.9857218365204262,
            0.9877371335808409, 0.977332857336869, 0.9890047298807378, 0.9814881766653856,
            0.9803499365701627, 0.9835621662821732, 0.9813399605146046, 0.9904239089479456,
        ),
        (
            -0.00025324170742131686, -0.0001715594391802947, 0.0002331777857878667, 0.0001327123396604011,
            -0.0002703475556420074, 0.0003848506050691153, -0.0003447312912765267, -0.0003903552797149445,
            -0.0003483127269143931, 0.00036355276748802973, -0.00019120961144456454, 8.036053662137685e-05,
            7.179934684102418e-05, 0.0004368107769677284, -0.0009609408910020576, -0.0008736524336558271,
        ),
    )),
    (58, (
        (
            1.7445269691151526, 1.9152955041089248, 1.9144323471031726, 1.9293638824943418,
            1.916731241122335, 1.9454700441060948, 1.9146043372882915, 1.9208914952960696,
            1.9114210994063248, 1.9350698189568538, 1.9072475054603837, 1.9282233369434025,
            1.9186742196902442, 1.9289116005029012, 1.9271297418690305, 1.9253274900729411,
        ),
        (
            0.0006487056896075232, 0.00018309586695863046, 0.00025647707606732704, 0.0007818532514517475,
            -7.891972310274387e-05, 0.0003137976080574723, -1.6992482679488646e-05, 0.0007904837113899451,
            -0.0004935673564468278, -1.2239313154330832e-05, 5.031503171750479e-06, 5.696999708717759e-05,
            -0.00019822847852271318, -0.000200606041671135, 0.0003648933822314511, 0.00026413921912693116,
        ),
    )),
    (62, (
        (
            0.9112006584055715, 0.9896042293267973, 0.9863448821255292, 0.9779058711885433,
            0.9683398381441681, 0.9698846450927401, 0.974262634677468, 0.9699937431980211,
            0.9647428843195661, 0.9668964458831593, 0.974199363346166, 0.97892062115766,
            0.9655892079202945, 0.9665468236942544, 0.9696396349081647, 0.9785723963642446,
        ),
        (
            -0.0001041445035547437, -0.0003492795454752175, 0.0006380679028431395, -0.00013611568270415178,
            -0.0004840264444183056, 0.0010249700478103248, 0.0002993243122390163, 2.6516921587214448e-05,
            0.0010218571399968383, 4.969592383494227e-05, 0.0009911346920717216, -0.0005142731497049745,
            0.00046011837229521064, 0.0014828564829932563, 0.0007055927818627074, -1.5429175711814643e-05,
        ),
    )),
    (66, (
        (
            0.19295476895368946, 0.21390332769980078, 0.2224879835517339, 0.22147981287147142,
            0.2233060704097395, 0.22317104967657916, 0.22178016984719218, 0.2221580943768784,
            0.22115858198466418, 0.22083289075301982, 0.22336592157402774, 0.22202677326303666,
            0.2221725047485115, 0.2218512366364436, 0.22263336888068705, 0.21886582138120012,
        ),
        (
            7.434734127568853e-06, 0.00015962093470651325, -2.356431049706856e-05, -8.400703727268674e-05,
            -8.335093172520146e-05, 5.5278961568093475e-05, -4.264446502065947e-05, -8.209450060296161e-05,
            -0.00013913411269971836, 0.00011555546756900272, -5.374268625672261e-05, 0.00016925906279674987,
            -0.00014205838949658557, 2.8459455320894442e-05, 5.577680406539247e-05, -4.6461850837622194e-05,
        ),
    )),
    (70, (
        (
            1.6580772566487059, 1.9710936166000097, 1.9786454954598858, 1.999370667494655,
            1.9706837258986285, 1.9864826957123547, 1.986851861810289, 1.987975482656335,
            1.9967208071220863, 2.0210774668881086, 1.9876228200857007, 1.9952357180628713,
            1.994417942320421, 1.9925082032581642, 1.983644962139171, 2.0143728698359933,
        ),
        (
            -0.0005703574855948145, -8.355978287070725e-06, -0.0001798759769123559, -4.693551570685228e-05,
            -2.2246408132883155e-05, 0.0002286408782188129, -3.5011251435895735e-06, 5.132788495956914e-05,
            0.00015907522187845146, -0.00038124574768299397, -6.223843827008163e-05, -0.0002381452366167308,
            9.500751009305732e-05, 0.00013846508952422793, 9.101451229759626e-05, -0.00015177243278487185,
        ),
    )),
)

GLM52_W8A8_COEFFICIENTS = (
    (2, (0.7627772709274597, -0.0008454544838177624)),
    (6, (0.46719128541550886, 9.302603401072971e-05)),
    (10, (1.6915073826642666, -0.00016746587341151504)),
    (14, (0.8568473743883319, -0.0007158865861953194)),
    (18, (1.715146563092448, 0.0014906756769746856)),
    (22, (0.4684663860740001, -7.012726789080585e-05)),
    (26, (0.9245415161038261, -0.00031834746306075843)),
    (30, (0.5961274732548998, -0.00013726298874773983)),
    (34, (0.730710392120691, -0.00037083717677692583)),
    (38, (0.7204974937474296, 0.0004899848110015386)),
    (42, (0.7968157221206412, 0.0004801608010962905)),
    (46, (0.8154357837698024, 0.00029389292100763807)),
    (50, (0.856154626820461, 4.6783220154626153e-05)),
    (54, (0.9051848555279144, -0.0004931485923925484)),
    (58, (0.799098113026694, 1.0990242772131925e-05)),
    (62, (1.9955669425182583, 0.0002724951320712938)),
    (66, (0.19907597743999672, 0.00016305764385934717)),
    (70, (1.8615358610048784, -0.00023261151427338963)),
)

# fmt: on
