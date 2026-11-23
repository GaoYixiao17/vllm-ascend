# SPDX-License-Identifier: Apache-2.0
"""Explicit-context UBC initialization, alongside ubc_kvio_ext device operators."""

import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # noqa: F401


def create_context(library):
    return torch.classes.kvio_ubc.Context(library)


def aiv_init(context, regions, workspace, config, *, max_io, remote_bytes, fused_gather=False, urma_device=None):
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("UBC registration is forbidden during Graph capture")
    context.initialize(
        list(regions),
        list(workspace),
        urma_device or config.kvio_urma_device,
        config.kvio_urma_endpoint,
        config.kvio_urma_kernel,
        config.kvio_urma_aivs,
        getattr(config, "kvio_urma_window", 16),
        max_io,
        remote_bytes,
        fused_gather,
    )


def ub_is_ready(context):
    return context.is_ready()


def ub_get_resource_snapshot(context):
    names = ("logical_regions", "physical_mrs", "registered_bytes", "queue_nominal_bytes", "explicit_acl_bytes", "aivs")
    return dict(zip(names, context.stats()))


def aiv_destroy(context):
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("UBC destruction is forbidden during Graph capture")
    context.close()


def physical_device_id(logical_device):
    return torch.ops.kvio_ubc.physical_device_id(logical_device)
