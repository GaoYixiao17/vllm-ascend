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


def aiv_init_wire(context, regions, workspace, config, *, max_io, remote_bytes, fused_gather=False, urma_device=None):
    """UB-G wire bootstrap phase 1: local jetty/QPs and region registration.

    No endpoint file: the server's TP toward this client exists only after
    this returns, so the OOB descriptor exchange (config.kvio_urma_bootstrap)
    runs between this and aiv_attach. requested_transport: 0 RTP, 1 CTP,
    -1 defers to UMC_JETTY_TP inside the native library.
    """
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("UBC registration is forbidden during Graph capture")
    context.initialize_wire(
        list(regions),
        list(workspace),
        urma_device or config.kvio_urma_device,
        config.kvio_urma_aivs,
        getattr(config, "kvio_urma_window", 16),
        max_io,
        remote_bytes,
        fused_gather,
        getattr(config, "kvio_urma_transport", -1),
    )


def aiv_attach(context, desc_line, kernel):
    """UB-G wire bootstrap phase 2: import from the live DESC answer."""
    if torch.npu.is_current_stream_capturing():
        raise RuntimeError("UBC attach is forbidden during Graph capture")
    context.attach_wire(desc_line, kernel)


def local_eid(context):
    """The created local jetty's EID text, for the OOB announce."""
    return context.local_eid()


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
