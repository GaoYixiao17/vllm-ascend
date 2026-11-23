# SPDX-License-Identifier: Apache-2.0
"""Host geometry checks for the explicit remote Gather interface."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    path = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/urma_gather.py"
    spec = importlib.util.spec_from_file_location("fused_gather_test", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("offset,pages", [(-1, 1), (0, 0), (0, -1), (True, 1), (0, 1.0)])
def test_remote_plane_rejects_ambiguous_geometry(api, offset, pages):
    with pytest.raises(ValueError):
        api.RemotePlane(offset, pages)


@pytest.mark.parametrize("value_bytes", [0, 64])
def test_gather_maps_registered_plane_views_to_ids(api, value_bytes):
    key = torch.zeros(32, 656, dtype=torch.uint8)
    value = torch.zeros(32, value_bytes, dtype=torch.uint8)
    owner = api.UrmaGatherPool.__new__(api.UrmaGatherPool)
    owner.regions = [key.flatten()] + ([value.flatten()] if value_bytes else [])
    observed = {}

    def gather(*args, **kwargs):
        observed.update(kwargs)
        return args[-1]

    owner.gather = gather
    ready = object()
    k = api.RemotePlane(4096, 512)
    v = api.RemotePlane(1 << 22, 512) if value_bytes else None
    assert owner(None, None, None, None, key, value, k, v, ready, 4, 2080, 8) is ready
    assert observed == dict(
        key_mr=0,
        value_mr=1 if value_bytes else 0,
        remote_key=k,
        remote_value=v,
        key_bytes=656,
        value_bytes=value_bytes,
        page_size=4,
        control=2080,
    )
    with pytest.raises(ValueError, match="registered"):
        owner(None, None, None, None, key.clone(), value, k, v, ready, 4, 2080, 8)


def test_remote_plane_type_and_page_count_required_before_submission(api):
    owner = api.UrmaGatherPool.__new__(api.UrmaGatherPool)
    for k, v in ((torch.zeros(2), None), (api.RemotePlane(0, 2), api.RemotePlane(32, 3))):
        with pytest.raises(ValueError):
            owner.gather(
                None,
                None,
                None,
                None,
                None,
                key_mr=0,
                value_mr=1,
                remote_key=k,
                remote_value=v,
                key_bytes=656,
                value_bytes=64,
                page_size=4,
            )


@pytest.mark.parametrize(
    "config",
    [
        {"completion_interval": 0},
        {"completion_interval": 3},
        {"completion_interval": 32},
        {"completion_interval": True},
        {"max_inflight": 8},
        {"max_inflight": 8193},
        {"max_inflight": True},
    ],
)
def test_invalid_async_options_rejected_before_registration(api, config):
    with pytest.raises(ValueError, match="completion_interval|max_inflight"):
        api.UrmaGatherPool(
            [], library="unused", kernel="unused", endpoint="unused", device_name="unused", remote_bytes=4096, **config
        )
