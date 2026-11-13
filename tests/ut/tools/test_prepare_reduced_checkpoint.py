# SPDX-License-Identifier: Apache-2.0
"""Checkpoint extraction preserves payloads and excludes main/draft layers."""
import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from benchmarks.sparse_kv_offload.prepare_reduced_checkpoint import add_draft, prepare


def test_reduction_preserves_weight_and_scale_bytes_without_changing_source(tmp_path):
    source, output = tmp_path / "original", tmp_path / "derived"
    source.mkdir()
    config = dict(
        num_hidden_layers=3,
        num_nextn_predict_layers=1,
        indexer_types=["full", "shared", "full"],
        mlp_layer_types=["dense", "sparse", "sparse"],
    )
    (source / "config.json").write_text(json.dumps(config))
    tensors = {
        "model.embed_tokens.weight": torch.arange(16).reshape(4, 4).bfloat16(),
        "model.layers.0.weight": torch.tensor([-128, 0, 127], dtype=torch.int8),
        "model.layers.1.weight_scale": torch.tensor([0.125, 1.25], dtype=torch.float32),
        "model.layers.2.weight": torch.arange(5),
        "model.layers.3.weight": torch.arange(7),
        "model.norm.weight": torch.ones(4),
        "lm_head.weight": torch.arange(4).reshape(2, 2).bfloat16(),
    }
    save_file(tensors, str(source / "part.safetensors"))
    (source / "quant_model_description.json").write_text(json.dumps({name: "FLOAT" for name in tensors}))
    (source / "tokenizer_config.json").write_text('{"test": true}')
    original = (source / "part.safetensors").read_bytes()
    prepare(source, output, 2)
    assert (source / "part.safetensors").read_bytes() == original
    assert json.loads((source / "config.json").read_text()) == config
    derived = json.loads((output / "config.json").read_text())
    assert derived["num_hidden_layers"] == 2 and derived["num_nextn_predict_layers"] == 0
    assert derived["indexer_types"] == ["full", "shared"]
    expected = {name for name in tensors if ".layers.2." not in name and ".layers.3." not in name}
    index = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    assert set(index) == expected
    assert set(json.loads((output / "quant_model_description.json").read_text())) == expected
    for name in expected:
        with safe_open(output / index[name], framework="pt", device="cpu") as reader:
            actual = reader.get_tensor(name)
            assert actual.dtype == tensors[name].dtype
            assert torch.equal(actual.view(torch.uint8), tensors[name].view(torch.uint8))
    assert json.loads((output / "derivation.json").read_text())["status"] == "complete"
    with pytest.raises(FileExistsError):
        prepare(source, output, 2)
    mtp = tmp_path / "with-mtp"
    add_draft(source, output, mtp)
    config_mtp = json.loads((mtp / "config.json").read_text())
    assert config_mtp["num_hidden_layers"] == 2 and config_mtp["num_nextn_predict_layers"] == 1
    with safe_open(mtp / "quant_model_weights-mtp.safetensors", framework="pt", device="cpu") as reader:
        assert reader.keys() == ["model.layers.2.weight"]
        assert torch.equal(reader.get_tensor("model.layers.2.weight"), tensors["model.layers.3.weight"])
    assert (mtp / next(output.glob("*.safetensors")).name).stat().st_ino == next(
        output.glob("*.safetensors")
    ).stat().st_ino


@pytest.mark.parametrize("layers", [0, 3, 4])
def test_reduction_rejects_invalid_layer_count(tmp_path, layers):
    (tmp_path / "config.json").write_text('{"num_hidden_layers": 3}')
    with pytest.raises(ValueError, match="fewer layers"):
        prepare(tmp_path, tmp_path / "derived", layers)
