# SPDX-License-Identifier: Apache-2.0
"""Native model launches must contain real endpoint/artifact configuration."""

import importlib.util
import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_native_controller_prepares_only_real_urma(monkeypatch, tmp_path, tp):
    scripts = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("native_glm_controller", scripts / "run_native_glm_mtp.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runtime = tmp_path / "set_env.sh"
    runtime.write_text("#!/bin/sh\n")
    original_options = runner.options

    def options(arguments, output):
        result = original_options(arguments, output)
        result.env = runtime
        return result

    monkeypatch.setattr(runner, "options", options)
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            dict(
                architectures=["GlmMoeDsaForCausalLM"],
                num_hidden_layers=10,
                num_nextn_predict_layers=1,
                index_topk=2048,
            )
        )
    )
    args = SimpleNamespace(
        model=model,
        output=tmp_path / "run",
        endpoint=tmp_path / "endpoint.yaml",
        library=tmp_path / "libkvio_urma.so",
        kernel=tmp_path / "kernel.o",
        prefill_device=",".join(map(str, range(tp))),
        decode_device=",".join(map(str, range(tp) if tp == 8 else range(tp, 2 * tp))),
        tensor_parallel_size=tp,
        prefill_host="192.0.2.10" if tp == 8 else "127.0.0.1",
        urma_devices="{}",
        port_base=8946,
        hccl_base=59100,
        prompt_tokens=2303,
        output_tokens=12,
        rounds=2,
    )
    _, run, config = runner.prepare(args, "native")
    for role in ["prefill", "decode"]:
        lines = (run / f"launch-{role}.sh").read_text().splitlines()
        command = shlex.split(next(s for s in lines if s.startswith("exec ")))[1:]
        transfer = json.loads(command[command.index("--kv-transfer-config") + 1])
        assert transfer["kv_connector_extra_config"]["transfer_backend"] == "kvio"
        assert "kvio_mock" not in transfer["kv_connector_extra_config"]
        if role == "decode":
            additional = json.loads(command[command.index("--additional-config") + 1])["sparse_kv_offload_config"]
            assert "kvio_mock" not in additional
            assert additional["kvio_urma_endpoint"] == str(args.endpoint)
            assert additional["kvio_urma_library"] == str(args.library)
            assert additional["kvio_urma_kernel"] == str(args.kernel)
    assert config["transport"] == "native_URMA"
