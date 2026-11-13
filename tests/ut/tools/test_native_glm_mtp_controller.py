# SPDX-License-Identifier: Apache-2.0
"""Native model launches must contain real endpoint/artifact configuration."""
import importlib.util
import json
import shlex
from pathlib import Path
from types import SimpleNamespace


def test_native_controller_prepares_only_real_urma(monkeypatch, tmp_path):
    scripts = Path(__file__).resolve().parents[3] / "benchmarks/sparse_kv_offload"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("native_glm_controller", scripts / "run_native_glm_mtp.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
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
        prefill_device="0",
        decode_device="1",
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
