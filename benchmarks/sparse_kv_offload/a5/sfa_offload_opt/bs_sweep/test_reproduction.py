"""CPU-only regression for fresh-run staging and complete HBM reference checks."""

import ast
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class ReproductionTest(unittest.TestCase):
    def test_stage_both_nodes_and_refuse_overwrite(self):
        bundle = Path(__file__).resolve().parent
        helper = module("stage_reproduction", bundle / "stage_reproduction.py")
        for node in ["100", "112"]:
            with self.subTest(node=node), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                result = helper.stage(
                    bundle, node, root, "test1", Path("/tmp/test-report"), Path("/data/input"), Path("/data/kv")
                )
                for mode, case in result["cases"].items():
                    config = json.loads((root / case / "command.json").read_text())
                    self.assertIn("--enable-prefix-caching", config)
                    self.assertEqual(config[config.index("--num-gpu-blocks-override") + 1], "2048")
                    self.assertEqual(
                        json.loads(config[config.index("--additional-config") + 1])["sparse_kv_offload_config"][
                            "enabled"
                        ],
                        mode == "offload",
                    )
                    paths = (root / case / "bootstrap/benchmark_paths.py").read_text()
                    self.assertIn("/data/input", paths)
                    self.assertIn("/data/kv", paths)
                    self.assertIn(case, paths)
                driver = (root / "bs_sweep_test1_run_matched_hot_sweep.py").read_text()
                self.assertIn("bs{bs}-test1-matched-", driver)
                self.assertIn("bs{bs}-test1-hbm-reference-", driver)
                self.assertIn("bs_sweep_test1_prepare_matched_hot_sweep.py", driver)
                for file in root.rglob("*.py"):
                    ast.parse(file.read_text())
                with self.assertRaises(FileExistsError):
                    helper.stage(bundle, node, root, "test1", Path("/tmp/test-report"))

    def test_full_reference_validation(self):
        client = module("matched_client", Path(__file__).resolve().parent / "scripts/client_timed_matched_hbm.py")
        tokens = list(range(2048))
        rows = [{"rank": rank, "response": {"choices": [{"token_ids": tokens}]}} for rank in [0, 1]]
        client.validate_outputs(rows, {"0": tokens, "1": tokens}, 2048)
        with self.assertRaisesRegex(AssertionError, "short HBM"):
            client.validate_outputs(rows, {"0": tokens[:512], "1": tokens}, 2048)
        wrong = tokens.copy()
        wrong[-1] = -1
        with self.assertRaisesRegex(AssertionError, "HBM mismatch"):
            client.validate_outputs(rows, {"0": wrong, "1": tokens}, 2048)
        with self.assertRaisesRegex(AssertionError, "incomplete output"):
            client.validate_outputs(rows, {"0": tokens, "1": tokens}, 2049)


if __name__ == "__main__":
    unittest.main()
