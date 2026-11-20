# SPDX-License-Identifier: Apache-2.0
import importlib.util
import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[3] / "benchmarks/ubc_fuse/measure_latency.py"
SPEC = importlib.util.spec_from_file_location("measure_latency", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class StreamingLatencyTest(unittest.TestCase):
    def measure(self, choices, count=4):
        records = [{"choices": [choice]} for choice in choices]
        records.append({"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": count}})
        stream = b": keepalive\n" + b"".join(b"data: " + json.dumps(r).encode() + b"\n\n" for r in records)
        stream += b"data: [DONE]\n\n"
        with (
            patch.object(MODULE.urllib.request, "urlopen", return_value=io.BytesIO(stream)),
            patch.object(MODULE.time, "perf_counter", side_effect=[100, 101, 103, 104]),
        ):
            return MODULE.measure("http://localhost", {"prompt": [1, 2, 3], "max_tokens": 4})

    def test_grouped_draft_tokens_use_token_count_for_tpot(self):
        result = self.measure([{"token_ids": [1, 2, 3]}, {"token_ids": [4]}])
        self.assertEqual(result["token_ids"], [1, 2, 3, 4])
        self.assertEqual(result["ttft_ms"], 1000)
        self.assertAlmostEqual(result["tpot_ms"], 2000 / 3)
        self.assertEqual(result["e2e_ms"], 4000)
        self.assertEqual(result["events"][0]["token_count"], 3)

    def test_usage_counts_tokens_when_stream_has_text_only(self):
        result = self.measure([{"text": "hello"}, {"text": " world"}])
        self.assertEqual(result["output_tokens"], 4)
        self.assertEqual(result["token_ids"], [])
        self.assertAlmostEqual(result["tpot_ms"], 2000 / 3)

    def test_rejects_truncated_response(self):
        with self.assertRaisesRegex(ValueError, "Incomplete stream"):
            self.measure([{"token_ids": [1]}, {"token_ids": [2]}], count=2)

    def test_rejects_token_ids_disagreeing_with_usage(self):
        with self.assertRaisesRegex(ValueError, "disagree with usage"):
            self.measure([{"token_ids": [1]}, {"token_ids": [2]}])


if __name__ == "__main__":
    unittest.main()
