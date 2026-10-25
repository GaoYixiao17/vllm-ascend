import types
import unittest

from client_timed_mp import analyze


class Timing(unittest.TestCase):
    def fixture(self):
        o = types.SimpleNamespace(
            output_tokens=2048,
            stable_begin=80,
            stable_end=1968,
            min_window_seconds=2,
            min_tokens=192,
            world_size=2,
            local_bs=2,
            warmup=False,
            max_receive_delay_ms=100,
        )
        e = [[1_000_000_000 + i * 10_000_000 + 100_000, 1_000_000_000 + i * 10_000_000, i * 4] for i in range(1, 513)]
        rows = [{"rank": r, "local": j, "events": [x[:] for x in e]} for r in range(2) for j in range(2)]
        samples = [
            {
                "begin_ns": 1_000_000_000 + i * 100_000_000,
                "end_ns": 1_000_000_001 + i * 100_000_000,
                "running": {"0": 2, "1": 2},
            }
            for i in range(60)
        ]
        return rows, samples, o

    def test_mtp_tokens_and_matching_clocks(self):
        a, b, o = self.fixture()
        d = analyze(a, b, o)
        self.assertTrue(d["formal_timing_passed"], d)
        self.assertAlmostEqual(d["client"]["mean_tpot_ms"], 2.5)
        self.assertLess(abs(d["client"]["global_tps"] - 1600), 5)

    def test_batch_drop_rejected(self):
        a, b, o = self.fixture()
        for s in b:
            s["running"]["1"] = 1
        d = analyze(a, b, o)
        self.assertFalse(d["formal_timing_passed"])
        self.assertIn("occupancy", d["timing_failure"])

    def test_backlog_rejected(self):
        a, b, o = self.fixture()
        for r in a:
            for e in r["events"]:
                e[0] += 200_000_000
        d = analyze(a, b, o)
        self.assertFalse(d["formal_timing_passed"])
        self.assertIn("backlog", d["timing_failure"])

    def test_too_short_window_rejected(self):
        a, b, o = self.fixture()
        o.min_window_seconds = 10
        d = analyze(a, b, o)
        self.assertFalse(d["formal_timing_passed"])


if __name__ == "__main__":
    unittest.main()
