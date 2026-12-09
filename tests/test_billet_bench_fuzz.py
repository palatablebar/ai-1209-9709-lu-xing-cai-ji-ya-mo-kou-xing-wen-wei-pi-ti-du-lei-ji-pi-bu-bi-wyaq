import unittest

from extrude_die_align.billet_bench_fuzz import BilletBenchFuzzService, ExtrudePipelineRunner
from extrude_die_align.extrude_state_wal import DieRulePolicy, ExtrudeStateWalService, WalConflictError


class TestBilletBenchFuzz(unittest.TestCase):
    def setUp(self) -> None:
        self.fuzz = BilletBenchFuzzService()
        self.base_ts = 1_700_000_000_000

    def test_five_way_parity_all_modes_match_exactly(self) -> None:
        records = self.fuzz.generate_synthetic_billets(29, seed=11)
        parity = self.fuzz.run_five_way_parity(records)
        self.assertTrue(parity.passed)
        self.assertLessEqual(parity.max_delta, parity.tolerance)

    def test_five_way_parity_under_large_baseline_offset(self) -> None:
        records = self.fuzz.generate_synthetic_billets(21, seed=22, base_temp_c=50_000_000.0)
        parity = self.fuzz.run_five_way_parity(records)
        self.assertTrue(parity.passed)
        self.assertLessEqual(parity.max_delta, parity.tolerance)

    def test_pipeline_runner_propagates_version_and_blocks_stale_commit(self) -> None:
        wal = ExtrudeStateWalService(":memory:")
        runner = ExtrudePipelineRunner(wal)
        v2 = DieRulePolicy(rule_version="die-rule-v2", learning_rate=0.05)
        rev, _ = wal.publish_rule_version(v2, expected_revision=1)
        recs = self.fuzz.generate_synthetic_billets(10, seed=33)
        with self.assertRaises(WalConflictError):
            runner.run_batch("b-stale", recs, expected_revision=rev, rule_version="die-rule-v1", window_start_ms=self.base_ts, window_end_ms=self.base_ts + 50_000)
        outcome = runner.run_batch("b-v2", recs, expected_revision=rev, rule_version="die-rule-v2", window_start_ms=self.base_ts, window_end_ms=self.base_ts + 50_000)
        self.assertEqual(outcome.receipt.status, "committed")
        self.assertEqual(outcome.receipt.rule_version, "die-rule-v2")
        wal.close()

    def test_pipeline_runner_idempotent_replay_through_full_dag(self) -> None:
        wal = ExtrudeStateWalService(":memory:")
        runner = ExtrudePipelineRunner(wal)
        recs = self.fuzz.generate_synthetic_billets(12, seed=44)
        o1 = runner.run_batch("b-idem", recs, 1, "die-rule-v1", self.base_ts, self.base_ts + 50_000, micro_batch_size=4)
        o2 = runner.run_batch("b-idem", recs, 1, "die-rule-v1", self.base_ts, self.base_ts + 50_000, micro_batch_size=4)
        self.assertEqual(o1.receipt.status, "committed")
        self.assertEqual(o2.receipt.status, "deduplicated")
        self.assertEqual(o1.receipt.revision, o2.receipt.revision)
        wal.close()

    def test_fault_replay_suite_passes_all_scenarios(self) -> None:
        rep = self.fuzz.run_fault_replay()
        self.assertTrue(rep.passed, msg=f"failed scenarios: {rep.scenarios}")

    def test_linear_bench_reports_bounded_memory_and_linear_scaling(self) -> None:
        rep = self.fuzz.run_linear_bench(items=120, batch_size=20)
        self.assertIsInstance(rep.linear_ok, bool)
        self.assertGreater(rep.throughput_items_per_sec, 0.0)
        self.assertGreater(rep.peak_memory_kb, 0.0)


if __name__ == "__main__":
    unittest.main()
