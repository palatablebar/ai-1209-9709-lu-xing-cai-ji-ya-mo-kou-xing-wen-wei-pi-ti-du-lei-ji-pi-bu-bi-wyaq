import unittest

from extrude_die_align.billet_batch_in import BilletBatchIngestor, BilletObservation
from extrude_die_align.die_check_audit import DieCheckAuditService
from extrude_die_align.extrude_state_wal import DieRulePolicy, ExtrudeStateWalService
from extrude_die_align.profile_temp_accum import GradientStepResult, MomentumAccumState
from extrude_die_align.tearing_risk_gate import TearingGateDecision


def _state(pol: DieRulePolicy, w0: float, bias: float = 1.0) -> MomentumAccumState:
    return MomentumAccumState(
        rule_version=pol.rule_version,
        policy_digest=pol.policy_digest(),
        weights=(w0, 0.0, 0.0, 0.0, 0.0),
        bias=bias,
        velocity=(0.0,) * 5,
        bias_velocity=0.0,
        step=1,
    )


def _gate(batch_id: str, pol: DieRulePolicy, approved: bool = True, anneal: bool = False) -> TearingGateDecision:
    return TearingGateDecision(
        batch_id=batch_id,
        rule_version=pol.rule_version,
        expected_revision=1,
        approved=approved,
        block_reason="" if approved else "stale_revision",
        normal_count=4,
        long_tail_count=1,
        quarantined_count=0,
        masked_count=0,
        peak_die_temp_c=581.0 if anneal else 525.0,
        tearing_risk_score=0.9 if anneal else 0.1,
        annealing_recommended=anneal,
        risk_level="critical" if anneal else "elevated",
        assessments=(),
    )


class TestDieCheckAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DieRulePolicy()
        self.audit = DieCheckAuditService()
        self.ingestor = BilletBatchIngestor()
        self.wal = ExtrudeStateWalService(":memory:")
        obs = BilletObservation("PRESS-01", "LOT-1", "B-1", 1, 1_700_000_000_500, 480.0, 8.0, 430.0, 520.0, 25.0, 14.0)
        self.ing = self.ingestor.ingest_batch("b-audit", [obs], 1_700_000_000_000, 1_700_000_010_000, micro_batch_size=2)

    def tearDown(self) -> None:
        self.wal.close()

    def test_parity_summary_passes_when_weights_match_within_tolerance(self) -> None:
        s1 = _state(self.policy, 0.123456789012)
        s2 = _state(self.policy, 0.123456789012)
        summary = self.audit.compute_parity_summary("b-audit", 1, s1, s2, self.ing, _gate("b-audit", self.policy), self.policy)
        self.assertTrue(summary.parity_passed)
        self.assertEqual(summary.max_weight_delta, 0.0)

    def test_parity_summary_flags_drift_above_tolerance(self) -> None:
        s1 = _state(self.policy, 0.12)
        s2 = _state(self.policy, 0.12 + 1e-4)
        summary = self.audit.compute_parity_summary("b-audit", 1, s1, s2, self.ing, _gate("b-audit", self.policy), self.policy)
        self.assertFalse(summary.parity_passed)
        self.assertGreater(summary.max_weight_delta, self.policy.max_parity_delta)

    def test_record_sync_persists_audit_history_and_counts(self) -> None:
        s1 = _state(self.policy, 0.2)
        gate = _gate("b-audit", self.policy, anneal=True)
        summary = self.audit.compute_parity_summary("b-audit", 1, s1, s1, self.ing, gate, self.policy)
        rep = self.audit.record_sync(self.wal, summary, gate, write_wal=True)
        self.assertEqual(rep.status, "reconciled")
        rows = self.audit.fetch_audit_history(self.wal)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["annealing_recommended"])

    def test_fetch_audit_history_filters_by_batch_id(self) -> None:
        s1 = _state(self.policy, 0.2)
        g1 = _gate("batch-x", self.policy)
        g2 = _gate("batch-y", self.policy)
        self.audit.record_sync(self.wal, self.audit.compute_parity_summary("batch-x", 1, s1, s1, self.ing, g1, self.policy), g1)
        self.audit.record_sync(self.wal, self.audit.compute_parity_summary("batch-y", 2, s1, s1, self.ing, g2, self.policy), g2)
        filtered = self.audit.fetch_audit_history(self.wal, batch_id="batch-x")
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["batch_id"], "batch-x")

    def test_audit_records_rollback_and_retraction_events(self) -> None:
        ckpt = self.wal.get_latest_checkpoint()
        self.wal.commit_batch("b-rb", "dig-1", 1, "die-rule-v1", ckpt)
        self.wal.rollback_to_revision(1, 2)
        rows = self.audit.fetch_audit_history(self.wal)
        self.assertEqual(rows[0]["event_type"], "rollback")
        self.assertEqual(rows[0]["status"], "frozen_superseded")


if __name__ == "__main__":
    unittest.main()
