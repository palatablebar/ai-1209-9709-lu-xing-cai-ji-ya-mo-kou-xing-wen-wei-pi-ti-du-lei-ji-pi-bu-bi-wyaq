import unittest

from extrude_die_align.billet_batch_in import BilletObservation
from extrude_die_align.extrude_state_wal import DieRulePolicy, ExtrudeStateWalService
from extrude_die_align.profile_temp_accum import GradientStepResult, MomentumAccumState
from extrude_die_align.ram_padding_zero import MaskedBilletSlot
from extrude_die_align.tearing_risk_gate import TearingRiskGateService


def _slot(idx: int, z: float, die_temp: float = 520.0) -> MaskedBilletSlot:
    obs = BilletObservation(
        press_id="PRESS-01",
        lot_id="LOT-01",
        billet_id=f"B-{idx:03d}",
        seq_no=idx,
        ts_ms=1_700_000_000_000 + idx,
        billet_temp_c=485.0,
        ram_speed_mm_s=8.0,
        container_temp_c=430.0,
        die_bearing_temp_c=die_temp,
        extrusion_ratio=25.0,
        exit_temp_rise_c=16.0,
    )
    return MaskedBilletSlot(
        observation=obs,
        is_valid=True,
        mask_weight=1.0,
        isolation_reason="",
        raw_features=(485.0, 8.0, 430.0, die_temp, 25.0),
        normalized_features=(z, 0.0, 0.0, 0.0, 0.0),
        target_rise_c=16.0,
    )


def _step(pol: DieRulePolicy) -> GradientStepResult:
    st = MomentumAccumState(
        rule_version=pol.rule_version,
        policy_digest=pol.policy_digest(),
        weights=(0.1, 0.0, 0.0, 0.0, 0.0),
        bias=1.0,
        velocity=(0.0,) * 5,
        bias_velocity=0.0,
        step=1,
    )
    return GradientStepResult(
        next_state=st,
        applied_lr=pol.learning_rate,
        applied_momentum=pol.momentum,
        raw_grad_norm=1.0,
        clipped_grad_norm=1.0,
        was_clipped=False,
        skipped_empty=False,
        momentum_reset=False,
        mean_loss=0.5,
    )


class TestTearingRiskGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DieRulePolicy()
        self.gate = TearingRiskGateService()

    def test_outlier_billet_quarantined_while_long_tail_retained(self) -> None:
        slots = [_slot(1, 0.5), _slot(2, 4.5), _slot(3, 9.0)]
        decision = self.gate.evaluate_slots("b-tail", slots, _step(self.policy), self.policy, expected_revision=1)
        self.assertEqual(decision.normal_count, 1)
        self.assertEqual(decision.long_tail_count, 1)
        self.assertEqual(decision.quarantined_count, 1)
        by_id = {a.billet_id: a for a in decision.assessments}
        self.assertEqual(by_id["B-002"].disposition, "long_tail_downweighted")
        self.assertGreater(by_id["B-002"].effective_weight, 0.0)
        self.assertEqual(by_id["B-003"].disposition, "quarantined")
        self.assertEqual(by_id["B-003"].effective_weight, 0.0)

    def test_high_bearing_temp_triggers_annealing_recommendation(self) -> None:
        slots = [_slot(1, 0.5, die_temp=582.0)]
        decision = self.gate.evaluate_slots("b-hot", slots, _step(self.policy), self.policy, expected_revision=1)
        self.assertTrue(decision.annealing_recommended)
        self.assertEqual(decision.risk_level, "critical")

    def test_stale_rule_version_is_blocked_by_gate(self) -> None:
        wal = ExtrudeStateWalService(":memory:")
        v2 = DieRulePolicy(rule_version="die-rule-v2")
        wal.publish_rule_version(v2, expected_revision=1)
        decision = self.gate.evaluate_slots(
            "b-stale-ver", [_slot(1, 0.2)], _step(self.policy), self.policy, expected_revision=2, wal_service=wal
        )
        self.assertFalse(decision.approved)
        self.assertIn("stale_rule_version", decision.block_reason)
        wal.close()

    def test_stale_revision_is_blocked_by_gate(self) -> None:
        wal = ExtrudeStateWalService(":memory:")
        v2 = DieRulePolicy(rule_version="die-rule-v2")
        wal.publish_rule_version(v2, expected_revision=1)
        decision = self.gate.evaluate_slots(
            "b-stale-rev", [_slot(1, 0.2)], _step(v2), v2, expected_revision=1, wal_service=wal
        )
        self.assertFalse(decision.approved)
        self.assertIn("stale_revision", decision.block_reason)
        wal.close()

    def test_frozen_batch_id_is_blocked_by_gate(self) -> None:
        wal = ExtrudeStateWalService(":memory:")
        ckpt = wal.get_latest_checkpoint()
        wal.commit_batch("b-frz", "dig-1", expected_revision=1, rule_version="die-rule-v1", next_checkpoint=ckpt)
        wal.rollback_to_revision(target_revision=1, expected_revision=2)
        decision = self.gate.evaluate_slots(
            "b-frz", [_slot(1, 0.2)], _step(self.policy), self.policy, expected_revision=3, wal_service=wal
        )
        self.assertFalse(decision.approved)
        self.assertIn("frozen", decision.block_reason)
        wal.close()


if __name__ == "__main__":
    unittest.main()
