import tempfile
import unittest
from pathlib import Path

from extrude_die_align.extrude_state_wal import (
    DieRulePolicy,
    ExtrudeCheckpoint,
    ExtrudeStateWalService,
    WalConflictError,
    WalFrozenError,
)


def _next_ckpt(rev: int, pol: DieRulePolicy, w0: float, step: int, src: str) -> ExtrudeCheckpoint:
    return ExtrudeCheckpoint(
        revision=rev,
        rule_version=pol.rule_version,
        policy_digest=pol.policy_digest(),
        weights=(w0, 0.0, 0.0, 0.0, 0.0),
        bias=0.5,
        velocity=(0.1, 0.0, 0.0, 0.0, 0.0),
        step=step,
        annealing_recommended=False,
        source_batch_id=src,
    )


class TestExtrudeStateWal(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ExtrudeStateWalService(":memory:")
        self.pol = DieRulePolicy()

    def tearDown(self) -> None:
        self.wal.close()

    def test_wal_initializes_default_rule_and_checkpoint(self) -> None:
        rev, pol = self.wal.get_active_policy()
        ckpt = self.wal.get_latest_checkpoint()
        self.assertEqual(rev, 1)
        self.assertEqual(pol.rule_version, "die-rule-v1")
        self.assertEqual(ckpt.step, 0)
        self.assertEqual(ckpt.weights, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_idempotent_replay_returns_deduplicated_without_bumping_revision(self) -> None:
        ckpt = _next_ckpt(2, self.pol, 0.25, 1, "b-001")
        r1 = self.wal.commit_batch("b-001", "hash-a", 1, "die-rule-v1", ckpt)
        r2 = self.wal.commit_batch("b-001", "hash-a", 1, "die-rule-v1", ckpt)
        self.assertEqual(r1.status, "committed")
        self.assertEqual(r1.revision, 2)
        self.assertEqual(r2.status, "deduplicated")
        self.assertEqual(r2.revision, 2)
        self.assertEqual(self.wal.get_latest_checkpoint().revision, 2)

    def test_optimistic_lock_rejects_stale_revision_and_payload_mismatch(self) -> None:
        ckpt1 = _next_ckpt(2, self.pol, 0.2, 1, "b-1")
        self.wal.commit_batch("b-1", "hash-1", 1, "die-rule-v1", ckpt1)
        with self.assertRaises(WalConflictError):
            self.wal.commit_batch("b-1", "hash-different", 2, "die-rule-v1", ckpt1)
        with self.assertRaises(WalConflictError):
            self.wal.commit_batch("b-2", "hash-2", 1, "die-rule-v1", ckpt1)

    def test_rollback_to_revision_freezes_superseded_batches_and_restores_weights(self) -> None:
        c1 = _next_ckpt(2, self.pol, 0.3, 1, "b-1")
        self.wal.commit_batch("b-1", "h1", 1, "die-rule-v1", c1)
        c2 = _next_ckpt(3, self.pol, 0.6, 2, "b-2")
        self.wal.commit_batch("b-2", "h2", 2, "die-rule-v1", c2)

        restored = self.wal.rollback_to_revision(target_revision=2, expected_revision=3)
        self.assertEqual(restored.revision, 4)
        self.assertEqual(restored.weights[0], 0.3)
        self.assertFalse(self.wal.is_batch_frozen("b-1"))
        self.assertTrue(self.wal.is_batch_frozen("b-2"))
        with self.assertRaises(WalFrozenError):
            self.wal.commit_batch("b-2", "h2", 4, "die-rule-v1", c2)

    def test_retract_batch_freezes_dependent_batches_and_restores_prior_checkpoint(self) -> None:
        c1 = _next_ckpt(2, self.pol, 0.4, 1, "b-1")
        self.wal.commit_batch("b-1", "h1", 1, "die-rule-v1", c1)
        c2 = _next_ckpt(3, self.pol, 0.8, 2, "b-2")
        self.wal.commit_batch("b-2", "h2", 2, "die-rule-v1", c2)

        restored = self.wal.retract_batch("b-1", expected_revision=3)
        self.assertEqual(restored.step, 0)
        self.assertTrue(self.wal.is_batch_frozen("b-1"))
        self.assertTrue(self.wal.is_batch_frozen("b-2"))

    def test_publish_rule_version_resets_velocity_and_persists_wal_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "ledger.sqlite3")
            wal = ExtrudeStateWalService(db_file)
            c1 = _next_ckpt(2, self.pol, 0.4, 1, "b-1")
            wal.commit_batch("b-1", "h1", 1, "die-rule-v1", c1)
            v2 = DieRulePolicy(rule_version="die-rule-v2", learning_rate=0.06)
            new_rev, _ = wal.publish_rule_version(v2, expected_revision=2)
            ckpt = wal.get_latest_checkpoint()
            self.assertEqual(new_rev, 3)
            self.assertEqual(ckpt.rule_version, "die-rule-v2")
            self.assertEqual(ckpt.velocity, (0.0, 0.0, 0.0, 0.0, 0.0))
            wal.close()


if __name__ == "__main__":
    unittest.main()
