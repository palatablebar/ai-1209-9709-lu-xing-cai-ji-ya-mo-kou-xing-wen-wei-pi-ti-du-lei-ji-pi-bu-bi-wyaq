import unittest

from extrude_die_align.billet_batch_in import BilletBatchIngestor, BilletObservation
from extrude_die_align.die_shard_combiner import DieShardCombinerService
from extrude_die_align.extrude_state_wal import DieRulePolicy, ExtrudeCheckpoint
from extrude_die_align.profile_temp_accum import ProfileTempAccumService
from extrude_die_align.ram_padding_zero import RamPaddingMaskService


def _billets(n: int) -> list[BilletObservation]:
    return [
        BilletObservation(
            press_id=f"PRESS-0{(i % 2) + 1}",
            lot_id="LOT-01",
            billet_id=f"B-{i:03d}",
            seq_no=i,
            ts_ms=1_700_000_000_000 + i * 100,
            billet_temp_c=480.0 + i * 0.8,
            ram_speed_mm_s=7.5 + i * 0.2,
            container_temp_c=428.0 + i * 0.3,
            die_bearing_temp_c=518.0 + i * 0.5,
            extrusion_ratio=25.0 + (i % 3),
            exit_temp_rise_c=15.0 + i * 0.4,
        )
        for i in range(n)
    ]


class TestProfileTempAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DieRulePolicy()
        self.ingestor = BilletBatchIngestor()
        self.masker = RamPaddingMaskService()
        self.combiner = DieShardCombinerService()
        self.accum = ProfileTempAccumService()

    def _run_reduce(self, records: list[BilletObservation], micro_size: int, shards: int, state=None, pol=None):
        p = pol or self.policy
        st = state or self.accum.initial_state(p)
        ing = self.ingestor.ingest_batch(
            "b", records, 1_700_000_000_000, 1_700_001_000_000, p.allow_late_ms, micro_size, shards, pad_to_full=True
        )
        buckets = []
        masked_slices = []
        for sl in ing.micro_batches:
            m = self.masker.mask_observations(sl.observations, p)
            masked_slices.append((sl.shard_id, m))
            buckets.append(self.masker.accumulate_moments(m, p))
        stats = self.masker.merge_moments(buckets, p)
        contribs = []
        for sid, m in masked_slices:
            n_slots = self.masker.normalize_slots(m, stats, p)
            contribs.append(self.combiner.reduce_shard_slots(sid, n_slots, st.weights, st.bias, p))
        red = self.combiner.combine_shards(contribs, p)
        return self.accum.apply_combined_reduction(st, red, p)

    def test_micro_batch_gradient_matches_full_batch_update(self) -> None:
        recs = _billets(11)
        r_micro = self._run_reduce(recs, micro_size=3, shards=2)
        r_full = self._run_reduce(recs, micro_size=11, shards=1)
        for w1, w2 in zip(r_micro.next_state.weights, r_full.next_state.weights):
            self.assertAlmostEqual(w1, w2, places=12)
        self.assertAlmostEqual(r_micro.next_state.bias, r_full.next_state.bias, places=12)
        self.assertEqual(r_micro.next_state.step, 1)

    def test_all_padding_batch_produces_zero_weight_update(self) -> None:
        init = self.accum.initial_state(self.policy)
        pads = [self.ingestor.make_padding_slot(0, 0, i) for i in range(4)]
        m = self.masker.mask_observations(pads, self.policy)
        stats = self.masker.merge_moments([self.masker.accumulate_moments(m, self.policy)], self.policy)
        n_slots = self.masker.normalize_slots(m, stats, self.policy)
        red = self.combiner.combine_shards(
            [self.combiner.reduce_shard_slots(0, n_slots, init.weights, init.bias, self.policy)], self.policy
        )
        res = self.accum.apply_combined_reduction(init, red, self.policy)
        self.assertTrue(res.skipped_empty)
        self.assertEqual(res.next_state.step, 0)
        self.assertEqual(res.next_state.weights, init.weights)

    def test_learning_rate_decays_and_momentum_accumulates_across_steps(self) -> None:
        recs = _billets(8)
        s1 = self._run_reduce(recs, micro_size=4, shards=1)
        s2 = self._run_reduce(recs, micro_size=4, shards=1, state=s1.next_state)
        self.assertAlmostEqual(s1.applied_lr, self.policy.learning_rate, places=12)
        self.assertAlmostEqual(s2.applied_lr, self.policy.learning_rate * self.policy.lr_decay, places=12)
        self.assertEqual(s2.next_state.step, 2)
        self.assertNotEqual(s2.next_state.velocity, (0.0,) * 5)

    def test_rule_version_change_resets_stale_momentum_velocity(self) -> None:
        recs = _billets(8)
        s1 = self._run_reduce(recs, micro_size=4, shards=1)
        v2 = DieRulePolicy(rule_version="die-rule-v2", learning_rate=0.05)
        s2 = self._run_reduce(recs, micro_size=4, shards=1, state=s1.next_state, pol=v2)
        self.assertTrue(s2.momentum_reset)
        self.assertEqual(s2.next_state.rule_version, "die-rule-v2")

    def test_gradient_norm_clipping_caps_extreme_step(self) -> None:
        tiny_cap = DieRulePolicy(max_grad_norm=0.5)
        recs = _billets(6)
        res = self._run_reduce(recs, micro_size=3, shards=1, pol=tiny_cap)
        self.assertTrue(res.was_clipped)
        self.assertAlmostEqual(res.clipped_grad_norm, 0.5, places=12)

    def test_state_from_checkpoint_detects_policy_digest_mismatch(self) -> None:
        v2 = DieRulePolicy(rule_version="die-rule-v2")
        ckpt = ExtrudeCheckpoint(
            revision=3,
            rule_version="die-rule-v1",
            policy_digest=self.policy.policy_digest(),
            weights=(0.1, 0.2, 0.3, 0.4, 0.5),
            bias=2.0,
            velocity=(1.0, 1.0, 1.0, 1.0, 1.0),
            step=4,
        )
        state, mismatch = self.accum.state_from_checkpoint(ckpt, v2)
        self.assertTrue(mismatch)
        self.assertEqual(state.velocity, (0.0,) * 5)


if __name__ == "__main__":
    unittest.main()
