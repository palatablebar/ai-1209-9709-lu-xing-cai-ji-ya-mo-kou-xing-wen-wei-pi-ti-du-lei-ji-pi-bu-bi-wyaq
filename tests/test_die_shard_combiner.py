import random
import unittest

from extrude_die_align.billet_batch_in import BilletObservation
from extrude_die_align.die_shard_combiner import DieShardCombinerService
from extrude_die_align.extrude_state_wal import DieRulePolicy
from extrude_die_align.ram_padding_zero import MaskedBilletSlot, RamPaddingMaskService


def _slot(idx: int, norm_vals: tuple[float, ...], rise: float, press: str = "PRESS-01", valid: bool = True) -> MaskedBilletSlot:
    obs = BilletObservation(
        press_id=press,
        lot_id="LOT-1",
        billet_id=f"B-{idx:03d}",
        seq_no=idx,
        ts_ms=1_700_000_000_000 + idx,
        billet_temp_c=485.0,
        ram_speed_mm_s=8.0,
        container_temp_c=430.0,
        die_bearing_temp_c=520.0,
        extrusion_ratio=25.0,
        exit_temp_rise_c=rise,
        is_padding=not valid,
    )
    return MaskedBilletSlot(
        observation=obs,
        is_valid=valid,
        mask_weight=1.0 if valid else 0.0,
        isolation_reason="" if valid else "padding_slot",
        raw_features=(485.0, 8.0, 430.0, 520.0, 25.0) if valid else (0.0,) * 5,
        normalized_features=norm_vals if valid else (0.0,) * 5,
        target_rise_c=rise if valid else 0.0,
    )


class TestDieShardCombiner(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DieRulePolicy()
        self.combiner = DieShardCombinerService(num_hash_buckets=8)
        self.weights = (0.2, -0.1, 0.3, 0.4, 0.05)
        self.bias = 1.5

    def test_hash_bucket_reduction_invariant_to_input_permutation(self) -> None:
        slots = [_slot(i, (0.1 * i, -0.2 * i, 0.05 * i, 0.3, -0.1), 10.0 + i * 0.5) for i in range(18)]
        c_fwd = self.combiner.reduce_shard_slots(0, slots, self.weights, self.bias, self.policy)
        r_fwd = self.combiner.combine_shards([c_fwd], self.policy)

        shuffled = list(slots)
        random.Random(77).shuffle(shuffled)
        c_rev = self.combiner.reduce_shard_slots(0, shuffled, self.weights, self.bias, self.policy)
        r_rev = self.combiner.combine_shards([c_rev], self.policy)

        self.assertEqual(r_fwd.reduction_digest, r_rev.reduction_digest)
        self.assertEqual(r_fwd.grad_weights_sum, r_rev.grad_weights_sum)
        self.assertEqual(r_fwd.grad_bias_sum, r_rev.grad_bias_sum)

    def test_multi_shard_merge_matches_single_shard_exact_sum(self) -> None:
        slots = [_slot(i, (0.2 * (i - 5), 0.1 * i, -0.1, 0.4, 0.2), 12.0 + 0.3 * i, press=f"PRESS-0{(i % 3) + 1}") for i in range(15)]
        single = self.combiner.combine_shards(
            [self.combiner.reduce_shard_slots(0, slots, self.weights, self.bias, self.policy)], self.policy
        )
        contribs = [
            self.combiner.reduce_shard_slots(sid, slots[sid::3], self.weights, self.bias, self.policy)
            for sid in range(3)
        ]
        sharded = self.combiner.combine_shards(contribs, self.policy)
        self.assertEqual(single.total_valid_count, sharded.total_valid_count)
        for a, b in zip(single.grad_weights_sum, sharded.grad_weights_sum):
            self.assertAlmostEqual(a, b, places=12)
        self.assertAlmostEqual(single.grad_bias_sum, sharded.grad_bias_sum, places=12)

    def test_compensated_sum_avoids_large_offset_gradient_loss(self) -> None:
        slots = [
            _slot(1, (1.0, 0.0, 0.0, 0.0, 0.0), 1e12),
            _slot(2, (1.0, 0.0, 0.0, 0.0, 0.0), -1e12),
            _slot(3, (1.0, 0.0, 0.0, 0.0, 0.0), -3.25),
        ]
        contrib = self.combiner.reduce_shard_slots(0, slots, (0.0,) * 5, 0.0, self.policy)
        reduced = self.combiner.combine_shards([contrib], self.policy)
        self.assertAlmostEqual(reduced.grad_bias_sum, 3.25, places=10)
        self.assertAlmostEqual(reduced.grad_weights_sum[0], 3.25, places=10)

    def test_outlier_weight_zeroed_while_long_tail_downweighted(self) -> None:
        normal = _slot(1, (1.0, 0.0, 0.0, 0.0, 0.0), 12.0)
        long_tail = _slot(2, (5.0, 0.0, 0.0, 0.0, 0.0), 18.0)
        outlier = _slot(3, (10.0, 0.0, 0.0, 0.0, 0.0), 99.0)
        self.assertEqual(self.combiner.compute_sample_weight(normal, self.policy), 1.0)
        self.assertAlmostEqual(self.combiner.compute_sample_weight(long_tail, self.policy), 3.5 / 5.0, places=12)
        self.assertEqual(self.combiner.compute_sample_weight(outlier, self.policy), 0.0)

    def test_combine_shards_rejects_stale_policy_digest(self) -> None:
        slots = [_slot(1, (0.1, 0.2, 0.3, 0.0, 0.0), 10.0)]
        contrib = self.combiner.reduce_shard_slots(0, slots, self.weights, self.bias, self.policy)
        new_policy = DieRulePolicy(rule_version="die-rule-v2")
        with self.assertRaises(ValueError):
            self.combiner.combine_shards([contrib], new_policy)


if __name__ == "__main__":
    unittest.main()
