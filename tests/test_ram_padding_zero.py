import math
import unittest

from extrude_die_align.billet_batch_in import BilletBatchIngestor, BilletObservation
from extrude_die_align.extrude_state_wal import DieRulePolicy
from extrude_die_align.ram_padding_zero import RamPaddingMaskService


def _mk(billet_id: str, billet_t: float, ram_s: float = 8.0, cont_t: float = 430.0, die_t: float = 520.0, ratio: float = 25.0, rise: float = 15.0, seq: int = 1) -> BilletObservation:
    return BilletObservation(
        press_id="PRESS-01",
        lot_id="LOT-01",
        billet_id=billet_id,
        seq_no=seq,
        ts_ms=1_700_000_001_000 + seq,
        billet_temp_c=billet_t,
        ram_speed_mm_s=ram_s,
        container_temp_c=cont_t,
        die_bearing_temp_c=die_t,
        extrusion_ratio=ratio,
        exit_temp_rise_c=rise,
    )


class TestRamPaddingZero(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DieRulePolicy()
        self.masker = RamPaddingMaskService()
        self.ingestor = BilletBatchIngestor()

    def test_padding_slots_excluded_from_moments_and_normalized_zero(self) -> None:
        valid = [_mk("B-1", 480.0, seq=1), _mk("B-2", 490.0, seq=2)]
        pads = [self.ingestor.make_padding_slot(0, 0, i) for i in range(6)]
        slots = self.masker.mask_observations(valid + pads, self.policy)
        bucket = self.masker.accumulate_moments(slots, self.policy)
        stats = self.masker.merge_moments([bucket], self.policy)
        normed = self.masker.normalize_slots(slots, stats, self.policy)

        self.assertEqual(stats.valid_count, 2)
        self.assertEqual(stats.padding_masked_count, 6)
        self.assertAlmostEqual(stats.means[0], 485.0, places=12)
        for slot in normed:
            if slot.observation.is_padding:
                self.assertFalse(slot.is_valid)
                self.assertEqual(slot.mask_weight, 0.0)
                self.assertEqual(slot.normalized_features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_thermocouple_sentinel_and_non_finite_values_isolated(self) -> None:
        recs = [
            _mk("B-OK1", 480.0, seq=1),
            _mk("B-OK2", 484.0, seq=2),
            _mk("B-SENT", -999.0, seq=3),
            _mk("B-NAN", float("nan"), seq=4),
            _mk("B-INF", 482.0, die_t=float("inf"), seq=5),
        ]
        slots = self.masker.mask_observations(recs, self.policy)
        bucket = self.masker.accumulate_moments(slots, self.policy)
        stats = self.masker.merge_moments([bucket], self.policy)
        self.assertEqual(stats.valid_count, 2)
        self.assertEqual(stats.sentinel_isolated_count, 3)
        self.assertAlmostEqual(stats.means[0], 482.0, places=12)

    def test_shifted_moments_resist_large_baseline_offset_cancellation(self) -> None:
        base = 1_000_000_000.0
        deltas = [1.0, 2.0, 3.0, 4.0]
        recs = [_mk(f"B-{i}", base + d, ram_s=base + 2.0 * d, seq=i) for i, d in enumerate(deltas)]
        slots = self.masker.mask_observations(recs, self.policy)
        bucket = self.masker.accumulate_moments(slots, self.policy)
        stats = self.masker.merge_moments([bucket], self.policy)
        self.assertAlmostEqual(stats.means[0], base + 2.5, places=6)
        self.assertAlmostEqual(stats.stds[0], math.sqrt(1.25), places=9)
        self.assertAlmostEqual(stats.stds[1], math.sqrt(5.0), places=9)

    def test_zero_variance_features_apply_min_scale_floor(self) -> None:
        recs = [_mk(f"B-{i}", 485.0, ram_s=8.0, cont_t=430.0, die_t=520.0, ratio=25.0, seq=i) for i in range(4)]
        slots = self.masker.mask_observations(recs, self.policy)
        bucket = self.masker.accumulate_moments(slots, self.policy)
        stats = self.masker.merge_moments([bucket], self.policy)
        self.assertEqual(stats.zero_var_dims, (0, 1, 2, 3, 4))
        self.assertTrue(all(s == self.policy.min_scale_floor for s in stats.scales))
        normed = self.masker.normalize_slots(slots, stats, self.policy)
        self.assertTrue(all(all(math.isfinite(x) for x in s.normalized_features) for s in normed))

    def test_parallel_moment_merge_matches_single_bucket(self) -> None:
        recs = [_mk(f"B-{i}", 475.0 + i * 1.7, ram_s=7.0 + 0.3 * i, seq=i) for i in range(9)]
        all_slots = self.masker.mask_observations(recs, self.policy)
        single_stats = self.masker.merge_moments([self.masker.accumulate_moments(all_slots, self.policy)], self.policy)
        b1 = self.masker.accumulate_moments(all_slots[:3], self.policy)
        b2 = self.masker.accumulate_moments(all_slots[3:7], self.policy)
        b3 = self.masker.accumulate_moments(all_slots[7:], self.policy)
        merged_stats = self.masker.merge_moments([b2, b3, b1], self.policy)
        for m1, m2 in zip(single_stats.means, merged_stats.means):
            self.assertAlmostEqual(m1, m2, places=12)
        for s1, s2 in zip(single_stats.stds, merged_stats.stds):
            self.assertAlmostEqual(s1, s2, places=12)

    def test_moment_merge_rejects_mismatched_rule_version(self) -> None:
        recs = [_mk("B-1", 480.0, seq=1)]
        slots = self.masker.mask_observations(recs, self.policy)
        bucket = self.masker.accumulate_moments(slots, self.policy)
        v2 = DieRulePolicy(rule_version="die-rule-v2")
        with self.assertRaises(ValueError):
            self.masker.merge_moments([bucket], v2)


if __name__ == "__main__":
    unittest.main()
