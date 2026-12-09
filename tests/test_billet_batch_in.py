import unittest

from extrude_die_align.billet_batch_in import BilletBatchIngestor, BilletObservation


def _obs(
    billet_id: str,
    ts_ms: int,
    press_id: str = "PRESS-01",
    seq_no: int = 1,
    billet_temp_c: float = 482.0,
) -> BilletObservation:
    return BilletObservation(
        press_id=press_id,
        lot_id="LOT-01",
        billet_id=billet_id,
        seq_no=seq_no,
        ts_ms=ts_ms,
        billet_temp_c=billet_temp_c,
        ram_speed_mm_s=8.0,
        container_temp_c=430.0,
        die_bearing_temp_c=520.0,
        extrusion_ratio=26.0,
        exit_temp_rise_c=16.5,
    )


class TestBilletBatchIn(unittest.TestCase):
    def setUp(self) -> None:
        self.ingestor = BilletBatchIngestor()
        self.start_ms = 1_700_000_000_000
        self.end_ms = self.start_ms + 10_000

    def test_future_window_samples_are_blocked(self) -> None:
        records = [_obs("B-1", self.start_ms + 500), _obs("B-FUT", self.end_ms + 1)]
        report = self.ingestor.ingest_batch(
            "batch-fut", records, self.start_ms, self.end_ms, allow_late_ms=5000, micro_batch_size=4
        )
        self.assertEqual([r.billet_id for r in report.accepted], ["B-1"])
        self.assertEqual(report.rejected_future_count, 1)
        self.assertEqual(report.rejected_expired_count, 0)

    def test_expired_late_samples_are_rejected_and_late_tolerance_honored(self) -> None:
        records = [
            _obs("B-LATE-OK", self.start_ms - 4000),
            _obs("B-EXPIRED", self.start_ms - 6000),
        ]
        report = self.ingestor.ingest_batch(
            "batch-late", records, self.start_ms, self.end_ms, allow_late_ms=5000, micro_batch_size=4
        )
        self.assertEqual([r.billet_id for r in report.accepted], ["B-LATE-OK"])
        self.assertEqual(report.rejected_expired_count, 1)

    def test_canonical_sort_normalizes_shuffled_observations(self) -> None:
        r1 = _obs("B-2", self.start_ms + 100, press_id="PRESS-02", seq_no=2)
        r2 = _obs("B-1", self.start_ms + 200, press_id="PRESS-01", seq_no=1)
        r3 = _obs("B-1", self.start_ms + 300, press_id="PRESS-01", seq_no=3)
        ordered = self.ingestor.canonical_sort([r3, r1, r2])
        self.assertEqual([(r.press_id, r.billet_id, r.seq_no) for r in ordered], [
            ("PRESS-01", "B-1", 1),
            ("PRESS-01", "B-1", 3),
            ("PRESS-02", "B-2", 2),
        ])

    def test_micro_batch_chunking_adds_padding_slots(self) -> None:
        records = [_obs(f"B-{i}", self.start_ms + i * 100, seq_no=i) for i in range(5)]
        report = self.ingestor.ingest_batch(
            "batch-pad", records, self.start_ms, self.end_ms, micro_batch_size=4, num_shards=1, pad_to_full=True
        )
        self.assertEqual(len(report.micro_batches), 2)
        self.assertEqual(report.micro_batches[0].valid_slot_count, 4)
        self.assertEqual(report.micro_batches[1].valid_slot_count, 1)
        self.assertEqual(report.micro_batches[1].padding_slot_count, 3)
        self.assertEqual(report.padding_added_count, 3)

    def test_press_shard_partitioning_is_deterministic(self) -> None:
        s1 = self.ingestor.assign_press_shard("PRESS-03", 4)
        s2 = self.ingestor.assign_press_shard("PRESS-03", 4)
        self.assertEqual(s1, s2)
        self.assertIn(s1, range(4))

    def test_payload_digest_invariant_to_record_order_and_padding(self) -> None:
        a = _obs("B-A", self.start_ms + 100, seq_no=1)
        b = _obs("B-B", self.start_ms + 200, seq_no=2)
        pad = self.ingestor.make_padding_slot(0, 0, 0)
        d1 = self.ingestor.compute_payload_digest("b1", "die-rule-v1", self.start_ms, self.end_ms, [a, b])
        d2 = self.ingestor.compute_payload_digest("b1", "die-rule-v1", self.start_ms, self.end_ms, [b, pad, a])
        self.assertEqual(d1, d2)


if __name__ == "__main__":
    unittest.main()
