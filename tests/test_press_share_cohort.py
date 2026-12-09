"""Tests for press-cohort compensation sharing, press-level isolation, per-press
annealing alerts, batch-invariance, atomic same-version publication and the 2x budget.

These tests encode the six guarantees from the task:

1. judge which presses may share compensation (cohort scope);
2. isolated press readings never change healthy-press compensation (exact firewall);
3. annealing reminders always name the exact press that must stop;
4. out-of-order readings and micro-batch size changes keep scope/compensation/alerts equal;
5. concurrent checks publish compensation and alerts under one coherent version;
6. 1000 billets stay within 2x of the current version's time and peak memory.
"""

from __future__ import annotations

import json
import threading
import unittest
from typing import Any

from extrude_die_align.billet_batch_in.contracts import BilletObservation
from extrude_die_align.billet_bench_fuzz import BilletBenchFuzzService
from extrude_die_align.extrude_state_wal.contracts import DieRulePolicy
from extrude_die_align.press_share_cohort import (
    PressCompensationRegistry,
    PressShareCheckService,
    PressShareConfig,
    PressPublicationConflict,
    analyze_press_sharing,
)

BASE_TS = 1_700_000_000_000


def _obs(
    press: str,
    idx: int,
    *,
    die: float = 518.0,
    billet: float = 482.0,
    ram: float = 7.8,
    container: float = 430.0,
    ratio: float = 25.0,
    rise: float | None = None,
    ts_offset: int | None = None,
) -> BilletObservation:
    if rise is None:
        rise = 18.0 + 0.42 * (billet - 482.0) + 2.1 * (ram - 7.5) + 0.15 * (ratio - 24.0)
    return BilletObservation(
        press_id=press,
        lot_id="LOT-T",
        billet_id=f"B-{press}-{idx:04d}",
        seq_no=idx,
        ts_ms=BASE_TS + (idx if ts_offset is None else ts_offset) * 250,
        billet_temp_c=billet,
        ram_speed_mm_s=ram,
        container_temp_c=container,
        die_bearing_temp_c=die,
        extrusion_ratio=ratio,
        exit_temp_rise_c=rise,
    )


def _healthy_fleet() -> list[BilletObservation]:
    records: list[BilletObservation] = []
    for p_idx, press in enumerate(["PRESS-01", "PRESS-02", "PRESS-03", "PRESS-04"]):
        for i in range(12):
            records.append(
                _obs(
                    press,
                    p_idx * 100 + i,
                    die=515.0 + ((i + p_idx) % 5) * 0.7,
                    billet=482.0 + ((i % 7) - 3) * 1.2,
                    ram=7.5 + ((i % 5) - 2) * 0.25,
                    container=428.0 + ((i % 4) - 1.5),
                    ratio=24.0 + (i % 5) * 2.5,
                )
            )
    # Low-production but compatible press: only two readings.
    records.append(_obs("PRESS-06", 900, die=516.0, ratio=25.0))
    records.append(_obs("PRESS-06", 901, die=517.0, ratio=25.0))
    return records


def _hot_press(n: int = 14, press: str = "PRESS-05") -> list[BilletObservation]:
    return [
        _obs(
            press,
            800 + i,
            die=596.0 + (i % 4) * 1.5,
            billet=499.0 + (i % 3),
            ram=10.6 + (i % 3) * 0.4,
            container=448.0 + (i % 3),
            ratio=30.0 + (i % 3),
            rise=33.0 + 0.5 * ((499.0 + (i % 3)) - 498.0) + 2.5 * ((10.6 + (i % 3) * 0.4) - 10.5),
        )
        for i in range(n)
    ]


def _scenario() -> list[BilletObservation]:
    return _healthy_fleet() + _hot_press()


def _window(records: list[BilletObservation]) -> tuple[int, int]:
    return BASE_TS, max(r.ts_ms for r in records) + 60_000


def _group_map(report: Any) -> dict[str, str]:
    return dict(report.press_group_map)


def _shared_group(report: Any) -> Any:
    shared = [g for g in report.groups if g.group_kind == "shared"]
    assert len(shared) == 1, f"expected exactly one shared cohort, got {[g.group_id for g in report.groups]}"
    return shared[0]


class TestPressSharingScope(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DieRulePolicy()
        self.records = _scenario()
        self.ws, self.we = _window(self.records)
        self.service = PressShareCheckService()

    def test_compatible_presses_pool_one_cohort_and_hot_press_is_isolated(self) -> None:
        report = self.service.run_check(
            self.records, version=0, policy=self.policy,
            window_start_ms=self.ws, window_end_ms=self.we, micro_batch_size=7,
        )
        gmap = _group_map(report)
        # Four healthy presses + the two-sample low-production press share one compensation.
        shared = _shared_group(report)
        self.assertEqual(
            set(shared.member_press_ids),
            {"PRESS-01", "PRESS-02", "PRESS-03", "PRESS-04", "PRESS-06"},
        )
        self.assertTrue(shared.group_id.startswith("COHORT-"))
        # The sustained overheating press is isolated as its own singleton cohort.
        isolated = [g for g in report.groups if g.group_kind == "isolated"]
        self.assertEqual(len(isolated), 1)
        self.assertEqual(isolated[0].member_press_ids, ("PRESS-05",))
        self.assertTrue(gmap["PRESS-05"].startswith("ISOLATED-PRESS-05"))
        self.assertIn("repeated_trigger_heat", isolated[0].isolation_reason)
        # Every press has exactly one assignment and the map covers all presses.
        self.assertEqual(set(gmap), {f"PRESS-0{i}" for i in range(1, 7)})

    def test_low_volume_press_is_attached_not_solo_false_alarm_source(self) -> None:
        report = self.service.run_check(
            self.records, version=0, policy=self.policy,
            window_start_ms=self.ws, window_end_ms=self.we,
        )
        by_press = {r.press_id: r for r in report.press_reports}
        low = by_press["PRESS-06"]
        self.assertEqual(low.status, "low_volume_shared")
        self.assertTrue(low.contributes_to_shared_cohort)
        self.assertEqual(low.group_id, _shared_group(report).group_id)
        self.assertFalse(low.alert.annealing_recommended)

    def test_fleet_of_only_low_volume_presses_is_pooled(self) -> None:
        records: list[BilletObservation] = []
        for press_idx in range(3):  # three low-production presses, two readings each
            for reading in range(2):
                records.append(
                    _obs(f"PRESS-L{press_idx}", 100 + press_idx * 10 + reading, die=517.0 + reading)
                )
        ws, we = _window(records)
        report = analyze_press_sharing(
            records, policy=self.policy, window_start_ms=ws, window_end_ms=we,
        )
        self.assertEqual(len(report.groups), 1)
        self.assertEqual(report.groups[0].group_kind, "shared")
        self.assertEqual(len(report.groups[0].member_press_ids), 3)
        self.assertEqual(report.stop_press_ids, ())
        self.assertTrue(all(r.status == "low_volume_shared" for r in report.press_reports))

    def test_default_synthetic_four_press_fleet_is_one_shared_cohort(self) -> None:
        records = BilletBenchFuzzService().generate_synthetic_billets(96, seed=2026)
        ws = BASE_TS
        we = BASE_TS + 10_000_000
        report = self.service.run_check(records, version=0, policy=self.policy, window_start_ms=ws, window_end_ms=we)
        self.assertEqual(len(report.groups), 1)
        self.assertEqual(report.groups[0].group_kind, "shared")
        self.assertEqual(set(report.groups[0].member_press_ids), {"PRESS-01", "PRESS-02", "PRESS-03", "PRESS-04"})
        self.assertEqual(report.stop_press_ids, ())

    def test_single_extreme_billet_alarms_but_does_not_press_isolate_on_thin_evidence(self) -> None:
        # The demo-style situation: one 584 C billet on an otherwise normal press with
        # only a handful of readings.  The reminder must fire immediately and name the
        # press, but the press stays in the shared cohort (no thin-evidence isolation).
        records = _healthy_fleet()
        records.append(_obs("PRESS-03", 7777, die=584.0, billet=502.0, ram=11.0, container=442.0, ratio=32.0, rise=26.5))
        ws, we = _window(records)
        report = self.service.run_check(
            records, version=0, policy=self.policy, window_start_ms=ws, window_end_ms=we,
        )
        gmap = _group_map(report)
        self.assertTrue(gmap["PRESS-03"].startswith("COHORT-"), gmap["PRESS-03"])
        self.assertEqual(report.stop_press_ids, ("PRESS-03",))
        alert = next(a for a in report.alerts if a.press_id == "PRESS-03")
        self.assertTrue(alert.must_stop)
        self.assertGreaterEqual(alert.peak_die_temp_c, 580.0)
        self.assertIn("measured_die_temp_above_anneal_trigger", alert.reason_codes)

    def test_strict_config_can_isolate_a_single_trigger_reading(self) -> None:
        config = PressShareConfig(min_hot_readings=1, min_isolate_samples=1)
        records = _healthy_fleet() + [_obs("PRESS-X", 5000, die=590.0)]
        ws, we = _window(records)
        report = self.service.run_check(
            records, version=0, policy=self.policy, config=config,
            window_start_ms=ws, window_end_ms=we,
        )
        self.assertTrue(_group_map(report)["PRESS-X"].startswith("ISOLATED-"))
        self.assertIn("PRESS-X", report.stop_press_ids)

    def test_dict_records_are_accepted(self) -> None:
        raw = [r.to_dict() for r in _scenario()[:20]]
        report = PressShareCheckService().run_check(
            raw, version=0, policy=self.policy, window_start_ms=self.ws, window_end_ms=self.we,
        )
        self.assertTrue(report.groups)


class TestIsolationFirewall(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = DieRulePolicy()
        self.records = _scenario()
        self.ws, self.we = _window(self.records)
        self.healthy_records = [r for r in self.records if r.press_id != "PRESS-05"]

    def test_isolated_press_does_not_change_healthy_compensation_exactly(self) -> None:
        svc = PressShareCheckService()
        combined = svc.run_check(
            self.records, version=0, policy=self.policy,
            window_start_ms=self.ws, window_end_ms=self.we, micro_batch_size=7,
        )
        healthy_only = svc.run_check(
            self.healthy_records, version=0, policy=self.policy,
            window_start_ms=self.ws, window_end_ms=self.we, micro_batch_size=7,
        )
        combined_shared = _shared_group(combined)
        healthy_shared = _shared_group(healthy_only)
        self.assertEqual(combined_shared.member_press_ids, healthy_shared.member_press_ids)
        comp_a = combined_shared.compensation
        comp_b = healthy_shared.compensation
        # Exact numerical identity: the isolated press never enters normalisation,
        # moments, gradients or momentum of the healthy cohort.
        self.assertEqual(comp_a.weights, comp_b.weights)
        self.assertEqual(comp_a.bias, comp_b.bias)
        self.assertEqual(comp_a.velocity, comp_b.velocity)
        self.assertEqual(comp_a.bias_velocity, comp_b.bias_velocity)
        self.assertEqual(comp_a.step, comp_b.step)
        self.assertEqual(comp_a.reduction_digest, comp_b.reduction_digest)

    def test_isolated_readings_count_only_in_own_singleton(self) -> None:
        report = PressShareCheckService().run_check(
            self.records, version=0, policy=self.policy,
            window_start_ms=self.ws, window_end_ms=self.we,
        )
        shared = _shared_group(report)
        isolated = next(g for g in report.groups if g.group_kind == "isolated")
        healthy_valid = sum(1 for r in self.healthy_records)
        hot_valid = len(_hot_press())
        self.assertEqual(shared.compensation.valid_count, healthy_valid)
        self.assertEqual(shared.compensation.contributing_count, healthy_valid)
        self.assertEqual(isolated.compensation.valid_count, hot_valid)
        # The shared cohort never reports the isolated press among its members/samples.
        self.assertNotIn("PRESS-05", shared.member_press_ids)


class TestPressAnnealAlerts(unittest.TestCase):
    def test_alert_names_the_exact_stop_press_with_action_and_message(self) -> None:
        records = _scenario()
        ws, we = _window(records)
        report = analyze_press_sharing(
            records, policy=DieRulePolicy(), window_start_ms=ws, window_end_ms=we
        )
        self.assertEqual(report.stop_press_ids, ("PRESS-05",))
        self.assertEqual(len(report.alerts), 6)  # one verdict per press
        hot_alert = next(a for a in report.alerts if a.press_id == "PRESS-05")
        self.assertTrue(hot_alert.annealing_recommended)
        self.assertTrue(hot_alert.must_stop)
        self.assertEqual(hot_alert.action, "stop_press_and_anneal")
        self.assertEqual(hot_alert.risk_level, "critical")
        self.assertGreaterEqual(hot_alert.peak_die_temp_c, 580.0)
        self.assertIn("PRESS-05", hot_alert.message)
        self.assertIn("PRESS-05", hot_alert.message_zh)
        self.assertIn("退火", hot_alert.message_zh)
        # Every healthy press verdict is non-annealing and points at its shared group.
        for alert in report.alerts:
            if alert.press_id != "PRESS-05":
                self.assertFalse(alert.annealing_recommended, msg=alert.press_id)
                self.assertFalse(alert.must_stop)
                self.assertTrue(alert.group_id.startswith("COHORT-"))


class TestOrderAndMicroBatchInvariance(unittest.TestCase):
    def test_scope_compensation_and_alerts_identical_across_orders_and_batch_sizes(self) -> None:
        import random

        records = _scenario()
        ws, we = _window(records)
        shuffled = list(records)
        random.Random(20261209).shuffle(shuffled)
        modes: list[tuple[str, list[BilletObservation], int, int]] = [
            ("orig-m7-shards4", records, 7, 4),
            ("shuffle-m5-shards4", shuffled, 5, 4),
            ("orig-m1-shards1", records, 1, 1),
            ("orig-m32-shards4", records, 32, 4),
            ("shuffle-m1-shards2", shuffled, 1, 2),
            ("orig-m3-shards8", records, 3, 8),
        ]
        service = PressShareCheckService()
        fingerprints: dict[str, tuple[str, str]] = {}
        baseline: Any = None
        for name, mode_records, msize, shards in modes:
            report = service.run_check(
                mode_records, version=0, policy=DieRulePolicy(),
                window_start_ms=ws, window_end_ms=we,
                micro_batch_size=msize, num_shards=shards,
            )
            fingerprints[name] = (report.grouping_digest, report.consistency_digest)
            if baseline is None:
                baseline = report
                continue
            # Scope map identical.
            self.assertEqual(dict(report.press_group_map), dict(baseline.press_group_map), msg=name)
            # Cohort compensation identical within the documented parity tolerance.
            base_groups = {g.group_id: g for g in baseline.groups}
            for group in report.groups:
                base_group = base_groups[group.group_id]
                base_comp = base_group.compensation
                self.assertEqual(group.member_press_ids, base_group.member_press_ids, msg=name)
                max_delta = max(
                    max(abs(a - b) for a, b in zip(group.compensation.weights, base_comp.weights)),
                    abs(group.compensation.bias - base_comp.bias),
                )
                self.assertLessEqual(max_delta, DieRulePolicy().max_parity_delta, msg=(name, group.group_id, max_delta))
            # Per-press reminders identical (flags, reasons, temperatures, risk).
            base_alerts = {a.press_id: a for a in baseline.alerts}
            for alert in report.alerts:
                base_alert = base_alerts[alert.press_id]
                self.assertEqual(alert.annealing_recommended, base_alert.annealing_recommended, msg=name)
                self.assertEqual(alert.must_stop, base_alert.must_stop, msg=name)
                self.assertEqual(alert.reason_codes, base_alert.reason_codes, msg=name)
                self.assertAlmostEqual(alert.peak_die_temp_c, base_alert.peak_die_temp_c, places=9)
                self.assertAlmostEqual(alert.tearing_risk_score, base_alert.tearing_risk_score, places=9)
            self.assertEqual(report.stop_press_ids, baseline.stop_press_ids, msg=name)

        unique = set(fingerprints.values())
        self.assertEqual(len(unique), 1, msg=f"digests differ across modes: {fingerprints}")

    def test_planner_scope_invariant_directly(self) -> None:
        import random

        records = _scenario()
        ws, we = _window(records)
        shuffled = list(records)
        random.Random(11).shuffle(shuffled)
        svc = PressShareCheckService()
        plans = [
            svc.plan_sharing(records, policy=DieRulePolicy(), window_start_ms=ws, window_end_ms=we, micro_batch_size=3),
            svc.plan_sharing(shuffled, policy=DieRulePolicy(), window_start_ms=ws, window_end_ms=we, micro_batch_size=17),
        ]
        self.assertEqual(plans[0].grouping_digest, plans[1].grouping_digest)
        self.assertEqual(plans[0].press_group_map(), plans[1].press_group_map())


class TestConcurrentSameVersionPublication(unittest.TestCase):
    def test_concurrent_checks_publish_coherent_monotonic_versions(self) -> None:
        records = _scenario()
        ws, we = _window(records)
        service = PressShareCheckService()
        n_threads = 16
        barrier = threading.Barrier(n_threads)
        publications: list[Any] = []
        errors: list[BaseException] = []
        pub_lock = threading.Lock()

        def worker() -> None:
            try:
                barrier.wait(timeout=5)
                pub = service.check_and_publish(
                    records, batch_id="concurrent-press", policy=DieRulePolicy(),
                    window_start_ms=ws, window_end_ms=we, micro_batch_size=5,
                )
                with pub_lock:
                    publications.append(pub)
            except BaseException as exc:  # noqa: BLE001 - surface in assertion
                with pub_lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(n_threads)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=15)
            self.assertFalse(thread.is_alive())

        self.assertEqual(errors, [], msg=[repr(e) for e in errors])
        self.assertEqual(len(publications), n_threads)
        versions = sorted(pub.version for pub in publications)
        self.assertEqual(versions, list(range(1, n_threads + 1)))
        for pub in publications:
            self.assertTrue(pub.is_coherent())
            self.assertEqual(pub.report.version, pub.version)
            for group in pub.report.groups:
                self.assertEqual(group.compensation.publication_version, pub.version)
            for alert in pub.report.alerts:
                self.assertEqual(alert.publication_version, pub.version)
            # Compensation and reminders are never split across generations.
            self.assertEqual(pub.report.stop_press_ids, ("PRESS-05",))

        current = service.registry.current()
        self.assertIsNotNone(current)
        self.assertEqual(current.version, n_threads)
        self.assertTrue(current.is_coherent())

    def test_readers_never_observe_torn_publication(self) -> None:
        records = _scenario()
        ws, we = _window(records)
        service = PressShareCheckService()
        stop = threading.Event()
        seen: list[Any] = []
        seen_lock = threading.Lock()

        def reader() -> None:
            while not stop.is_set():
                pub = service.registry.current()
                if pub is not None:
                    self.assertTrue(pub.is_coherent())
                    with seen_lock:
                        seen.append(pub.version)

        readers = [threading.Thread(target=reader) for _ in range(4)]
        for thread in readers:
            thread.start()
        for i in range(10):
            service.check_and_publish(
                records, batch_id=f"reader-press-{i}", policy=DieRulePolicy(),
                window_start_ms=ws, window_end_ms=we,
            )
        stop.set()
        for thread in readers:
            thread.join(timeout=5)
        self.assertTrue(seen)

    def test_registry_rejects_version_gap_and_is_idempotent_for_same_payload(self) -> None:
        registry = PressCompensationRegistry()
        report_v1 = PressShareCheckService().run_check(
            _scenario(), version=1, policy=DieRulePolicy(),
            window_start_ms=BASE_TS, window_end_ms=BASE_TS + 200_000,
        )
        pub1 = registry.publish(report_v1)
        self.assertEqual(pub1.version, 1)
        # Republishing the identical report is an idempotent no-op.
        self.assertIs(registry.publish(report_v1), pub1)
        # A version gap is rejected rather than silently overwriting.
        report_v3 = PressShareCheckService().run_check(
            _scenario(), version=3, policy=DieRulePolicy(),
            window_start_ms=BASE_TS, window_end_ms=BASE_TS + 200_000,
        )
        with self.assertRaises(PressPublicationConflict):
            registry.publish(report_v3)


class TestThousandBilletBudget(unittest.TestCase):
    def test_1000_billets_time_and_memory_within_two_x_current(self) -> None:
        report = BilletBenchFuzzService().run_press_share_bench(items=1000, batch_size=50)
        self.assertEqual(report.items, 1000)
        self.assertTrue(
            report.within_double_budget,
            msg=(
                f"budget exceeded: time_ratio={report.time_ratio} "
                f"({report.press_time_ms_min}ms vs baseline {report.baseline_time_ms_min}ms), "
                f"memory_ratio={report.memory_ratio} "
                f"({report.press_peak_memory_kb}KB vs baseline {report.baseline_peak_memory_kb}KB)"
            ),
        )
        self.assertLessEqual(report.time_ratio, 2.0)
        self.assertLessEqual(report.memory_ratio, 2.0)
        self.assertTrue(report.all_modes_consistent)
        self.assertEqual(report.shared_group_count, 1)
        self.assertEqual(report.isolated_press_ids, ("PRESS-05",))
        self.assertEqual(report.stop_press_ids, ("PRESS-05",))
        # Sanity: the new path remains linear-fast in absolute terms.
        self.assertLess(report.press_time_ms_min, 200.0)


if __name__ == "__main__":
    unittest.main()
