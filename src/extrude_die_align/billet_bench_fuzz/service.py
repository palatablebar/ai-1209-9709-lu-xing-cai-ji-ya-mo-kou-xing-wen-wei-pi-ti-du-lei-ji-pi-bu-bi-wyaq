from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Sequence

from extrude_die_align.billet_batch_in.contracts import BilletObservation
from extrude_die_align.billet_batch_in.service import BilletBatchIngestor
from extrude_die_align.die_check_audit.service import DieCheckAuditService
from extrude_die_align.die_shard_combiner.service import DieShardCombinerService
from extrude_die_align.extrude_state_wal.contracts import (
    AuditEntry,
    BatchCommitReceipt,
    DieRulePolicy,
    ExtrudeCheckpoint,
    WalConflictError,
)
from extrude_die_align.extrude_state_wal.service import ExtrudeStateWalService
from extrude_die_align.press_share_cohort.contracts import (
    PressShareConfig,
    PressShareReport,
    PressCompensationPublication,
)
from extrude_die_align.press_share_cohort.service import PressShareCheckService
from extrude_die_align.profile_temp_accum.contracts import GradientStepResult, MomentumAccumState
from extrude_die_align.profile_temp_accum.service import ProfileTempAccumService
from extrude_die_align.ram_padding_zero.contracts import MaskedBilletSlot
from extrude_die_align.ram_padding_zero.service import RamPaddingMaskService
from extrude_die_align.tearing_risk_gate.service import TearingRiskGateService

from .contracts import (
    BatchExecutionOutcome,
    BenchReport,
    FaultReplayReport,
    FiveWayParityReport,
    PressShareBenchReport,
)


class ExtrudePipelineRunner:
    """Coordinates end-to-end extrusion batch alignment, gating, audit, and WAL commit."""

    def __init__(self, wal_service: ExtrudeStateWalService | None = None) -> None:
        self.wal = wal_service or ExtrudeStateWalService(":memory:")
        self.ingestor = BilletBatchIngestor()
        self.masker = RamPaddingMaskService()
        self.combiner = DieShardCombinerService()
        self.accumulator = ProfileTempAccumService()
        self.gate = TearingRiskGateService()
        self.audit = DieCheckAuditService()
        self.press_share = PressShareCheckService()

    def _record_press_publication_audit(
        self, publication: PressCompensationPublication, batch_id: str, revision: int
    ) -> None:
        report = publication.report
        quarantined_total = sum(item.evidence.quarantine_count for item in report.press_reports)
        entry = AuditEntry(
            audit_id=f"audit-press-pub-{publication.version}-{batch_id}",
            batch_id=batch_id,
            event_type="press_share_publish",
            revision=int(revision),
            rule_version=report.rule_version,
            max_parity_delta=0.0,
            quarantined_count=quarantined_total,
            annealing_recommended=bool(report.stop_press_ids),
            status="published",
            detail={
                "publication_version": publication.version,
                "publication_digest": publication.publication_digest,
                "grouping_digest": report.grouping_digest,
                "consistency_digest": report.consistency_digest,
                "stop_press_ids": list(report.stop_press_ids),
                "press_group_map": dict(report.press_group_map),
                "groups": [
                    {
                        "group_id": g.group_id,
                        "group_kind": g.group_kind,
                        "members": list(g.member_press_ids),
                        "step": g.compensation.step,
                        "contributing_count": g.compensation.contributing_count,
                        "isolation_reason": g.isolation_reason,
                    }
                    for g in report.groups
                ],
            },
            created_at_ms=publication.published_at_ms,
        )
        self.wal.record_audit(entry)

    def run_press_share_check(
        self,
        batch_id: str,
        raw_records: Sequence[BilletObservation],
        window_start_ms: int,
        window_end_ms: int,
        micro_batch_size: int = 32,
        num_shards: int | None = None,
        config: PressShareConfig | None = None,
        publish: bool = True,
        record_audit: bool = True,
    ) -> PressCompensationPublication | PressShareReport:
        """Multi-press sharing check; compensation and per-press alerts release together."""
        _active_rev, active_policy = self.wal.get_active_policy()
        shards = int(num_shards or active_policy.num_shards)
        if not publish:
            return self.press_share.run_check(
                raw_records,
                version=0,
                batch_id=batch_id,
                policy=active_policy,
                config=config,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
                micro_batch_size=micro_batch_size,
                num_shards=shards,
            )
        publication = self.press_share.check_and_publish(
            raw_records,
            batch_id=batch_id,
            policy=active_policy,
            config=config,
            window_start_ms=window_start_ms,
            window_end_ms=window_end_ms,
            micro_batch_size=micro_batch_size,
            num_shards=shards,
        )
        if record_audit:
            latest_rev = self.wal.get_latest_checkpoint().revision
            self._record_press_publication_audit(publication, batch_id, latest_rev)
        return publication

    def _run_stateless_step(
        self,
        batch_id: str,
        records: Sequence[BilletObservation],
        policy: DieRulePolicy,
        start_state: MomentumAccumState,
        window_start_ms: int,
        window_end_ms: int,
        micro_batch_size: int,
        num_shards: int,
        pad_to_full: bool,
        sort_canonical: bool,
    ) -> tuple[object, object, list[MaskedBilletSlot], GradientStepResult]:
        ingestion = self.ingestor.ingest_batch(
            batch_id, records, window_start_ms, window_end_ms,
            policy.allow_late_ms, micro_batch_size, num_shards, pad_to_full, sort_canonical,
        )
        masked_by_slice: list[tuple[int, list[MaskedBilletSlot]]] = []
        moment_buckets = []
        for sl in ingestion.micro_batches:
            m_slots = self.masker.mask_observations(sl.observations, policy)
            masked_by_slice.append((sl.shard_id, m_slots))
            moment_buckets.append(self.masker.accumulate_moments(m_slots, policy))

        zone_stats = self.masker.merge_moments(moment_buckets, policy)
        norm_slots_all: list[MaskedBilletSlot] = []
        shard_contribs = []
        for shard_id, m_slots in masked_by_slice:
            n_slots = self.masker.normalize_slots(m_slots, zone_stats, policy)
            norm_slots_all.extend(n_slots)
            shard_contribs.append(
                self.combiner.reduce_shard_slots(shard_id, n_slots, start_state.weights, start_state.bias, policy)
            )
        combined = self.combiner.combine_shards(shard_contribs, policy)
        step_res = self.accumulator.apply_combined_reduction(start_state, combined, policy)
        return ingestion, zone_stats, norm_slots_all, step_res

    def run_batch(
        self,
        batch_id: str,
        raw_records: Sequence[BilletObservation],
        expected_revision: int,
        rule_version: str,
        window_start_ms: int,
        window_end_ms: int,
        micro_batch_size: int = 32,
        commit: bool = True,
        press_sharing: bool = True,
    ) -> BatchExecutionOutcome:
        active_rev, active_policy = self.wal.get_active_policy()
        checkpoint = self.wal.get_latest_checkpoint()
        payload_digest = self.ingestor.compute_payload_digest(
            batch_id, rule_version, window_start_ms, window_end_ms, raw_records
        )
        start_state, _ = self.accumulator.state_from_checkpoint(checkpoint, active_policy)
        ingestion, zone_stats, norm_slots, step_res = self._run_stateless_step(
            batch_id, raw_records, active_policy, start_state, window_start_ms,
            window_end_ms, micro_batch_size, active_policy.num_shards, True, True,
        )
        _, _, _, ref_step = self._run_stateless_step(
            f"{batch_id}-ref", ingestion.accepted, active_policy, start_state, window_start_ms,
            window_end_ms, max(1, len(ingestion.accepted)), 1, False, True,
        )
        gate_decision = self.gate.evaluate_slots(
            batch_id, norm_slots, step_res, active_policy, expected_revision, wal_service=self.wal
        )
        parity = self.audit.compute_parity_summary(
            batch_id, active_rev, step_res.next_state, ref_step.next_state, ingestion, gate_decision, active_policy
        )

        if not commit:
            receipt = BatchCommitReceipt(
                batch_id, "dry_run", active_rev, active_policy.rule_version,
                active_policy.policy_digest(), payload_digest, False, "dry run completed",
            )
            audit_rep = self.audit.record_sync(self.wal, parity, gate_decision, write_wal=False)
            press_report = (
                self.run_press_share_check(
                    batch_id, raw_records, window_start_ms, window_end_ms,
                    micro_batch_size=micro_batch_size, publish=False, record_audit=False,
                )
                if press_sharing
                else None
            )
            return BatchExecutionOutcome(
                batch_id, receipt, ingestion, zone_stats, step_res, gate_decision, parity, audit_rep,
                press_report=press_report,
            )

        if rule_version != active_policy.rule_version:
            raise WalConflictError(f"rule version mismatch: batch {rule_version}, active {active_policy.rule_version}")

        next_ckpt = ExtrudeCheckpoint(
            active_rev + 1, active_policy.rule_version, active_policy.policy_digest(),
            step_res.next_state.weights, step_res.next_state.bias, step_res.next_state.velocity,
            step_res.next_state.step, gate_decision.annealing_recommended, batch_id, int(time.time() * 1000),
        )
        audit_entry = self.audit.build_audit_entry(parity, gate_decision)
        receipt = self.wal.commit_batch(
            batch_id, payload_digest, expected_revision, rule_version, next_ckpt, audit_entry=audit_entry
        )
        audit_rep = self.audit.record_sync(self.wal, parity, gate_decision, write_wal=False)
        press_report: PressShareReport | None = None
        if press_sharing:
            press_publication = self.run_press_share_check(
                batch_id, raw_records, window_start_ms, window_end_ms,
                micro_batch_size=micro_batch_size,
            )
            press_report = press_publication.report
        return BatchExecutionOutcome(
            batch_id, receipt, ingestion, zone_stats, step_res, gate_decision, parity, audit_rep,
            press_report=press_report,
        )


class BilletBenchFuzzService:
    """Provides 5-way batch-invariance parity verification, fault replay, and O(N) benchmarking."""

    def __init__(self) -> None:
        self.runner = ExtrudePipelineRunner()

    def generate_synthetic_billets(
        self,
        count: int,
        seed: int = 42,
        base_temp_c: float = 482.0,
        window_start_ms: int = 1_700_000_000_000,
    ) -> list[BilletObservation]:
        rng = random.Random(seed)
        records: list[BilletObservation] = []
        for idx in range(count):
            press_id = f"PRESS-{(idx % 4) + 1:02d}"
            billet_t = base_temp_c + rng.uniform(-8.0, 12.0)
            ram_spd = 7.5 + rng.uniform(-1.5, 2.5)
            cont_t = 428.0 + rng.uniform(-5.0, 7.0)
            die_t = 515.0 + 0.35 * (billet_t - base_temp_c) + 1.8 * (ram_spd - 7.5)
            ratio = 24.0 + (idx % 5) * 2.5
            rise = 18.0 + 0.42 * (billet_t - base_temp_c) + 2.1 * (ram_spd - 7.5) + 0.15 * (ratio - 24.0)
            records.append(
                BilletObservation(
                    press_id=press_id,
                    lot_id=f"LOT-{(idx // 20) + 1:03d}",
                    billet_id=f"B-{idx:05d}",
                    seq_no=idx,
                    ts_ms=window_start_ms + idx * 250,
                    billet_temp_c=billet_t,
                    ram_speed_mm_s=ram_spd,
                    container_temp_c=cont_t,
                    die_bearing_temp_c=die_t,
                    extrusion_ratio=ratio,
                    exit_temp_rise_c=rise,
                    is_padding=False,
                )
            )
        return records

    def run_five_way_parity(
        self,
        records: Sequence[BilletObservation],
        policy: DieRulePolicy | None = None,
        window_start_ms: int = 1_700_000_000_000,
        window_end_ms: int = 1_700_005_000_000,
    ) -> FiveWayParityReport:
        pol = policy or DieRulePolicy()
        init_state = self.runner.accumulator.initial_state(pol)

        rng = random.Random(9709)
        shuffled = list(records)
        rng.shuffle(shuffled)

        modes = {
            "single_item": (records, 1, 1, False, True),
            "micro_batch_padded": (records, 7, 1, True, True),
            "full_batch": (records, max(1, len(records)), 1, False, True),
            "shuffled_order": (shuffled, 5, 1, True, True),
            "press_sharded": (shuffled, 6, pol.num_shards, True, True),
        }

        mode_weights: dict[str, tuple[float, ...]] = {}
        mode_biases: dict[str, float] = {}
        for mode_name, (recs, msize, shards, pad_flag, sort_flag) in modes.items():
            _, _, _, step_res = self.runner._run_stateless_step(
                f"parity-{mode_name}", recs, pol, init_state, window_start_ms,
                window_end_ms, msize, shards, pad_flag, sort_flag,
            )
            mode_weights[mode_name] = step_res.next_state.weights
            mode_biases[mode_name] = step_res.next_state.bias

        base_w = mode_weights["full_batch"]
        base_b = mode_biases["full_batch"]
        max_delta = 0.0
        for name in modes:
            for a, b in zip(base_w, mode_weights[name]):
                max_delta = max(max_delta, abs(a - b))
            max_delta = max(max_delta, abs(base_b - mode_biases[name]))

        return FiveWayParityReport(
            passed=max_delta <= pol.max_parity_delta,
            max_delta=max_delta,
            tolerance=pol.max_parity_delta,
            mode_weights=mode_weights,
            mode_biases=mode_biases,
        )

    def run_fault_replay(self) -> FaultReplayReport:
        scenarios: dict[str, dict[str, object]] = {}
        pol = DieRulePolicy()
        base_ts = 1_700_000_000_000

        # 1. Five-way parity
        sample = self.generate_synthetic_billets(28, seed=17)
        parity = self.run_five_way_parity(sample, pol)
        scenarios["five_way_parity"] = {"passed": parity.passed, "max_delta": parity.max_delta}

        # 2. High baseline offset resistance
        shifted = self.generate_synthetic_billets(20, seed=19, base_temp_c=1_000_000.0)
        p_shift = self.run_five_way_parity(shifted, pol)
        scenarios["high_offset_parity"] = {"passed": p_shift.passed, "max_delta": p_shift.max_delta}

        # 3. Zero variance & thermocouple sentinel isolation
        const_recs = [
            BilletObservation("PRESS-01", "LOT-C", f"B-{i}", i, base_ts + i * 100, 480.0, 8.0, 425.0, 520.0, 25.0, 12.0)
            for i in range(6)
        ] + [
            BilletObservation("PRESS-01", "LOT-C", "B-BAD", 99, base_ts + 700, -999.0, 8.0, 425.0, 520.0, 25.0, 12.0)
        ]
        masked = self.runner.masker.mask_observations(const_recs, pol)
        bucket = self.runner.masker.accumulate_moments(masked, pol)
        stats = self.runner.masker.merge_moments([bucket], pol)
        scenarios["zero_var_and_sentinel"] = {
            "passed": stats.valid_count == 6 and stats.sentinel_isolated_count == 1 and all(math.isfinite(s) for s in stats.scales),
            "valid_count": stats.valid_count,
            "sentinel_isolated": stats.sentinel_isolated_count,
        }

        # 4. All-padding micro-batch produces zero update
        pads = [self.runner.ingestor.make_padding_slot(0, 0, i) for i in range(4)]
        init_state = self.runner.accumulator.initial_state(pol)
        _, _, _, pad_step = self.runner._run_stateless_step(
            "pad-only", pads, pol, init_state, base_ts, base_ts + 10000, 4, 1, True, True
        )
        scenarios["all_padding_zero_update"] = {
            "passed": pad_step.skipped_empty and pad_step.next_state.step == 0 and pad_step.next_state.weights == init_state.weights,
            "skipped_empty": pad_step.skipped_empty,
        }

        # 5. Window future/expired rejection
        win_recs = [
            BilletObservation("PRESS-01", "LOT-W", "B-OK", 1, base_ts + 1000, 480.0, 8.0, 425.0, 520.0, 25.0, 12.0),
            BilletObservation("PRESS-01", "LOT-W", "B-FUT", 2, base_ts + 20000, 480.0, 8.0, 425.0, 520.0, 25.0, 12.0),
            BilletObservation("PRESS-01", "LOT-W", "B-OLD", 3, base_ts - 200000, 480.0, 8.0, 425.0, 520.0, 25.0, 12.0),
        ]
        ing = self.runner.ingestor.ingest_batch("win", win_recs, base_ts, base_ts + 5000, pol.allow_late_ms, 4, 1, False)
        scenarios["window_boundary_filter"] = {
            "passed": len(ing.accepted) == 1 and ing.rejected_future_count == 1 and ing.rejected_expired_count == 1,
            "accepted": len(ing.accepted),
        }

        # 6. Rollback & freeze isolation
        wal = ExtrudeStateWalService(":memory:")
        runner = ExtrudePipelineRunner(wal)
        b1 = self.generate_synthetic_billets(10, seed=5)
        res1 = runner.run_batch("replay-b1", b1, expected_revision=1, rule_version="die-rule-v1", window_start_ms=base_ts, window_end_ms=base_ts + 50000)
        wal.rollback_to_revision(target_revision=1, expected_revision=res1.receipt.revision)
        scenarios["rollback_freeze"] = {
            "passed": wal.is_batch_frozen("replay-b1") and wal.get_latest_checkpoint().step == 0,
            "frozen": wal.is_batch_frozen("replay-b1"),
        }
        wal.close()

        # 7. Press-cohort sharing: isolation firewall, press-named annealing alerts and
        #    order/micro-batch invariant sharing scope + compensation + reminders.
        press_recs = self.generate_press_share_scenario(64, seed=20261209, window_start_ms=base_ts)
        press_window_end = base_ts + 64 * 250 + 60_000
        press_pub = self.runner.run_press_share_check(
            "fault-press-share", press_recs, base_ts, press_window_end, micro_batch_size=6
        )
        press_report = press_pub.report
        press_shuffled = list(press_recs)
        random.Random(31337).shuffle(press_shuffled)
        press_digests: set[tuple[str, str]] = set()
        for mode_recs, mode_size in (
            (press_recs, 6),
            (press_shuffled, 5),
            (press_recs, 1),
            (press_recs, 11),
            (press_shuffled, 1),
        ):
            mode_report = PressShareCheckService().run_check(
                mode_recs,
                version=0,
                batch_id="fault-press-parity",
                policy=pol,
                window_start_ms=base_ts,
                window_end_ms=press_window_end,
                micro_batch_size=mode_size,
            )
            press_digests.add((mode_report.grouping_digest, mode_report.consistency_digest))

        healthy_only = [r for r in press_recs if r.press_id != "PRESS-05"]
        healthy_report = PressShareCheckService().run_check(
            healthy_only,
            version=0,
            batch_id="fault-press-firewall",
            policy=pol,
            window_start_ms=base_ts,
            window_end_ms=press_window_end,
            micro_batch_size=6,
        )

        def _shared_comp(rep: PressShareReport, members: tuple[str, ...] | None = None):
            for group in rep.groups:
                if group.group_kind == "shared" and (members is None or tuple(group.member_press_ids) == members):
                    return group.compensation
            return None

        combined_shared = _shared_comp(press_report)
        healthy_shared = _shared_comp(healthy_report)
        firewall_ok = (
            combined_shared is not None
            and healthy_shared is not None
            and combined_shared.weights == healthy_shared.weights
            and combined_shared.bias == healthy_shared.bias
            and combined_shared.reduction_digest == healthy_shared.reduction_digest
        )
        scope_ok = (
            press_report.press_group_map.get("PRESS-05", "").startswith("ISOLATED-")
            and press_report.press_group_map.get("PRESS-06", "").startswith("COHORT-")
            and len({g.group_id for g in press_report.groups if g.group_kind == "shared"}) == 1
        )
        alert_ok = press_report.stop_press_ids == ("PRESS-05",) and all(
            alert.press_id == "PRESS-05" for alert in press_report.alerts if alert.must_stop
        )
        scenarios["press_share_cohort"] = {
            "passed": bool(
                press_pub.is_coherent()
                and scope_ok
                and alert_ok
                and firewall_ok
                and len(press_digests) == 1
                and press_report.all_coherent
            ),
            "stop_press_ids": list(press_report.stop_press_ids),
            "shared_group_count": sum(1 for g in press_report.groups if g.group_kind == "shared"),
            "mode_digest_count": len(press_digests),
            "isolation_firewall_exact": firewall_ok,
        }

        all_ok = all(bool(item["passed"]) for item in scenarios.values())
        return FaultReplayReport(passed=all_ok, scenarios=scenarios)

    def run_linear_bench(self, items: int = 1500, batch_size: int = 50) -> BenchReport:
        n_full = max(100, int(items))
        n_small = max(30, n_full // 3)
        pol = DieRulePolicy()
        init_state = self.runner.accumulator.initial_state(pol)
        recs_small = self.generate_synthetic_billets(n_small, seed=101)
        recs_full = self.generate_synthetic_billets(n_full, seed=102)
        base_ts = 1_700_000_000_000

        t_small_0 = time.perf_counter()
        self.runner._run_stateless_step(
            "bench-small", recs_small, pol, init_state, base_ts, base_ts + 10_000_000, batch_size, pol.num_shards, True, True
        )
        t_small = max(1e-6, time.perf_counter() - t_small_0)

        slice_latencies: list[float] = []
        t0 = time.perf_counter()
        chunk_span = max(batch_size, n_full // 5)
        for offset in range(0, n_full, chunk_span):
            st = time.perf_counter()
            self.runner._run_stateless_step(
                f"bench-{offset}", recs_full[offset : offset + chunk_span], pol, init_state,
                base_ts, base_ts + 10_000_000, batch_size, pol.num_shards, True, True,
            )
            slice_latencies.append((time.perf_counter() - st) * 1000.0)
        elapsed_s = max(1e-6, time.perf_counter() - t0)

        tracemalloc.start()
        self.runner._run_stateless_step(
            "bench-mem", recs_full[: min(n_full, max(batch_size * 4, 200))], pol, init_state,
            base_ts, base_ts + 10_000_000, batch_size, pol.num_shards, True, True,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        sorted_lat = sorted(slice_latencies)
        p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))
        scaling_ratio = (elapsed_s / t_small) / (n_full / n_small)
        return BenchReport(
            items=n_full,
            batch_size=batch_size,
            elapsed_ms=round(elapsed_s * 1000.0, 3),
            throughput_items_per_sec=round(n_full / elapsed_s, 1),
            p95_slice_ms=round(sorted_lat[p95_idx], 3),
            peak_memory_kb=round(peak_bytes / 1024.0, 2),
            scaling_ratio=round(scaling_ratio, 3),
            linear_ok=scaling_ratio < 3.0,
        )

    def generate_press_share_scenario(
        self,
        count: int = 1000,
        seed: int = 20261209,
        window_start_ms: int = 1_700_000_000_000,
    ) -> list[BilletObservation]:
        """Build a multi-press fleet: four homogeneous healthy presses, one sustained
        overheating isolated press, and one very low-production compatible press."""
        rng = random.Random(seed)
        total = max(60, int(count))
        healthy_press_ids = ["PRESS-01", "PRESS-02", "PRESS-03", "PRESS-04"]
        hot_press_id = "PRESS-05"
        low_press_id = "PRESS-06"
        hot_n = max(12, total // 20)
        low_n = 3
        healthy_total = max(4 * 4, total - hot_n - low_n)
        base_each, remainder = divmod(healthy_total, len(healthy_press_ids))
        per_press = {pid: base_each + (1 if i < remainder else 0) for i, pid in enumerate(healthy_press_ids)}

        records: list[BilletObservation] = []
        seq = 0

        def add_healthy(pid: str, n: int, press_seed: int) -> None:
            nonlocal seq
            prng = random.Random(press_seed)
            for i in range(n):
                bt = 482.0 + prng.uniform(-6.0, 8.0)
                rs = 7.5 + prng.uniform(-1.2, 2.0)
                ct = 428.0 + prng.uniform(-4.0, 6.0)
                dt = 515.0 + 0.35 * (bt - 482.0) + 1.8 * (rs - 7.5) + prng.uniform(-1.5, 1.5)
                ratio = 24.0 + (i % 5) * 2.5
                rise = 18.0 + 0.42 * (bt - 482.0) + 2.1 * (rs - 7.5) + 0.15 * (ratio - 24.0)
                records.append(
                    BilletObservation(
                        press_id=pid,
                        lot_id=f"LOT-{pid.replace('PRESS-', '')}",
                        billet_id=f"B-{pid}-{i:04d}",
                        seq_no=seq,
                        ts_ms=window_start_ms + seq * 250,
                        billet_temp_c=bt,
                        ram_speed_mm_s=rs,
                        container_temp_c=ct,
                        die_bearing_temp_c=dt,
                        extrusion_ratio=ratio,
                        exit_temp_rise_c=rise,
                    )
                )
                seq += 1

        def add_hot(pid: str, n: int) -> None:
            nonlocal seq
            prng = random.Random(seed + 777)
            for i in range(n):
                bt = 498.0 + prng.uniform(-3.0, 6.0)
                rs = 10.5 + prng.uniform(-1.0, 1.5)
                ct = 448.0 + prng.uniform(-3.0, 4.0)
                dt = 596.0 + prng.uniform(-4.0, 7.0)
                ratio = 30.0 + prng.uniform(-1.0, 3.0)
                rise = 33.0 + 0.5 * (bt - 498.0) + 2.5 * (rs - 10.5) + 0.2 * (ratio - 30.0) + prng.uniform(-1.0, 1.0)
                records.append(
                    BilletObservation(
                        press_id=pid,
                        lot_id="LOT-HOT",
                        billet_id=f"B-{pid}-H{i:03d}",
                        seq_no=seq,
                        ts_ms=window_start_ms + seq * 250,
                        billet_temp_c=bt,
                        ram_speed_mm_s=rs,
                        container_temp_c=ct,
                        die_bearing_temp_c=dt,
                        extrusion_ratio=ratio,
                        exit_temp_rise_c=rise,
                    )
                )
                seq += 1

        def add_low(pid: str, n: int) -> None:
            nonlocal seq
            prng = random.Random(seed + 999)
            for i in range(n):
                bt = 481.0 + prng.uniform(-2.0, 3.0)
                rs = 7.6 + prng.uniform(-0.6, 0.8)
                ct = 429.0 + prng.uniform(-2.0, 3.0)
                dt = 516.0 + prng.uniform(-1.0, 1.0)
                ratio = 25.0
                rise = 18.5 + 0.4 * (bt - 481.0) + 2.0 * (rs - 7.6)
                records.append(
                    BilletObservation(
                        press_id=pid,
                        lot_id="LOT-06",
                        billet_id=f"B-{pid}-L{i:03d}",
                        seq_no=seq,
                        ts_ms=window_start_ms + seq * 250,
                        billet_temp_c=bt,
                        ram_speed_mm_s=rs,
                        container_temp_c=ct,
                        die_bearing_temp_c=dt,
                        extrusion_ratio=ratio,
                        exit_temp_rise_c=rise,
                    )
                )
                seq += 1

        for idx, pid in enumerate(healthy_press_ids):
            add_healthy(pid, per_press[pid], seed + 10 + idx)
        add_hot(hot_press_id, hot_n)
        add_low(low_press_id, low_n)

        rng.shuffle(records)
        return records

    def run_press_share_bench(
        self, items: int = 1000, batch_size: int = 50, budget_multiplier: float = 2.0
    ) -> PressShareBenchReport:
        """Compare the full press-sharing check against the current single-path pipeline.

        Both time and tracemalloc peak for exactly ``items`` billets are reported with the
        same measurement methodology; the new path must stay within ``budget_multiplier``
        (default 2x) of the current version.
        """
        n = max(60, int(items))
        pol = DieRulePolicy()
        base_ts = 1_700_000_000_000
        records = self.generate_press_share_scenario(n, seed=20261209, window_start_ms=base_ts)
        window_end = base_ts + n * 250 + 60_000
        init_state = self.runner.accumulator.initial_state(pol)

        def baseline_once() -> float:
            t0 = time.perf_counter()
            _ing, _stats, norm_slots, step_res = self.runner._run_stateless_step(
                "press-bench-base", records, pol, init_state, base_ts, window_end,
                batch_size, pol.num_shards, True, True,
            )
            self.runner.gate.evaluate_slots("press-bench-base", norm_slots, step_res, pol, expected_revision=1)
            return (time.perf_counter() - t0) * 1000.0

        baseline_once()  # warmup
        baseline_runs = [baseline_once() for _ in range(5)]
        baseline_time_min = min(baseline_runs)

        press_service = PressShareCheckService()

        def press_once() -> PressCompensationPublication:
            return press_service.check_and_publish(
                records,
                batch_id="press-bench-check",
                policy=pol,
                window_start_ms=base_ts,
                window_end_ms=window_end,
                micro_batch_size=batch_size,
                num_shards=pol.num_shards,
            )

        press_once()  # warmup / first publication
        press_runs: list[float] = []
        last_publication: PressCompensationPublication | None = None
        for _ in range(5):
            t0 = time.perf_counter()
            last_publication = press_once()
            press_runs.append((time.perf_counter() - t0) * 1000.0)
        press_time_min = min(press_runs)

        tracemalloc.start()
        self.runner._run_stateless_step(
            "press-bench-base-mem", records, pol, init_state, base_ts, window_end,
            batch_size, pol.num_shards, True, True,
        )
        _, baseline_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        tracemalloc.start()
        mem_publication = PressShareCheckService().check_and_publish(
            records,
            batch_id="press-bench-mem",
            policy=pol,
            window_start_ms=base_ts,
            window_end_ms=window_end,
            micro_batch_size=batch_size,
            num_shards=pol.num_shards,
        )
        _, press_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        # Keep the published snapshot alive until the measurement is captured.
        _ = mem_publication

        # Order / micro-batch invariance fingerprint across five processing shapes.
        shuffled = list(records)
        random.Random(4242).shuffle(shuffled)
        mode_digests: set[tuple[str, str]] = set()
        mode_specs = (
            (records, batch_size),
            (shuffled, max(1, batch_size // 3)),
            (records, 1),
            (records, 3),
            (shuffled, 1),
        )
        for mode_records, mode_size in mode_specs:
            mode_report = PressShareCheckService().run_check(
                mode_records,
                version=0,
                batch_id="press-bench-parity",
                policy=pol,
                window_start_ms=base_ts,
                window_end_ms=window_end,
                micro_batch_size=mode_size,
                num_shards=pol.num_shards,
            )
            mode_digests.add((mode_report.grouping_digest, mode_report.consistency_digest))
        all_modes_consistent = len(mode_digests) == 1

        assert last_publication is not None
        report = last_publication.report
        isolated_ids = tuple(
            sorted({pid for g in report.groups if g.group_kind == "isolated" for pid in g.member_press_ids})
        )
        shared_group_count = sum(1 for g in report.groups if g.group_kind == "shared")
        baseline_peak_kb = baseline_peak_bytes / 1024.0
        press_peak_kb = press_peak_bytes / 1024.0
        time_ratio = press_time_min / max(1e-9, baseline_time_min)
        memory_ratio = press_peak_kb / max(1e-9, baseline_peak_kb)
        return PressShareBenchReport(
            items=n,
            batch_size=batch_size,
            baseline_time_ms_min=round(baseline_time_min, 3),
            press_time_ms_min=round(press_time_min, 3),
            time_ratio=round(time_ratio, 3),
            baseline_peak_memory_kb=round(baseline_peak_kb, 2),
            press_peak_memory_kb=round(press_peak_kb, 2),
            memory_ratio=round(memory_ratio, 3),
            budget_multiplier=float(budget_multiplier),
            within_double_budget=time_ratio <= budget_multiplier and memory_ratio <= budget_multiplier,
            shared_group_count=shared_group_count,
            isolated_press_ids=isolated_ids,
            stop_press_ids=report.stop_press_ids,
            grouping_digest=report.grouping_digest,
            consistency_digest=report.consistency_digest,
            all_modes_consistent=all_modes_consistent,
        )
