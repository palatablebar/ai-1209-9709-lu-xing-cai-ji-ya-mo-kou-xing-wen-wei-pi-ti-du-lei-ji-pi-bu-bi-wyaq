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
    BatchCommitReceipt,
    DieRulePolicy,
    ExtrudeCheckpoint,
    WalConflictError,
)
from extrude_die_align.extrude_state_wal.service import ExtrudeStateWalService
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
            return BatchExecutionOutcome(
                batch_id, receipt, ingestion, zone_stats, step_res, gate_decision, parity, audit_rep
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
        return BatchExecutionOutcome(
            batch_id, receipt, ingestion, zone_stats, step_res, gate_decision, parity, audit_rep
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
