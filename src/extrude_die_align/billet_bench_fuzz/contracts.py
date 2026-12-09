from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from extrude_die_align.billet_batch_in.contracts import WindowIngestionReport
from extrude_die_align.die_check_audit.contracts import AuditSyncReport, ParityCheckSummary
from extrude_die_align.extrude_state_wal.contracts import BatchCommitReceipt
from extrude_die_align.profile_temp_accum.contracts import GradientStepResult
from extrude_die_align.ram_padding_zero.contracts import DieZoneStats
from extrude_die_align.tearing_risk_gate.contracts import TearingGateDecision


@dataclass(frozen=True)
class BatchExecutionOutcome:
    batch_id: str
    receipt: BatchCommitReceipt
    ingestion: WindowIngestionReport
    zone_stats: DieZoneStats
    step_result: GradientStepResult
    gate_decision: TearingGateDecision
    parity_summary: ParityCheckSummary
    audit_report: AuditSyncReport
    press_report: object | None = None


@dataclass(frozen=True)
class FiveWayParityReport:
    passed: bool
    max_delta: float
    tolerance: float
    mode_weights: dict[str, tuple[float, ...]]
    mode_biases: dict[str, float]


@dataclass(frozen=True)
class BenchReport:
    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_slice_ms: float
    peak_memory_kb: float
    scaling_ratio: float
    linear_ok: bool


@dataclass(frozen=True)
class FaultReplayReport:
    passed: bool
    scenarios: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class PressShareBenchReport:
    items: int
    batch_size: int
    baseline_time_ms_min: float
    press_time_ms_min: float
    time_ratio: float
    baseline_peak_memory_kb: float
    press_peak_memory_kb: float
    memory_ratio: float
    budget_multiplier: float
    within_double_budget: bool
    shared_group_count: int
    isolated_press_ids: tuple[str, ...]
    stop_press_ids: tuple[str, ...]
    grouping_digest: str
    consistency_digest: str
    all_modes_consistent: bool
