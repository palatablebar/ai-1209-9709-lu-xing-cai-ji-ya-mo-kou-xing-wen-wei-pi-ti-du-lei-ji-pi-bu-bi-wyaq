from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ParityCheckSummary:
    batch_id: str
    rule_version: str
    revision: int
    micro_batch_weights: tuple[float, ...]
    single_batch_weights: tuple[float, ...]
    max_weight_delta: float
    bias_delta: float
    parity_passed: bool
    rejected_window_count: int
    quarantined_count: int
    long_tail_count: int
    annealing_recommended: bool


@dataclass(frozen=True)
class AuditSyncReport:
    audit_id: str
    batch_id: str
    status: str
    parity_summary: ParityCheckSummary
    frozen_batch_count: int
    recorded_at_ms: int
