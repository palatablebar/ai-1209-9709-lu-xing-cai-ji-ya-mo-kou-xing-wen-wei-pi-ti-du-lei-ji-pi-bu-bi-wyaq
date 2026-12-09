from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BilletRiskAssessment:
    canonical_key: tuple[str, str, str, int, int]
    billet_id: str
    max_abs_z: float
    predicted_rise_c: float
    die_bearing_temp_c: float
    disposition: str
    effective_weight: float


@dataclass(frozen=True)
class TearingGateDecision:
    batch_id: str
    rule_version: str
    expected_revision: int
    approved: bool
    block_reason: str
    normal_count: int
    long_tail_count: int
    quarantined_count: int
    masked_count: int
    peak_die_temp_c: float
    tearing_risk_score: float
    annealing_recommended: bool
    risk_level: str
    assessments: tuple[BilletRiskAssessment, ...]
