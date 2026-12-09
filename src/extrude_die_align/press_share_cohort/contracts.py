"""Press-cohort compensation sharing, press-level isolation and versioned publication contracts.

The batch alignment engine used to reduce every press together.  A single overheating
press could then pull the shared thermal-rise compensation of healthy neighbouring
presses, while low-production presses modelled on their own tiny samples produced noisy
false alarms.  This module introduces a deterministic, batch-invariant *sharing plan*:

* compatible presses (including low-volume ones) pool one shared compensation cohort;
* a press with sustained / repeated thermal abnormality is isolated at the press level and
  its readings never enter any healthy cohort's normalisation or gradient;
* every press still receives its own annealing verdict naming the exact press that must
  stop;
* one immutable publication pairs the sharing scope, every cohort compensation and every
  press alert under a single monotonic version (atomic same-version release).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

PRESS_FEATURE_DIM = 5

# Signature channels used by the deterministic cohort clustering.  The first two are the
# thermal channels that dominate the "one overheating press biases neighbours" failure.
SIGNATURE_CHANNELS: tuple[str, ...] = (
    "die_bearing_temp_c",
    "billet_temp_c",
    "ram_speed_mm_s",
    "container_temp_c",
    "extrusion_ratio",
    "exit_temp_rise_c",
)

# Physical scale floors (in the channel's native unit) for robust standardisation when a
# fleet of presses is so homogeneous that the MAD collapses towards zero.
DEFAULT_SIGNATURE_SCALE_FLOORS: tuple[float, ...] = (5.0, 8.0, 1.5, 6.0, 1.0, 2.0)
DEFAULT_SIGNATURE_WEIGHTS: tuple[float, ...] = (1.0, 0.5, 0.4, 0.4, 0.3, 1.0)


class PressPublicationConflict(RuntimeError):
    """Raised when a press publication version is stale or duplicates a different payload."""


@dataclass(frozen=True)
class PressShareConfig:
    """Tunable thresholds for press compatibility, isolation and alerting."""

    # Robust standardisation of press-level signature channels.
    signature_scale_floors: tuple[float, ...] = DEFAULT_SIGNATURE_SCALE_FLOORS
    signature_weights: tuple[float, ...] = DEFAULT_SIGNATURE_WEIGHTS
    share_max_distance: float = 1.6

    # Press-level isolation evidence gates.
    min_core_samples: int = 4
    min_isolate_samples: int = 8
    min_hot_readings: int = 3
    sustained_hot_mean_c: float = 575.0
    isolate_deviation_z: float = 3.0
    isolate_quarantine_ratio: float = 0.25

    # Alert thresholds (defaults mirror DieRulePolicy; the service prefers policy values).
    tearing_warn_c: float = 565.0
    anneal_trigger_c: float = 580.0
    risk_score_trigger: float = 0.85
    long_tail_z: float = 3.5
    quarantine_z: float = 7.5
    max_parity_delta: float = 1e-9

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["signature_scale_floors"] = list(self.signature_scale_floors)
        data["signature_weights"] = list(self.signature_weights)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "PressShareConfig":
        raw = raw or {}
        floors = tuple(float(v) for v in raw.get("signature_scale_floors", DEFAULT_SIGNATURE_SCALE_FLOORS))
        weights = tuple(float(v) for v in raw.get("signature_weights", DEFAULT_SIGNATURE_WEIGHTS))
        return cls(
            signature_scale_floors=floors if len(floors) == len(SIGNATURE_CHANNELS) else DEFAULT_SIGNATURE_SCALE_FLOORS,
            signature_weights=weights if len(weights) == len(SIGNATURE_CHANNELS) else DEFAULT_SIGNATURE_WEIGHTS,
            share_max_distance=float(raw.get("share_max_distance", 1.6)),
            min_core_samples=int(raw.get("min_core_samples", 4)),
            min_isolate_samples=int(raw.get("min_isolate_samples", 8)),
            min_hot_readings=int(raw.get("min_hot_readings", 3)),
            sustained_hot_mean_c=float(raw.get("sustained_hot_mean_c", 575.0)),
            isolate_deviation_z=float(raw.get("isolate_deviation_z", 3.0)),
            isolate_quarantine_ratio=float(raw.get("isolate_quarantine_ratio", 0.25)),
            tearing_warn_c=float(raw.get("tearing_warn_c", 565.0)),
            anneal_trigger_c=float(raw.get("anneal_trigger_c", 580.0)),
            risk_score_trigger=float(raw.get("risk_score_trigger", 0.85)),
            long_tail_z=float(raw.get("long_tail_z", 3.5)),
            quarantine_z=float(raw.get("quarantine_z", 7.5)),
            max_parity_delta=float(raw.get("max_parity_delta", 1e-9)),
        )

    def digest(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PressEvidence:
    """Order-invariant thermal/process evidence aggregated for one press."""

    press_id: str
    input_count: int
    valid_count: int
    masked_count: int
    sentinel_isolated_count: int
    raw_mean: tuple[float, ...]
    raw_std: tuple[float, ...]
    mean_die_temp_c: float
    peak_die_temp_c: float
    mean_target_rise_c: float
    mean_normalized: tuple[float, ...]
    max_abs_z: float
    normal_count: int
    long_tail_count: int
    quarantine_count: int
    hot_reading_count: int
    anneal_reading_count: int
    robust_thermal_z: float
    signature: tuple[float, ...]


@dataclass(frozen=True)
class PressAssignment:
    press_id: str
    group_id: str
    role: str  # core_shared | attached_low_volume | attached_no_evidence | isolated


@dataclass(frozen=True)
class PressPlanGroup:
    group_id: str
    group_kind: str  # shared | isolated
    member_press_ids: tuple[str, ...]
    isolation_reason: str = ""
    cohort_key: str = ""


@dataclass(frozen=True)
class PressSharePlan:
    config_digest: str
    assignments: tuple[PressAssignment, ...]
    groups: tuple[PressPlanGroup, ...]
    evidence: tuple[PressEvidence, ...]
    isolated_press_ids: tuple[str, ...]
    grouping_digest: str

    def press_group_map(self) -> dict[str, str]:
        return {a.press_id: a.group_id for a in self.assignments}


@dataclass(frozen=True)
class GroupCompensation:
    """One versioned compensation vector shared by a press cohort (or an isolated singleton)."""

    group_id: str
    group_kind: str
    rule_version: str
    policy_digest: str
    publication_version: int
    weights: tuple[float, ...]
    bias: float
    velocity: tuple[float, ...]
    bias_velocity: float
    step: int
    valid_count: int
    contributing_count: int
    reduction_digest: str


@dataclass(frozen=True)
class PressAnnealAlert:
    """Per-press annealing verdict; always names the exact press that must stop."""

    alert_id: str
    press_id: str
    group_id: str
    publication_version: int
    rule_version: str
    annealing_recommended: bool
    must_stop: bool
    risk_level: str
    reason_codes: tuple[str, ...]
    peak_die_temp_c: float
    peak_effective_exit_temp_c: float
    tearing_risk_score: float
    hot_reading_count: int
    action: str
    message: str
    message_zh: str


@dataclass(frozen=True)
class PressCheckReport:
    press_id: str
    group_id: str
    status: str
    contributes_to_shared_cohort: bool
    evidence: PressEvidence
    alert: PressAnnealAlert


@dataclass(frozen=True)
class PressShareGroup:
    group_id: str
    group_kind: str
    member_press_ids: tuple[str, ...]
    sample_count: int
    compensation: GroupCompensation
    isolation_reason: str = ""
    cohort_key: str = ""


@dataclass(frozen=True)
class PressShareReport:
    """The complete deterministic result of one multi-press batch check."""

    version: int
    batch_id: str
    rule_version: str
    policy_digest: str
    config_digest: str
    grouping_digest: str
    consistency_digest: str
    groups: tuple[PressShareGroup, ...]
    press_reports: tuple[PressCheckReport, ...]
    alerts: tuple[PressAnnealAlert, ...]
    stop_press_ids: tuple[str, ...]
    press_group_map: dict[str, str] = field(default_factory=dict)
    total_input_count: int = 0
    accepted_count: int = 0
    rejected_window_count: int = 0
    padding_added_count: int = 0
    micro_batch_size: int = 32
    all_coherent: bool = True

    def is_coherent(self) -> bool:
        if not self.all_coherent:
            return False
        for group in self.groups:
            comp = group.compensation
            if comp.publication_version != self.version or comp.rule_version != self.rule_version:
                return False
        for alert in self.alerts:
            if alert.publication_version != self.version or alert.rule_version != self.rule_version:
                return False
        expected = {p: g for p, g in self.press_group_map.items()}
        for report in self.press_reports:
            if expected.get(report.press_id) != report.group_id:
                return False
        return True

    def to_dict(self) -> dict[str, Any]:
        # Round-trip through JSON so every tuple becomes a list and the payload is a
        # native JSON document both for in-process dispatch assertions and the wire.
        return json.loads(json.dumps(asdict(self), ensure_ascii=False))


@dataclass(frozen=True)
class PressCompensationPublication:
    """Immutable atomic release pairing cohort compensation and per-press alerts at one version."""

    version: int
    published_at_ms: int
    publication_digest: str
    report: PressShareReport

    def is_coherent(self) -> bool:
        return self.report.version == self.version and self.report.is_coherent()

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "published_at_ms": self.published_at_ms,
            "publication_digest": self.publication_digest,
            "report": self.report.to_dict(),
        }


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def stable_digest(payload: Any, length: int = 24) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:length]


def alert_id_for(version: int, rule_version: str, press_id: str) -> str:
    return "PRESS-ALERT-" + stable_digest(
        {"v": int(version), "rule": rule_version, "press": press_id}, length=16
    )


# Contract aliases for callers using the "press sharing" / "cohort" vocabulary.
PressSharingConfig = PressShareConfig
PressCohortConfig = PressShareConfig
PressSharingReport = PressShareReport
PressCohortReport = PressShareReport
PressCheckResult = PressShareReport
PressSharingPublication = PressCompensationPublication
PressPublication = PressCompensationPublication
PressCohortPlan = PressSharePlan
PressGroupingPlan = PressSharePlan
PressCohortGroup = PressShareGroup
PressSharingGroup = PressShareGroup
PressCohortCompensation = GroupCompensation
PressSharedCompensation = GroupCompensation
PressSharingAlert = PressAnnealAlert
PressStopAlert = PressAnnealAlert
PressCohortEvidence = PressEvidence
PressSharingConflict = PressPublicationConflict
