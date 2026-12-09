from __future__ import annotations

from dataclasses import dataclass

from extrude_die_align.billet_batch_in.contracts import BilletObservation


@dataclass(frozen=True)
class ZoneMomentBucket:
    rule_version: str
    policy_digest: str
    count: int
    sentinel_isolated_count: int
    padding_masked_count: int
    anchor: tuple[float, ...]
    shifted_sum: tuple[float, ...]
    shifted_sq_sum: tuple[float, ...]


@dataclass(frozen=True)
class DieZoneStats:
    rule_version: str
    policy_digest: str
    valid_count: int
    sentinel_isolated_count: int
    padding_masked_count: int
    means: tuple[float, ...]
    stds: tuple[float, ...]
    scales: tuple[float, ...]
    zero_var_dims: tuple[int, ...]


@dataclass(frozen=True)
class MaskedBilletSlot:
    observation: BilletObservation
    is_valid: bool
    mask_weight: float
    isolation_reason: str
    raw_features: tuple[float, ...]
    normalized_features: tuple[float, ...]
    target_rise_c: float
