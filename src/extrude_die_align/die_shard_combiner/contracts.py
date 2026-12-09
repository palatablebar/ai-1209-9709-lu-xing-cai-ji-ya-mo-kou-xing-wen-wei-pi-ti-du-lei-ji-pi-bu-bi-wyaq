from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CanonicalBucketAccumulator:
    bucket_id: int
    valid_count: int
    weight_sum: float
    grad_weights_sum: tuple[float, ...]
    grad_bias_sum: float
    loss_sum: float
    max_die_temp_c: float
    max_abs_z: float


@dataclass(frozen=True)
class ShardContribution:
    shard_id: int
    rule_version: str
    policy_digest: str
    valid_count: int
    masked_count: int
    buckets: tuple[CanonicalBucketAccumulator, ...]


@dataclass(frozen=True)
class CombinedShardReduction:
    rule_version: str
    policy_digest: str
    total_valid_count: int
    total_masked_count: int
    total_weight: float
    grad_weights_sum: tuple[float, ...]
    grad_bias_sum: float
    loss_sum: float
    max_die_temp_c: float
    max_abs_z: float
    bucket_count: int
    reduction_digest: str
