from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext
from typing import Sequence

from extrude_die_align.billet_batch_in.contracts import FEATURE_NAMES
from extrude_die_align.extrude_state_wal.contracts import DieRulePolicy
from extrude_die_align.ram_padding_zero.contracts import MaskedBilletSlot

from .contracts import (
    CanonicalBucketAccumulator,
    CombinedShardReduction,
    ShardContribution,
)

_FEATURE_DIM = len(FEATURE_NAMES)


class DieShardCombinerService:
    """Canonical hash-partitioned exact gradient and metric reducer across press shards."""

    def __init__(self, num_hash_buckets: int = 16) -> None:
        self._num_hash_buckets = max(1, int(num_hash_buckets))

    def canonical_bucket_id(self, slot: MaskedBilletSlot) -> int:
        key_text = "|".join(str(part) for part in slot.observation.canonical_key())
        digest = hashlib.blake2b(key_text.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self._num_hash_buckets

    def compute_sample_weight(self, slot: MaskedBilletSlot, policy: DieRulePolicy) -> float:
        if not slot.is_valid or slot.mask_weight <= 0.0:
            return 0.0
        max_z = max(abs(v) for v in slot.normalized_features)
        if max_z > policy.quarantine_z:
            return 0.0
        if max_z > policy.long_tail_z:
            return float(slot.mask_weight) * (policy.long_tail_z / max_z)
        return float(slot.mask_weight)

    def reduce_shard_slots(
        self,
        shard_id: int,
        slots: Sequence[MaskedBilletSlot],
        weights: Sequence[float],
        bias: float,
        policy: DieRulePolicy,
    ) -> ShardContribution:
        if len(weights) != _FEATURE_DIM:
            raise ValueError(f"expected {_FEATURE_DIM} weights, got {len(weights)}")
        digest = policy.policy_digest()
        valid_slots = sorted(
            (s for s in slots if s.is_valid and s.mask_weight > 0.0),
            key=lambda s: s.observation.canonical_key(),
        )
        masked_count = len(slots) - len(valid_slots)

        grouped: dict[int, list[MaskedBilletSlot]] = {}
        for slot in valid_slots:
            bid = self.canonical_bucket_id(slot)
            grouped.setdefault(bid, []).append(slot)

        bucket_accs: list[CanonicalBucketAccumulator] = []
        total_valid = 0
        with localcontext() as ctx:
            ctx.prec = 34
            dec_w = [Decimal.from_float(float(w)) for w in weights]
            dec_b = Decimal.from_float(float(bias))

            for bid in sorted(grouped):
                b_slots = grouped[bid]
                b_weight_sum = Decimal(0)
                b_grad_w = [Decimal(0)] * _FEATURE_DIM
                b_grad_b = Decimal(0)
                b_loss = Decimal(0)
                b_valid = 0
                b_max_temp = 0.0
                b_max_z = 0.0

                for slot in b_slots:
                    eff_w = self.compute_sample_weight(slot, policy)
                    if eff_w <= 0.0:
                        masked_count += 1
                        continue
                    b_valid += 1
                    total_valid += 1
                    dec_eff_w = Decimal.from_float(eff_w)
                    dec_x = [Decimal.from_float(v) for v in slot.normalized_features]
                    pred = dec_b + sum(dec_w[d] * dec_x[d] for d in range(_FEATURE_DIM))
                    err = pred - Decimal.from_float(slot.target_rise_c)

                    b_weight_sum += dec_eff_w
                    b_grad_b += dec_eff_w * err
                    b_loss += Decimal("0.5") * dec_eff_w * err * err
                    for d in range(_FEATURE_DIM):
                        b_grad_w[d] += dec_eff_w * err * dec_x[d]

                    die_temp = float(slot.observation.die_bearing_temp_c)
                    if die_temp > b_max_temp:
                        b_max_temp = die_temp
                    sample_z = max(abs(v) for v in slot.normalized_features)
                    if sample_z > b_max_z:
                        b_max_z = sample_z

                if b_valid > 0:
                    bucket_accs.append(
                        CanonicalBucketAccumulator(
                            bucket_id=bid,
                            valid_count=b_valid,
                            weight_sum=float(b_weight_sum),
                            grad_weights_sum=tuple(float(v) for v in b_grad_w),
                            grad_bias_sum=float(b_grad_b),
                            loss_sum=float(b_loss),
                            max_die_temp_c=b_max_temp,
                            max_abs_z=b_max_z,
                        )
                    )

        return ShardContribution(
            shard_id=shard_id,
            rule_version=policy.rule_version,
            policy_digest=digest,
            valid_count=total_valid,
            masked_count=masked_count,
            buckets=tuple(bucket_accs),
        )

    def combine_shards(
        self, contributions: Sequence[ShardContribution], policy: DieRulePolicy
    ) -> CombinedShardReduction:
        expected_digest = policy.policy_digest()
        for contrib in contributions:
            if contrib.rule_version != policy.rule_version or contrib.policy_digest != expected_digest:
                raise ValueError(
                    f"shard contribution version mismatch: {contrib.rule_version}/{contrib.policy_digest}"
                )

        merged_buckets: dict[int, list[CanonicalBucketAccumulator]] = {}
        total_masked = sum(c.masked_count for c in contributions)
        for contrib in contributions:
            for bucket in contrib.buckets:
                merged_buckets.setdefault(bucket.bucket_id, []).append(bucket)

        with localcontext() as ctx:
            ctx.prec = 34
            total_valid = 0
            total_weight = Decimal(0)
            total_grad_w = [Decimal(0)] * _FEATURE_DIM
            total_grad_b = Decimal(0)
            total_loss = Decimal(0)
            max_temp = 0.0
            max_z = 0.0

            for bid in sorted(merged_buckets):
                b_list = merged_buckets[bid]
                b_weight = Decimal(0)
                b_gw = [Decimal(0)] * _FEATURE_DIM
                b_gb = Decimal(0)
                b_ls = Decimal(0)
                for b in b_list:
                    total_valid += b.valid_count
                    b_weight += Decimal.from_float(b.weight_sum)
                    b_gb += Decimal.from_float(b.grad_bias_sum)
                    b_ls += Decimal.from_float(b.loss_sum)
                    for d in range(_FEATURE_DIM):
                        b_gw[d] += Decimal.from_float(b.grad_weights_sum[d])
                    if b.max_die_temp_c > max_temp:
                        max_temp = b.max_die_temp_c
                    if b.max_abs_z > max_z:
                        max_z = b.max_abs_z

                total_weight += b_weight
                total_grad_b += b_gb
                total_loss += b_ls
                for d in range(_FEATURE_DIM):
                    total_grad_w[d] += b_gw[d]

            gw_tuple = tuple(float(v) for v in total_grad_w)
            gb_float = float(total_grad_b)
            tw_float = float(total_weight)
            ls_float = float(total_loss)
            digest_payload = json.dumps(
                {
                    "v": policy.rule_version,
                    "d": expected_digest,
                    "n": total_valid,
                    "w": tw_float,
                    "gw": gw_tuple,
                    "gb": gb_float,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            red_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:24]

            return CombinedShardReduction(
                rule_version=policy.rule_version,
                policy_digest=expected_digest,
                total_valid_count=total_valid,
                total_masked_count=total_masked,
                total_weight=tw_float,
                grad_weights_sum=gw_tuple,
                grad_bias_sum=gb_float,
                loss_sum=ls_float,
                max_die_temp_c=max_temp,
                max_abs_z=max_z,
                bucket_count=len(merged_buckets),
                reduction_digest=red_digest,
            )
