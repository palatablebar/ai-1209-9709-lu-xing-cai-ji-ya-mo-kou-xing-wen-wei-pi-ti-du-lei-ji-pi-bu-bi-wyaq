from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from extrude_die_align.billet_batch_in.contracts import FEATURE_NAMES, BilletObservation
from extrude_die_align.extrude_state_wal.contracts import DieRulePolicy

from .contracts import DieZoneStats, MaskedBilletSlot, ZoneMomentBucket

_FEATURE_DIM = len(FEATURE_NAMES)


class RamPaddingMaskService:
    """Isolates thermocouple sentinels, zeroes padding contributions, and computes shifted zone stats."""

    def is_sentinel_value(self, value: float, policy: DieRulePolicy) -> bool:
        if not math.isfinite(value):
            return True
        for sentinel in policy.sentinel_values:
            if abs(value - sentinel) <= 1e-9:
                return True
        return False

    def mask_observations(
        self, observations: Iterable[BilletObservation], policy: DieRulePolicy
    ) -> list[MaskedBilletSlot]:
        slots: list[MaskedBilletSlot] = []
        zeros = (0.0,) * _FEATURE_DIM
        for obs in observations:
            if obs.is_padding:
                slots.append(
                    MaskedBilletSlot(
                        observation=obs,
                        is_valid=False,
                        mask_weight=0.0,
                        isolation_reason="padding_slot",
                        raw_features=zeros,
                        normalized_features=zeros,
                        target_rise_c=0.0,
                    )
                )
                continue

            raw = obs.raw_feature_tuple()
            target = float(obs.exit_temp_rise_c)
            bad_sentinel = any(self.is_sentinel_value(v, policy) for v in raw) or self.is_sentinel_value(
                target, policy
            )
            bad_physics = raw[4] <= 0.0
            if bad_sentinel or bad_physics:
                reason = "thermocouple_sentinel" if bad_sentinel else "invalid_extrusion_ratio"
                slots.append(
                    MaskedBilletSlot(
                        observation=obs,
                        is_valid=False,
                        mask_weight=0.0,
                        isolation_reason=reason,
                        raw_features=zeros,
                        normalized_features=zeros,
                        target_rise_c=0.0,
                    )
                )
                continue

            slots.append(
                MaskedBilletSlot(
                    observation=obs,
                    is_valid=True,
                    mask_weight=1.0,
                    isolation_reason="",
                    raw_features=raw,
                    normalized_features=zeros,
                    target_rise_c=target,
                )
            )
        return slots

    def accumulate_moments(
        self, slots: Sequence[MaskedBilletSlot], policy: DieRulePolicy
    ) -> ZoneMomentBucket:
        valid_slots = sorted(
            (s for s in slots if s.is_valid), key=lambda s: s.observation.canonical_key()
        )
        pad_count = sum(1 for s in slots if not s.is_valid and s.isolation_reason == "padding_slot")
        sentinel_count = sum(1 for s in slots if not s.is_valid and s.isolation_reason != "padding_slot")
        digest = policy.policy_digest()
        if not valid_slots:
            zeros = (0.0,) * _FEATURE_DIM
            return ZoneMomentBucket(
                rule_version=policy.rule_version,
                policy_digest=digest,
                count=0,
                sentinel_isolated_count=sentinel_count,
                padding_masked_count=pad_count,
                anchor=zeros,
                shifted_sum=zeros,
                shifted_sq_sum=zeros,
            )

        anchor = valid_slots[0].raw_features
        with localcontext() as ctx:
            ctx.prec = 34
            dec_anchor = [Decimal.from_float(anchor[d]) for d in range(_FEATURE_DIM)]
            dec_sum = [Decimal(0)] * _FEATURE_DIM
            dec_sq = [Decimal(0)] * _FEATURE_DIM
            for slot in valid_slots:
                for d in range(_FEATURE_DIM):
                    delta = Decimal.from_float(slot.raw_features[d]) - dec_anchor[d]
                    dec_sum[d] += delta
                    dec_sq[d] += delta * delta
            return ZoneMomentBucket(
                rule_version=policy.rule_version,
                policy_digest=digest,
                count=len(valid_slots),
                sentinel_isolated_count=sentinel_count,
                padding_masked_count=pad_count,
                anchor=anchor,
                shifted_sum=tuple(float(v) for v in dec_sum),
                shifted_sq_sum=tuple(float(v) for v in dec_sq),
            )

    def merge_moments(
        self, buckets: Sequence[ZoneMomentBucket], policy: DieRulePolicy
    ) -> DieZoneStats:
        expected_digest = policy.policy_digest()
        for bucket in buckets:
            if bucket.rule_version != policy.rule_version or bucket.policy_digest != expected_digest:
                raise ValueError(
                    f"moment bucket version mismatch: {bucket.rule_version}/{bucket.policy_digest} "
                    f"!= {policy.rule_version}/{expected_digest}"
                )

        total_pad = sum(b.padding_masked_count for b in buckets)
        total_sentinel = sum(b.sentinel_isolated_count for b in buckets)
        non_empty = [b for b in buckets if b.count > 0]
        if not non_empty:
            zeros = (0.0,) * _FEATURE_DIM
            floors = (max(1e-12, policy.min_scale_floor),) * _FEATURE_DIM
            return DieZoneStats(
                rule_version=policy.rule_version,
                policy_digest=expected_digest,
                valid_count=0,
                sentinel_isolated_count=total_sentinel,
                padding_masked_count=total_pad,
                means=zeros,
                stds=zeros,
                scales=floors,
                zero_var_dims=tuple(range(_FEATURE_DIM)),
            )

        with localcontext() as ctx:
            ctx.prec = 34
            global_anchor = [
                min(Decimal.from_float(b.anchor[d]) for b in non_empty) for d in range(_FEATURE_DIM)
            ]
            total_count = sum(b.count for b in non_empty)
            total_shifted = [Decimal(0)] * _FEATURE_DIM
            total_sq = [Decimal(0)] * _FEATURE_DIM

            for b in non_empty:
                n_b = Decimal(b.count)
                for d in range(_FEATURE_DIM):
                    delta = Decimal.from_float(b.anchor[d]) - global_anchor[d]
                    s_b = Decimal.from_float(b.shifted_sum[d])
                    q_b = Decimal.from_float(b.shifted_sq_sum[d])
                    total_shifted[d] += s_b + n_b * delta
                    total_sq[d] += q_b + Decimal(2) * delta * s_b + n_b * delta * delta

            n_dec = Decimal(total_count)
            means: list[float] = []
            stds: list[float] = []
            scales: list[float] = []
            zero_var_dims: list[int] = []
            floor = max(1e-12, float(policy.min_scale_floor))

            for d in range(_FEATURE_DIM):
                mean_shift = total_shifted[d] / n_dec
                mean_val = float(global_anchor[d] + mean_shift)
                var_dec = (total_sq[d] / n_dec) - (mean_shift * mean_shift)
                var_val = max(0.0, float(var_dec))
                std_val = math.sqrt(var_val)
                if std_val < floor:
                    zero_var_dims.append(d)
                means.append(mean_val)
                stds.append(std_val)
                scales.append(max(std_val, floor))

            return DieZoneStats(
                rule_version=policy.rule_version,
                policy_digest=expected_digest,
                valid_count=total_count,
                sentinel_isolated_count=total_sentinel,
                padding_masked_count=total_pad,
                means=tuple(means),
                stds=tuple(stds),
                scales=tuple(scales),
                zero_var_dims=tuple(zero_var_dims),
            )

    def normalize_slots(
        self, slots: Sequence[MaskedBilletSlot], stats: DieZoneStats, policy: DieRulePolicy
    ) -> list[MaskedBilletSlot]:
        if stats.rule_version != policy.rule_version or stats.policy_digest != policy.policy_digest():
            raise ValueError("die zone stats do not match active rule policy")
        zeros = (0.0,) * _FEATURE_DIM
        normalized: list[MaskedBilletSlot] = []
        for slot in slots:
            if not slot.is_valid or slot.mask_weight <= 0.0:
                normalized.append(
                    MaskedBilletSlot(
                        observation=slot.observation,
                        is_valid=False,
                        mask_weight=0.0,
                        isolation_reason=slot.isolation_reason or "masked_zero",
                        raw_features=zeros,
                        normalized_features=zeros,
                        target_rise_c=0.0,
                    )
                )
                continue
            norm_vec = tuple(
                (slot.raw_features[d] - stats.means[d]) / stats.scales[d] for d in range(_FEATURE_DIM)
            )
            normalized.append(
                MaskedBilletSlot(
                    observation=slot.observation,
                    is_valid=True,
                    mask_weight=slot.mask_weight,
                    isolation_reason="",
                    raw_features=slot.raw_features,
                    normalized_features=norm_vec,
                    target_rise_c=slot.target_rise_c,
                )
            )
        return normalized
