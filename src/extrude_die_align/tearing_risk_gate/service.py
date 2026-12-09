from __future__ import annotations

import math
from typing import Sequence

from extrude_die_align.extrude_state_wal.contracts import DieRulePolicy
from extrude_die_align.extrude_state_wal.service import ExtrudeStateWalService
from extrude_die_align.profile_temp_accum.contracts import GradientStepResult
from extrude_die_align.ram_padding_zero.contracts import MaskedBilletSlot

from .contracts import BilletRiskAssessment, TearingGateDecision


class TearingRiskGateService:
    """Evaluates surface tearing risk, isolates extreme outliers, and enforces versioned commit gates."""

    def evaluate_slots(
        self,
        batch_id: str,
        slots: Sequence[MaskedBilletSlot],
        step_result: GradientStepResult,
        policy: DieRulePolicy,
        expected_revision: int,
        wal_service: ExtrudeStateWalService | None = None,
    ) -> TearingGateDecision:
        weights = step_result.next_state.weights
        bias = step_result.next_state.bias

        assessments: list[BilletRiskAssessment] = []
        normal_cnt = 0
        long_tail_cnt = 0
        quarantined_cnt = 0
        masked_cnt = 0
        peak_die_temp = 0.0
        risk_accum = 0.0
        active_eval_cnt = 0

        for slot in sorted(slots, key=lambda s: s.observation.canonical_key()):
            if not slot.is_valid or slot.mask_weight <= 0.0:
                masked_cnt += 1
                assessments.append(
                    BilletRiskAssessment(
                        canonical_key=slot.observation.canonical_key(),
                        billet_id=slot.observation.billet_id,
                        max_abs_z=0.0,
                        predicted_rise_c=0.0,
                        die_bearing_temp_c=0.0,
                        disposition="masked",
                        effective_weight=0.0,
                    )
                )
                continue

            max_z = max(abs(v) for v in slot.normalized_features)
            pred_rise = bias + math.fsum(
                weights[d] * slot.normalized_features[d] for d in range(len(weights))
            )
            die_temp = float(slot.observation.die_bearing_temp_c)

            if max_z > policy.quarantine_z:
                quarantined_cnt += 1
                disposition = "quarantined"
                eff_w = 0.0
            else:
                if max_z > policy.long_tail_z:
                    long_tail_cnt += 1
                    disposition = "long_tail_downweighted"
                    eff_w = slot.mask_weight * (policy.long_tail_z / max_z)
                else:
                    normal_cnt += 1
                    disposition = "normal"
                    eff_w = slot.mask_weight

                effective_exit_temp = die_temp + max(0.0, pred_rise)
                if effective_exit_temp > peak_die_temp:
                    peak_die_temp = effective_exit_temp
                temp_margin = max(0.0, effective_exit_temp - policy.tearing_warn_c)
                risk_accum += eff_w * (temp_margin / 25.0 + 0.1 * max_z)
                active_eval_cnt += 1

            assessments.append(
                BilletRiskAssessment(
                    canonical_key=slot.observation.canonical_key(),
                    billet_id=slot.observation.billet_id,
                    max_abs_z=max_z,
                    predicted_rise_c=pred_rise,
                    die_bearing_temp_c=die_temp,
                    disposition=disposition,
                    effective_weight=eff_w,
                )
            )

        mean_risk = (risk_accum / active_eval_cnt) if active_eval_cnt > 0 else 0.0
        total_non_masked = normal_cnt + long_tail_cnt + quarantined_cnt
        quarantine_ratio = (quarantined_cnt / total_non_masked) if total_non_masked > 0 else 0.0
        anneal = (
            peak_die_temp >= policy.anneal_trigger_c
            or mean_risk >= 0.85
            or quarantine_ratio > 0.25
        )

        if anneal:
            risk_level = "critical"
        elif peak_die_temp >= policy.tearing_warn_c or long_tail_cnt > 0:
            risk_level = "elevated"
        else:
            risk_level = "low"

        approved = True
        block_reason = ""
        if step_result.next_state.rule_version != policy.rule_version:
            approved = False
            block_reason = "step_rule_version_mismatch"
        elif wal_service is not None:
            if wal_service.is_batch_frozen(batch_id):
                approved = False
                block_reason = f"batch_{batch_id}_frozen"
            else:
                active_rev, active_policy = wal_service.get_active_policy()
                if active_policy.rule_version != policy.rule_version:
                    approved = False
                    block_reason = (
                        f"stale_rule_version:{policy.rule_version}!=active:{active_policy.rule_version}"
                    )
                elif active_rev != expected_revision:
                    approved = False
                    block_reason = f"stale_revision:{expected_revision}!=active:{active_rev}"

        return TearingGateDecision(
            batch_id=batch_id,
            rule_version=policy.rule_version,
            expected_revision=expected_revision,
            approved=approved,
            block_reason=block_reason,
            normal_count=normal_cnt,
            long_tail_count=long_tail_cnt,
            quarantined_count=quarantined_cnt,
            masked_count=masked_cnt,
            peak_die_temp_c=peak_die_temp,
            tearing_risk_score=mean_risk,
            annealing_recommended=anneal,
            risk_level=risk_level,
            assessments=tuple(assessments),
        )

    def summarize_annealing_alerts(self, decision: TearingGateDecision) -> dict[str, object]:
        quarantined_ids = [
            item.billet_id for item in decision.assessments if item.disposition == "quarantined"
        ]
        long_tail_ids = [
            item.billet_id
            for item in decision.assessments
            if item.disposition == "long_tail_downweighted"
        ]
        return {
            "batch_id": decision.batch_id,
            "approved": decision.approved,
            "annealing_recommended": decision.annealing_recommended,
            "risk_level": decision.risk_level,
            "peak_die_temp_c": round(decision.peak_die_temp_c, 3),
            "quarantined_billets": quarantined_ids,
            "long_tail_billets": long_tail_ids,
        }
