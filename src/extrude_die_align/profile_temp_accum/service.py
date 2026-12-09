from __future__ import annotations

import math
from typing import Sequence

from extrude_die_align.billet_batch_in.contracts import FEATURE_NAMES
from extrude_die_align.die_shard_combiner.contracts import CombinedShardReduction
from extrude_die_align.extrude_state_wal.contracts import DieRulePolicy, ExtrudeCheckpoint

from .contracts import GradientStepResult, MomentumAccumState

_FEATURE_DIM = len(FEATURE_NAMES)


class ProfileTempAccumService:
    """Momentum-compensated gradient accumulation and rule-versioned schedule for thermal-rise weights."""

    def initial_state(self, policy: DieRulePolicy, dim: int = _FEATURE_DIM) -> MomentumAccumState:
        zeros = (0.0,) * dim
        return MomentumAccumState(
            rule_version=policy.rule_version,
            policy_digest=policy.policy_digest(),
            weights=zeros,
            bias=0.0,
            velocity=zeros,
            bias_velocity=0.0,
            step=0,
        )

    def state_from_checkpoint(
        self, checkpoint: ExtrudeCheckpoint, policy: DieRulePolicy
    ) -> tuple[MomentumAccumState, bool]:
        expected_digest = policy.policy_digest()
        mismatch = (
            checkpoint.rule_version != policy.rule_version
            or checkpoint.policy_digest != expected_digest
        )
        velocity = (0.0,) * len(checkpoint.weights) if mismatch else checkpoint.velocity
        return (
            MomentumAccumState(
                rule_version=policy.rule_version,
                policy_digest=expected_digest,
                weights=checkpoint.weights,
                bias=checkpoint.bias,
                velocity=velocity,
                bias_velocity=0.0,
                step=checkpoint.step,
            ),
            mismatch,
        )

    def scheduled_learning_rate(self, policy: DieRulePolicy, step: int) -> float:
        return float(policy.learning_rate) * (float(policy.lr_decay) ** max(0, int(step)))

    def clip_gradients(
        self, grad_w: Sequence[float], grad_b: float, max_norm: float
    ) -> tuple[tuple[float, ...], float, float, float, bool]:
        sq_sum = math.fsum(g * g for g in grad_w) + (grad_b * grad_b)
        raw_norm = math.sqrt(max(0.0, sq_sum))
        limit = max(1e-12, float(max_norm))
        if raw_norm <= limit:
            return tuple(float(g) for g in grad_w), float(grad_b), raw_norm, raw_norm, False
        scale = limit / raw_norm
        clipped_w = tuple(float(g) * scale for g in grad_w)
        clipped_b = float(grad_b) * scale
        return clipped_w, clipped_b, raw_norm, limit, True

    def apply_combined_reduction(
        self,
        state: MomentumAccumState,
        reduction: CombinedShardReduction,
        policy: DieRulePolicy,
    ) -> GradientStepResult:
        expected_digest = policy.policy_digest()
        if reduction.rule_version != policy.rule_version or reduction.policy_digest != expected_digest:
            raise ValueError(
                f"reduction version mismatch: {reduction.rule_version}/{reduction.policy_digest} "
                f"!= {policy.rule_version}/{expected_digest}"
            )

        dim = len(state.weights)
        if len(reduction.grad_weights_sum) != dim:
            raise ValueError(f"gradient dimension mismatch: {len(reduction.grad_weights_sum)} != {dim}")

        version_changed = (
            state.rule_version != policy.rule_version or state.policy_digest != expected_digest
        )
        prev_v = (0.0,) * dim if version_changed else state.velocity
        prev_vb = 0.0 if version_changed else state.bias_velocity

        if reduction.total_valid_count <= 0 or reduction.total_weight <= 0.0:
            aligned_state = MomentumAccumState(
                rule_version=policy.rule_version,
                policy_digest=expected_digest,
                weights=state.weights,
                bias=state.bias,
                velocity=prev_v,
                bias_velocity=prev_vb,
                step=state.step,
            )
            return GradientStepResult(
                next_state=aligned_state,
                applied_lr=self.scheduled_learning_rate(policy, state.step),
                applied_momentum=float(policy.momentum),
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                skipped_empty=True,
                momentum_reset=version_changed,
                mean_loss=0.0,
            )

        inv_weight = 1.0 / float(reduction.total_weight)
        raw_gw = [
            (reduction.grad_weights_sum[d] * inv_weight) + (float(policy.l2_reg) * state.weights[d])
            for d in range(dim)
        ]
        raw_gb = reduction.grad_bias_sum * inv_weight

        clipped_gw, clipped_gb, raw_norm, clipped_norm, was_clipped = self.clip_gradients(
            raw_gw, raw_gb, policy.max_grad_norm
        )

        lr = self.scheduled_learning_rate(policy, state.step)
        mom = float(policy.momentum)
        next_v = tuple(mom * prev_v[d] + clipped_gw[d] for d in range(dim))
        next_vb = mom * prev_vb + clipped_gb
        next_w = tuple(state.weights[d] - lr * next_v[d] for d in range(dim))
        next_b = state.bias - lr * next_vb

        next_state = MomentumAccumState(
            rule_version=policy.rule_version,
            policy_digest=expected_digest,
            weights=next_w,
            bias=next_b,
            velocity=next_v,
            bias_velocity=next_vb,
            step=state.step + 1,
        )
        return GradientStepResult(
            next_state=next_state,
            applied_lr=lr,
            applied_momentum=mom,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            skipped_empty=False,
            momentum_reset=version_changed,
            mean_loss=float(reduction.loss_sum) * inv_weight,
        )

    def predict_thermal_rise(
        self, state: MomentumAccumState, normalized_features: Sequence[float]
    ) -> float:
        if len(normalized_features) != len(state.weights):
            raise ValueError("feature vector dimension does not match compensation weights")
        return state.bias + math.fsum(
            state.weights[d] * float(normalized_features[d]) for d in range(len(state.weights))
        )

    def verify_schedule_bounds(self, policy: DieRulePolicy, step: int) -> dict[str, float]:
        lr = self.scheduled_learning_rate(policy, step)
        return {
            "effective_lr": lr,
            "momentum": float(policy.momentum),
            "l2_reg": float(policy.l2_reg),
            "max_grad_norm": float(policy.max_grad_norm),
        }
