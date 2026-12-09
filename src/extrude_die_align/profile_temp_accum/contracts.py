from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MomentumAccumState:
    rule_version: str
    policy_digest: str
    weights: tuple[float, ...]
    bias: float
    velocity: tuple[float, ...]
    bias_velocity: float
    step: int


@dataclass(frozen=True)
class GradientStepResult:
    next_state: MomentumAccumState
    applied_lr: float
    applied_momentum: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    skipped_empty: bool
    momentum_reset: bool
    mean_loss: float
