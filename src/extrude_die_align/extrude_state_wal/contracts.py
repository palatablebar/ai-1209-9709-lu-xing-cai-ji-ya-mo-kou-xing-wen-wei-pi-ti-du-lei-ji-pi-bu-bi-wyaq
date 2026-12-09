from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


class WalConflictError(RuntimeError):
    """Raised when optimistic revision locking or payload idempotency fails."""


class WalNotFoundError(KeyError):
    """Raised when a target checkpoint revision or batch record does not exist."""


class WalFrozenError(RuntimeError):
    """Raised when an operation touches a frozen or retracted batch."""


@dataclass(frozen=True)
class DieRulePolicy:
    rule_version: str = "die-rule-v1"
    num_shards: int = 4
    allow_late_ms: int = 60000
    sentinel_values: tuple[float, ...] = (-999.0, -9999.0, 9999.0)
    min_scale_floor: float = 1e-3
    learning_rate: float = 0.04
    lr_decay: float = 0.985
    momentum: float = 0.85
    l2_reg: float = 0.002
    max_grad_norm: float = 4.0
    long_tail_z: float = 3.5
    quarantine_z: float = 7.5
    tearing_warn_c: float = 565.0
    anneal_trigger_c: float = 580.0
    max_parity_delta: float = 1e-9

    def policy_digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sentinel_values"] = list(self.sentinel_values)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> DieRulePolicy:
        sentinels = tuple(float(v) for v in raw.get("sentinel_values", (-999.0, -9999.0, 9999.0)))
        return cls(
            rule_version=str(raw.get("rule_version", "die-rule-v1")),
            num_shards=int(raw.get("num_shards", 4)),
            allow_late_ms=int(raw.get("allow_late_ms", 60000)),
            sentinel_values=sentinels,
            min_scale_floor=float(raw.get("min_scale_floor", 1e-3)),
            learning_rate=float(raw.get("learning_rate", 0.04)),
            lr_decay=float(raw.get("lr_decay", 0.985)),
            momentum=float(raw.get("momentum", 0.85)),
            l2_reg=float(raw.get("l2_reg", 0.002)),
            max_grad_norm=float(raw.get("max_grad_norm", 4.0)),
            long_tail_z=float(raw.get("long_tail_z", 3.5)),
            quarantine_z=float(raw.get("quarantine_z", 7.5)),
            tearing_warn_c=float(raw.get("tearing_warn_c", 565.0)),
            anneal_trigger_c=float(raw.get("anneal_trigger_c", 580.0)),
            max_parity_delta=float(raw.get("max_parity_delta", 1e-9)),
        )


@dataclass(frozen=True)
class ExtrudeCheckpoint:
    revision: int
    rule_version: str
    policy_digest: str
    weights: tuple[float, ...]
    bias: float
    velocity: tuple[float, ...]
    step: int
    annealing_recommended: bool = False
    source_batch_id: str = "init"
    created_at_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision": self.revision,
            "rule_version": self.rule_version,
            "policy_digest": self.policy_digest,
            "weights": list(self.weights),
            "bias": self.bias,
            "velocity": list(self.velocity),
            "step": self.step,
            "annealing_recommended": self.annealing_recommended,
            "source_batch_id": self.source_batch_id,
            "created_at_ms": self.created_at_ms,
        }


@dataclass(frozen=True)
class BatchCommitReceipt:
    batch_id: str
    status: str
    revision: int
    rule_version: str
    policy_digest: str
    payload_digest: str
    frozen: bool = False
    message: str = ""


@dataclass(frozen=True)
class AuditEntry:
    audit_id: str
    batch_id: str
    event_type: str
    revision: int
    rule_version: str
    max_parity_delta: float
    quarantined_count: int
    annealing_recommended: bool
    status: str
    detail: dict[str, Any] = field(default_factory=dict)
    created_at_ms: int = 0
