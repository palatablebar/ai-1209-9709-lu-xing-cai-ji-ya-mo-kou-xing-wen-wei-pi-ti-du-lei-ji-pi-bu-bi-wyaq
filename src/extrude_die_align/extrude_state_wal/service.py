from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from .contracts import (
    AuditEntry,
    BatchCommitReceipt,
    DieRulePolicy,
    ExtrudeCheckpoint,
    WalConflictError,
    WalFrozenError,
    WalNotFoundError,
)


class ExtrudeStateWalService:
    """SQLite WAL ledger for die rule versions, checkpoints, and idempotent commits."""

    def __init__(self, db_path: str = ":memory:", feature_dim: int = 5) -> None:
        self._db_path = db_path
        self._feature_dim = feature_dim
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        self.initialize()

    def _configure_pragmas(self) -> None:
        with self._lock:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute("PRAGMA busy_timeout=3000")

    def initialize(self, default_policy: DieRulePolicy | None = None) -> None:
        policy = default_policy or DieRulePolicy()
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS die_rule_versions (
                    rule_version TEXT PRIMARY KEY,
                    policy_digest TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 0,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS extrude_checkpoints (
                    revision INTEGER PRIMARY KEY,
                    rule_version TEXT NOT NULL,
                    policy_digest TEXT NOT NULL,
                    weights_json TEXT NOT NULL,
                    bias REAL NOT NULL,
                    velocity_json TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    annealing_recommended INTEGER NOT NULL DEFAULT 0,
                    source_batch_id TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS batch_commits (
                    batch_id TEXT PRIMARY KEY,
                    revision INTEGER NOT NULL,
                    rule_version TEXT NOT NULL,
                    policy_digest TEXT NOT NULL,
                    payload_digest TEXT NOT NULL,
                    frozen INTEGER NOT NULL DEFAULT 0,
                    freeze_reason TEXT NOT NULL DEFAULT '',
                    created_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS audit_log (
                    audit_id TEXT PRIMARY KEY,
                    batch_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    rule_version TEXT NOT NULL,
                    max_parity_delta REAL NOT NULL,
                    quarantined_count INTEGER NOT NULL,
                    annealing_recommended INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL
                );
                """
            )
            row = self._conn.execute("SELECT COUNT(*) AS cnt FROM extrude_checkpoints").fetchone()
            if row["cnt"] == 0:
                zeros = (0.0,) * self._feature_dim
                init_ckpt = ExtrudeCheckpoint(
                    revision=1,
                    rule_version=policy.rule_version,
                    policy_digest=policy.policy_digest(),
                    weights=zeros,
                    bias=0.0,
                    velocity=zeros,
                    step=0,
                    annealing_recommended=False,
                    source_batch_id="init",
                    created_at_ms=now_ms,
                )
                self._conn.execute("BEGIN IMMEDIATE")
                try:
                    self._upsert_rule_row(policy, now_ms)
                    self._insert_checkpoint_row(init_ckpt, 1, now_ms)
                    self._conn.execute("COMMIT")
                except Exception:
                    self._conn.execute("ROLLBACK")
                    raise

    def _upsert_rule_row(self, policy: DieRulePolicy, now_ms: int) -> None:
        self._conn.execute("UPDATE die_rule_versions SET is_active = 0")
        self._conn.execute(
            "INSERT INTO die_rule_versions(rule_version, policy_digest, policy_json, is_active, created_at_ms) "
            "VALUES (?, ?, ?, 1, ?) ON CONFLICT(rule_version) DO UPDATE SET "
            "policy_digest=excluded.policy_digest, policy_json=excluded.policy_json, is_active=1",
            (policy.rule_version, policy.policy_digest(), json.dumps(policy.to_dict()), now_ms),
        )

    def _insert_checkpoint_row(self, ckpt: ExtrudeCheckpoint, revision: int, now_ms: int) -> None:
        self._conn.execute(
            "INSERT INTO extrude_checkpoints(revision, rule_version, policy_digest, weights_json, bias, "
            "velocity_json, step, annealing_recommended, source_batch_id, created_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                revision,
                ckpt.rule_version,
                ckpt.policy_digest,
                json.dumps(list(ckpt.weights)),
                ckpt.bias,
                json.dumps(list(ckpt.velocity)),
                ckpt.step,
                int(ckpt.annealing_recommended),
                ckpt.source_batch_id,
                now_ms,
            ),
        )

    def _insert_audit_row(self, entry: AuditEntry, revision: int, now_ms: int) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO audit_log(audit_id, batch_id, event_type, revision, rule_version, "
            "max_parity_delta, quarantined_count, annealing_recommended, status, detail_json, created_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                entry.audit_id,
                entry.batch_id,
                entry.event_type,
                revision,
                entry.rule_version,
                entry.max_parity_delta,
                entry.quarantined_count,
                int(entry.annealing_recommended),
                entry.status,
                json.dumps(entry.detail, sort_keys=True),
                entry.created_at_ms or now_ms,
            ),
        )

    def _row_to_checkpoint(self, row: sqlite3.Row) -> ExtrudeCheckpoint:
        return ExtrudeCheckpoint(
            revision=int(row["revision"]),
            rule_version=str(row["rule_version"]),
            policy_digest=str(row["policy_digest"]),
            weights=tuple(float(v) for v in json.loads(row["weights_json"])),
            bias=float(row["bias"]),
            velocity=tuple(float(v) for v in json.loads(row["velocity_json"])),
            step=int(row["step"]),
            annealing_recommended=bool(row["annealing_recommended"]),
            source_batch_id=str(row["source_batch_id"]),
            created_at_ms=int(row["created_at_ms"]),
        )

    def _latest_in_tx(self) -> ExtrudeCheckpoint:
        row = self._conn.execute("SELECT * FROM extrude_checkpoints ORDER BY revision DESC LIMIT 1").fetchone()
        if row is None:
            raise WalNotFoundError("no checkpoint initialized")
        return self._row_to_checkpoint(row)

    def get_active_policy(self) -> tuple[int, DieRulePolicy]:
        with self._lock:
            ckpt = self.get_latest_checkpoint()
            row = self._conn.execute("SELECT policy_json FROM die_rule_versions WHERE is_active = 1 LIMIT 1").fetchone()
            return ckpt.revision, (DieRulePolicy.from_dict(json.loads(row["policy_json"])) if row else DieRulePolicy())

    def get_latest_checkpoint(self) -> ExtrudeCheckpoint:
        with self._lock:
            return self._latest_in_tx()

    def publish_rule_version(self, policy: DieRulePolicy, expected_revision: int) -> tuple[int, DieRulePolicy]:
        now_ms = int(time.time() * 1000)
        digest = policy.policy_digest()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._latest_in_tx()
                if current.revision != expected_revision:
                    raise WalConflictError(f"revision mismatch: expected {expected_revision}, active {current.revision}")
                self._upsert_rule_row(policy, now_ms)
                new_rev = current.revision + 1
                next_ckpt = ExtrudeCheckpoint(
                    revision=new_rev,
                    rule_version=policy.rule_version,
                    policy_digest=digest,
                    weights=current.weights,
                    bias=current.bias,
                    velocity=(0.0,) * len(current.weights),
                    step=current.step,
                    annealing_recommended=current.annealing_recommended,
                    source_batch_id=f"policy:{policy.rule_version}",
                    created_at_ms=now_ms,
                )
                self._insert_checkpoint_row(next_ckpt, new_rev, now_ms)
                self._insert_audit_row(
                    AuditEntry(
                        audit_id=f"audit-policy-{new_rev}",
                        batch_id=next_ckpt.source_batch_id,
                        event_type="policy_publish",
                        revision=new_rev,
                        rule_version=policy.rule_version,
                        max_parity_delta=0.0,
                        quarantined_count=0,
                        annealing_recommended=current.annealing_recommended,
                        status="applied",
                        detail={"policy_digest": digest, "prev_revision": current.revision},
                        created_at_ms=now_ms,
                    ),
                    new_rev,
                    now_ms,
                )
                self._conn.execute("COMMIT")
                return new_rev, policy
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def commit_batch(
        self,
        batch_id: str,
        payload_digest: str,
        expected_revision: int,
        rule_version: str,
        next_checkpoint: ExtrudeCheckpoint,
        audit_entry: AuditEntry | None = None,
    ) -> BatchCommitReceipt:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
                if existing is not None:
                    if bool(existing["frozen"]):
                        raise WalFrozenError(f"batch {batch_id} is frozen: {existing['freeze_reason']}")
                    if str(existing["payload_digest"]) != payload_digest:
                        raise WalConflictError(f"batch {batch_id} payload digest mismatch")
                    self._conn.execute("COMMIT")
                    return BatchCommitReceipt(
                        batch_id=batch_id,
                        status="deduplicated",
                        revision=int(existing["revision"]),
                        rule_version=str(existing["rule_version"]),
                        policy_digest=str(existing["policy_digest"]),
                        payload_digest=payload_digest,
                        frozen=False,
                        message="idempotent replay returned existing commit",
                    )

                current = self._latest_in_tx()
                if current.revision != expected_revision:
                    raise WalConflictError(f"optimistic lock conflict: expected {expected_revision}, active {current.revision}")
                if current.rule_version != rule_version:
                    raise WalConflictError(f"rule version mismatch: batch {rule_version}, active {current.rule_version}")

                new_rev = current.revision + 1
                self._conn.execute(
                    "INSERT INTO batch_commits(batch_id, revision, rule_version, policy_digest, payload_digest, "
                    "frozen, freeze_reason, created_at_ms) VALUES (?, ?, ?, ?, ?, 0, '', ?)",
                    (batch_id, new_rev, rule_version, next_checkpoint.policy_digest, payload_digest, now_ms),
                )
                self._insert_checkpoint_row(
                    ExtrudeCheckpoint(
                        revision=new_rev,
                        rule_version=rule_version,
                        policy_digest=next_checkpoint.policy_digest,
                        weights=next_checkpoint.weights,
                        bias=next_checkpoint.bias,
                        velocity=next_checkpoint.velocity,
                        step=next_checkpoint.step,
                        annealing_recommended=next_checkpoint.annealing_recommended,
                        source_batch_id=batch_id,
                        created_at_ms=now_ms,
                    ),
                    new_rev,
                    now_ms,
                )
                if audit_entry is not None:
                    self._insert_audit_row(audit_entry, new_rev, now_ms)
                self._conn.execute("COMMIT")
                return BatchCommitReceipt(
                    batch_id=batch_id,
                    status="committed",
                    revision=new_rev,
                    rule_version=rule_version,
                    policy_digest=next_checkpoint.policy_digest,
                    payload_digest=payload_digest,
                    frozen=False,
                    message="committed batch checkpoint",
                )
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _restore_in_tx(
        self,
        current: ExtrudeCheckpoint,
        target: ExtrudeCheckpoint,
        freeze_op: str,
        freeze_rev: int,
        reason: str,
        event_type: str,
        source_label: str,
        audit_status: str,
        detail: dict[str, Any],
        now_ms: int,
    ) -> ExtrudeCheckpoint:
        self._conn.execute(
            f"UPDATE batch_commits SET frozen = 1, freeze_reason = ? WHERE revision {freeze_op} ?",
            (reason, freeze_rev),
        )
        self._conn.execute("UPDATE die_rule_versions SET is_active = 0")
        self._conn.execute("UPDATE die_rule_versions SET is_active = 1 WHERE rule_version = ?", (target.rule_version,))
        new_rev = current.revision + 1
        restored = ExtrudeCheckpoint(
            revision=new_rev,
            rule_version=target.rule_version,
            policy_digest=target.policy_digest,
            weights=target.weights,
            bias=target.bias,
            velocity=target.velocity,
            step=target.step,
            annealing_recommended=target.annealing_recommended,
            source_batch_id=source_label,
            created_at_ms=now_ms,
        )
        self._insert_checkpoint_row(restored, new_rev, now_ms)
        self._insert_audit_row(
            AuditEntry(
                audit_id=f"audit-{event_type}-{new_rev}",
                batch_id=source_label,
                event_type=event_type,
                revision=new_rev,
                rule_version=target.rule_version,
                max_parity_delta=0.0,
                quarantined_count=0,
                annealing_recommended=target.annealing_recommended,
                status=audit_status,
                detail=detail,
                created_at_ms=now_ms,
            ),
            new_rev,
            now_ms,
        )
        return restored

    def rollback_to_revision(self, target_revision: int, expected_revision: int, reason: str = "policy_rollback") -> ExtrudeCheckpoint:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._latest_in_tx()
                if current.revision != expected_revision:
                    raise WalConflictError(f"rollback conflict: expected {expected_revision}, active {current.revision}")
                target_row = self._conn.execute("SELECT * FROM extrude_checkpoints WHERE revision = ?", (target_revision,)).fetchone()
                if target_row is None:
                    raise WalNotFoundError(f"target revision {target_revision} not found")
                restored = self._restore_in_tx(
                    current,
                    self._row_to_checkpoint(target_row),
                    ">",
                    target_revision,
                    reason,
                    "rollback",
                    f"rollback->{target_revision}",
                    "frozen_superseded",
                    {"target_revision": target_revision, "reason": reason},
                    now_ms,
                )
                self._conn.execute("COMMIT")
                return restored
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retract_batch(self, batch_id: str, expected_revision: int, reason: str = "late_retraction") -> ExtrudeCheckpoint:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._latest_in_tx()
                if current.revision != expected_revision:
                    raise WalConflictError(f"retract conflict: expected {expected_revision}, active {current.revision}")
                batch_row = self._conn.execute("SELECT * FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
                if batch_row is None:
                    raise WalNotFoundError(f"batch {batch_id} not found")
                batch_rev = int(batch_row["revision"])
                prior_row = self._conn.execute(
                    "SELECT * FROM extrude_checkpoints WHERE revision < ? ORDER BY revision DESC LIMIT 1", (batch_rev,)
                ).fetchone()
                if prior_row is None:
                    raise WalNotFoundError(f"no prior checkpoint before revision {batch_rev}")
                restored = self._restore_in_tx(
                    current,
                    self._row_to_checkpoint(prior_row),
                    ">=",
                    batch_rev,
                    reason,
                    "retraction",
                    batch_id,
                    "frozen_retracted",
                    {"retracted_revision": batch_rev, "restored_to": int(prior_row["revision"]), "reason": reason},
                    now_ms,
                )
                self._conn.execute("COMMIT")
                return restored
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_audit(self, entry: AuditEntry) -> None:
        now_ms = int(time.time() * 1000)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._insert_audit_row(entry, entry.revision, now_ms)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def list_audits(self, batch_id: str | None = None, limit: int = 50) -> list[AuditEntry]:
        with self._lock:
            if batch_id:
                rows = self._conn.execute(
                    "SELECT * FROM audit_log WHERE batch_id = ? ORDER BY created_at_ms DESC, rowid DESC LIMIT ?",
                    (batch_id, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM audit_log ORDER BY created_at_ms DESC, rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [
                AuditEntry(
                    audit_id=str(r["audit_id"]),
                    batch_id=str(r["batch_id"]),
                    event_type=str(r["event_type"]),
                    revision=int(r["revision"]),
                    rule_version=str(r["rule_version"]),
                    max_parity_delta=float(r["max_parity_delta"]),
                    quarantined_count=int(r["quarantined_count"]),
                    annealing_recommended=bool(r["annealing_recommended"]),
                    status=str(r["status"]),
                    detail=json.loads(r["detail_json"]),
                    created_at_ms=int(r["created_at_ms"]),
                )
                for r in rows
            ]

    def is_batch_frozen(self, batch_id: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT frozen FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            return bool(row["frozen"]) if row is not None else False

    def get_state_snapshot(self) -> dict[str, Any]:
        with self._lock:
            rev, policy = self.get_active_policy()
            ckpt = self.get_latest_checkpoint()
            counts = self._conn.execute(
                "SELECT COUNT(*) AS total, SUM(CASE WHEN frozen = 1 THEN 1 ELSE 0 END) AS frozen_cnt FROM batch_commits"
            ).fetchone()
            return {
                "revision": rev,
                "rule_version": policy.rule_version,
                "policy_digest": policy.policy_digest(),
                "policy": policy.to_dict(),
                "checkpoint": ckpt.to_dict(),
                "committed_batch_count": int(counts["total"] or 0),
                "frozen_batch_count": int(counts["frozen_cnt"] or 0),
            }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
