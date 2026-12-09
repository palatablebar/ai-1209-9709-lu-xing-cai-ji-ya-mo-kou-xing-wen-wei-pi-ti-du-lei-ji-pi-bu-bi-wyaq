from __future__ import annotations

import time
from typing import Any, Sequence

from extrude_die_align.billet_batch_in.contracts import WindowIngestionReport
from extrude_die_align.extrude_state_wal.contracts import AuditEntry, DieRulePolicy
from extrude_die_align.extrude_state_wal.service import ExtrudeStateWalService
from extrude_die_align.profile_temp_accum.contracts import MomentumAccumState
from extrude_die_align.tearing_risk_gate.contracts import TearingGateDecision

from .contracts import AuditSyncReport, ParityCheckSummary


class DieCheckAuditService:
    """Reconciles pre/post batch numerical parity and records version-aware audit trails."""

    def compute_parity_summary(
        self,
        batch_id: str,
        revision: int,
        micro_state: MomentumAccumState,
        reference_state: MomentumAccumState,
        ingestion: WindowIngestionReport,
        gate: TearingGateDecision,
        policy: DieRulePolicy,
    ) -> ParityCheckSummary:
        if len(micro_state.weights) != len(reference_state.weights):
            raise ValueError("weight vector dimensions must match for parity audit")
        max_w_delta = max(
            (abs(a - b) for a, b in zip(micro_state.weights, reference_state.weights)),
            default=0.0,
        )
        bias_delta = abs(micro_state.bias - reference_state.bias)
        max_delta = max(max_w_delta, bias_delta)
        passed = (
            max_delta <= policy.max_parity_delta
            and micro_state.rule_version == policy.rule_version
            and gate.approved
        )
        rejected_win = ingestion.rejected_future_count + ingestion.rejected_expired_count
        return ParityCheckSummary(
            batch_id=batch_id,
            rule_version=policy.rule_version,
            revision=revision,
            micro_batch_weights=micro_state.weights,
            single_batch_weights=reference_state.weights,
            max_weight_delta=max_w_delta,
            bias_delta=bias_delta,
            parity_passed=passed,
            rejected_window_count=rejected_win,
            quarantined_count=gate.quarantined_count,
            long_tail_count=gate.long_tail_count,
            annealing_recommended=gate.annealing_recommended,
        )

    def build_audit_entry(
        self,
        summary: ParityCheckSummary,
        gate: TearingGateDecision,
        event_type: str = "batch_reconcile",
        status: str | None = None,
    ) -> AuditEntry:
        now_ms = int(time.time() * 1000)
        resolved_status = status or (
            "reconciled" if summary.parity_passed else f"blocked:{gate.block_reason or 'parity_drift'}"
        )
        audit_id = f"audit-{summary.batch_id}-{summary.revision}-{now_ms}"
        return AuditEntry(
            audit_id=audit_id,
            batch_id=summary.batch_id,
            event_type=event_type,
            revision=summary.revision,
            rule_version=summary.rule_version,
            max_parity_delta=max(summary.max_weight_delta, summary.bias_delta),
            quarantined_count=summary.quarantined_count,
            annealing_recommended=summary.annealing_recommended,
            status=resolved_status,
            detail={
                "max_weight_delta": summary.max_weight_delta,
                "bias_delta": summary.bias_delta,
                "parity_passed": summary.parity_passed,
                "rejected_window_count": summary.rejected_window_count,
                "long_tail_count": summary.long_tail_count,
                "normal_count": gate.normal_count,
                "masked_count": gate.masked_count,
                "peak_die_temp_c": gate.peak_die_temp_c,
                "risk_level": gate.risk_level,
            },
            created_at_ms=now_ms,
        )

    def record_sync(
        self,
        wal_service: ExtrudeStateWalService,
        summary: ParityCheckSummary,
        gate: TearingGateDecision,
        write_wal: bool = True,
    ) -> AuditSyncReport:
        entry = self.build_audit_entry(summary, gate)
        if write_wal:
            wal_service.record_audit(entry)
        snap = wal_service.get_state_snapshot()
        return AuditSyncReport(
            audit_id=entry.audit_id,
            batch_id=summary.batch_id,
            status=entry.status,
            parity_summary=summary,
            frozen_batch_count=int(snap["frozen_batch_count"]),
            recorded_at_ms=entry.created_at_ms,
        )

    def fetch_audit_history(
        self,
        wal_service: ExtrudeStateWalService,
        batch_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        entries: Sequence[AuditEntry] = wal_service.list_audits(batch_id=batch_id, limit=limit)
        return [
            {
                "audit_id": e.audit_id,
                "batch_id": e.batch_id,
                "event_type": e.event_type,
                "revision": e.revision,
                "rule_version": e.rule_version,
                "max_parity_delta": e.max_parity_delta,
                "quarantined_count": e.quarantined_count,
                "annealing_recommended": e.annealing_recommended,
                "status": e.status,
                "detail": e.detail,
                "created_at_ms": e.created_at_ms,
            }
            for e in entries
        ]

    def summarize_reconciliation_window(
        self, wal_service: ExtrudeStateWalService, limit: int = 20
    ) -> dict[str, Any]:
        entries = self.fetch_audit_history(wal_service, limit=limit)
        max_delta = max((float(e["max_parity_delta"]) for e in entries), default=0.0)
        anneal_count = sum(1 for e in entries if e["annealing_recommended"])
        quarantined_total = sum(int(e["quarantined_count"]) for e in entries)
        blocked_count = sum(1 for e in entries if str(e["status"]).startswith("blocked"))
        rollback_count = sum(
            1 for e in entries if e["event_type"] in {"rollback", "retraction"}
        )
        return {
            "checked_entries": len(entries),
            "max_observed_parity_delta": max_delta,
            "anneal_alert_events": anneal_count,
            "quarantined_billets_total": quarantined_total,
            "blocked_events": blocked_count,
            "rollback_events": rollback_count,
        }
