from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from extrude_die_align.billet_batch_in.contracts import BilletObservation
from extrude_die_align.billet_bench_fuzz.service import ExtrudePipelineRunner
from extrude_die_align.die_check_audit.service import DieCheckAuditService
from extrude_die_align.extrude_state_wal.contracts import (
    DieRulePolicy,
    WalConflictError,
    WalFrozenError,
    WalNotFoundError,
)
from extrude_die_align.extrude_state_wal.service import ExtrudeStateWalService

API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and WAL store check"},
    {"method": "GET", "path": "/routes", "summary": "List available API routes"},
    {"method": "GET", "path": "/api/v1/extrude/state", "summary": "Active rule version, weights, and annealing state"},
    {"method": "POST", "path": "/api/v1/extrude/batches", "summary": "Submit billet micro-batch for alignment and commit"},
    {"method": "POST", "path": "/api/v1/extrude/policies/rollback", "summary": "Rollback checkpoint revision or retract batch"},
    {"method": "GET", "path": "/api/v1/extrude/audit", "summary": "Query parity reconciliation and rollback audit trail"},
)


def load_default_policy(config_path: Path | None = None) -> DieRulePolicy:
    target = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    if target.is_file():
        return DieRulePolicy.from_dict(json.loads(target.read_text(encoding="utf-8")))
    return DieRulePolicy()


class ExtrudeApiApp:
    """In-process HTTP router and dispatcher for extrusion die alignment endpoints."""

    def __init__(self, wal_service: ExtrudeStateWalService | None = None) -> None:
        if wal_service is None:
            db_path = os.environ.get("EXTRUDE_DB_PATH", ":memory:")
            wal_service = ExtrudeStateWalService(db_path)
            wal_service.initialize(load_default_policy())
        self.wal = wal_service
        self.runner = ExtrudePipelineRunner(self.wal)
        self.audit = DieCheckAuditService()

    def _parse_body(self, raw_body: bytes | dict[str, Any] | None) -> dict[str, Any]:
        if raw_body is None:
            return {}
        if isinstance(raw_body, dict):
            return raw_body
        text = raw_body.decode("utf-8").strip()
        if not text:
            return {}
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def dispatch(
        self, method: str, target: str, raw_body: bytes | dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        parsed_url = urlparse(target)
        path = parsed_url.path
        query = parse_qs(parsed_url.query)
        upper_method = method.upper()

        if upper_method == "GET" and path == "/healthz":
            snap = self.wal.get_state_snapshot()
            return 200, {
                "status": "ok",
                "service": "extrude_die_align",
                "revision": snap["revision"],
                "rule_version": snap["rule_version"],
            }

        if upper_method == "GET" and path == "/routes":
            return 200, {"routes": list(API_ROUTES)}

        if upper_method == "GET" and path == "/api/v1/extrude/state":
            return 200, self.wal.get_state_snapshot()

        if upper_method == "GET" and path == "/api/v1/extrude/audit":
            batch_id = query.get("batch_id", [None])[0]
            try:
                limit = max(1, min(500, int(query.get("limit", ["50"])[0])))
            except ValueError:
                return 400, {"error": "invalid_limit"}
            entries = self.audit.fetch_audit_history(self.wal, batch_id=batch_id, limit=limit)
            return 200, {"audits": entries, "count": len(entries)}

        if upper_method == "POST" and path == "/api/v1/extrude/batches":
            return self._handle_post_batch(raw_body)

        if upper_method == "POST" and path == "/api/v1/extrude/policies/rollback":
            return self._handle_post_rollback(raw_body)

        return 404, {"error": "not_found", "method": upper_method, "path": path}

    def _handle_post_batch(
        self, raw_body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_body(raw_body)
            batch_id = str(payload["batch_id"])
            expected_revision = int(payload["expected_revision"])
            active_rev, active_policy = self.wal.get_active_policy()
            rule_version = str(payload.get("rule_version") or active_policy.rule_version)
            window_start_ms = int(payload["window_start_ms"])
            window_end_ms = int(payload["window_end_ms"])
            micro_batch_size = int(payload.get("micro_batch_size", 32))
            raw_records = payload.get("records")
            if not isinstance(raw_records, list):
                raise ValueError("records must be a list")
            observations = [BilletObservation.from_dict(item) for item in raw_records]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": "invalid_batch_payload", "detail": str(exc)}

        try:
            outcome = self.runner.run_batch(
                batch_id=batch_id,
                raw_records=observations,
                expected_revision=expected_revision,
                rule_version=rule_version,
                window_start_ms=window_start_ms,
                window_end_ms=window_end_ms,
                micro_batch_size=micro_batch_size,
                commit=True,
            )
        except WalFrozenError as exc:
            return 409, {"error": "batch_frozen", "detail": str(exc)}
        except WalConflictError as exc:
            return 409, {"error": "revision_or_policy_conflict", "detail": str(exc)}
        except ValueError as exc:
            return 400, {"error": "invalid_batch_window", "detail": str(exc)}

        return 200, {
            "batch_id": outcome.batch_id,
            "status": outcome.receipt.status,
            "revision": outcome.receipt.revision,
            "rule_version": outcome.receipt.rule_version,
            "policy_digest": outcome.receipt.policy_digest,
            "weights": list(outcome.step_result.next_state.weights),
            "bias": outcome.step_result.next_state.bias,
            "step": outcome.step_result.next_state.step,
            "rejected_future_count": outcome.ingestion.rejected_future_count,
            "rejected_expired_count": outcome.ingestion.rejected_expired_count,
            "sentinel_isolated_count": outcome.zone_stats.sentinel_isolated_count,
            "padding_masked_count": outcome.zone_stats.padding_masked_count,
            "quarantined_count": outcome.gate_decision.quarantined_count,
            "long_tail_count": outcome.gate_decision.long_tail_count,
            "annealing_recommended": outcome.gate_decision.annealing_recommended,
            "risk_level": outcome.gate_decision.risk_level,
            "max_parity_delta": outcome.parity_summary.max_weight_delta,
            "parity_passed": outcome.parity_summary.parity_passed,
        }

    def _handle_post_rollback(
        self, raw_body: bytes | dict[str, Any] | None
    ) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_body(raw_body)
            expected_revision = int(payload["expected_revision"])
            reason = str(payload.get("reason", "api_rollback"))
            target_revision = payload.get("target_revision")
            retract_batch_id = payload.get("retract_batch_id")
            if target_revision is None and not retract_batch_id:
                raise ValueError("either target_revision or retract_batch_id is required")
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": "invalid_rollback_payload", "detail": str(exc)}

        try:
            if retract_batch_id:
                ckpt = self.wal.retract_batch(
                    batch_id=str(retract_batch_id),
                    expected_revision=expected_revision,
                    reason=reason,
                )
            else:
                ckpt = self.wal.rollback_to_revision(
                    target_revision=int(target_revision),
                    expected_revision=expected_revision,
                    reason=reason,
                )
        except WalNotFoundError as exc:
            return 404, {"error": "target_not_found", "detail": str(exc)}
        except WalConflictError as exc:
            return 409, {"error": "revision_conflict", "detail": str(exc)}

        snap = self.wal.get_state_snapshot()
        return 200, {
            "status": "rolled_back",
            "revision": ckpt.revision,
            "rule_version": ckpt.rule_version,
            "checkpoint": ckpt.to_dict(),
            "frozen_batch_count": snap["frozen_batch_count"],
        }


def create_http_server(
    host: str = "0.0.0.0", port: int = 8000, db_path: str | None = None
) -> tuple[ThreadingHTTPServer, ExtrudeApiApp]:
    resolved_db = db_path or os.environ.get("EXTRUDE_DB_PATH", ":memory:")
    wal = ExtrudeStateWalService(resolved_db)
    wal.initialize(load_default_policy())
    app = ExtrudeApiApp(wal)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, body = app.dispatch("GET", self.path, None)
            self._send_json(status, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            status, body = app.dispatch("POST", self.path, raw)
            self._send_json(status, body)

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, app
