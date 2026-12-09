from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from typing import Sequence

from extrude_die_align.billet_batch_in.contracts import BilletObservation
from extrude_die_align.billet_bench_fuzz.service import (
    BilletBenchFuzzService,
    ExtrudePipelineRunner,
)
from extrude_die_align.extrude_state_wal.contracts import DieRulePolicy
from extrude_die_align.extrude_state_wal.service import ExtrudeStateWalService
from extrude_die_align.http_api import create_http_server, load_default_policy


def run_demo() -> dict[str, object]:
    policy = load_default_policy()
    wal = ExtrudeStateWalService(":memory:")
    wal.initialize(policy)
    runner = ExtrudePipelineRunner(wal)
    fuzz_svc = BilletBenchFuzzService()

    base_ts = 1_700_000_000_000
    billets = fuzz_svc.generate_synthetic_billets(24, seed=9709, window_start_ms=base_ts)
    billets.append(
        BilletObservation(
            press_id="PRESS-02",
            lot_id="LOT-ANOM",
            billet_id="B-SENTINEL",
            seq_no=99,
            ts_ms=base_ts + 1000,
            billet_temp_c=-999.0,
            ram_speed_mm_s=8.0,
            container_temp_c=430.0,
            die_bearing_temp_c=520.0,
            extrusion_ratio=25.0,
            exit_temp_rise_c=15.0,
        )
    )
    billets.append(
        BilletObservation(
            press_id="PRESS-03",
            lot_id="LOT-HOT",
            billet_id="B-HOT",
            seq_no=100,
            ts_ms=base_ts + 1500,
            billet_temp_c=502.0,
            ram_speed_mm_s=11.0,
            container_temp_c=442.0,
            die_bearing_temp_c=584.0,
            extrusion_ratio=32.0,
            exit_temp_rise_c=26.5,
        )
    )

    outcome = runner.run_batch(
        batch_id="demo-batch-001",
        raw_records=billets,
        expected_revision=1,
        rule_version=policy.rule_version,
        window_start_ms=base_ts,
        window_end_ms=base_ts + 60_000,
        micro_batch_size=8,
        commit=True,
    )
    parity = fuzz_svc.run_five_way_parity(billets[:20], policy=policy)
    snap = wal.get_state_snapshot()
    wal.close()
    return {
        "batch_id": outcome.batch_id,
        "commit_status": outcome.receipt.status,
        "revision": outcome.receipt.revision,
        "rule_version": outcome.receipt.rule_version,
        "weights": list(outcome.step_result.next_state.weights),
        "sentinel_isolated": outcome.zone_stats.sentinel_isolated_count,
        "padding_masked": outcome.zone_stats.padding_masked_count,
        "quarantined_count": outcome.gate_decision.quarantined_count,
        "annealing_recommended": outcome.gate_decision.annealing_recommended,
        "risk_level": outcome.gate_decision.risk_level,
        "max_parity_delta": parity.max_delta,
        "five_way_parity_passed": parity.passed,
        "committed_batch_count": snap["committed_batch_count"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="extrude_die_align",
        description="Horizontal aluminum extrusion die-exit temperature alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end extrusion micro-batch alignment demo")

    bench_p = sub.add_parser("bench", help="Run linear O(N) scaling and tracemalloc benchmark")
    bench_p.add_argument("--items", type=int, default=1500)
    bench_p.add_argument("--batch-size", type=int, default=50)

    sub.add_parser("fault-replay", aliases=["fuzz"], help="Run 5-way parity and fault replay suite")

    serve_p = sub.add_parser("serve", help="Start HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8000)
    serve_p.add_argument("--db-path", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "bench":
        report = BilletBenchFuzzService().run_linear_bench(
            items=args.items, batch_size=args.batch_size
        )
        print(json.dumps(dataclasses.asdict(report), ensure_ascii=False, indent=2))
        return 0 if report.linear_ok else 1

    if args.command in ("fault-replay", "fuzz"):
        report = BilletBenchFuzzService().run_fault_replay()
        print(json.dumps(dataclasses.asdict(report), ensure_ascii=False, indent=2))
        return 0 if report.passed else 1

    if args.command == "serve":
        db_path = args.db_path or os.environ.get("EXTRUDE_DB_PATH", "/data/extrude_ledger.sqlite3")
        server, app = create_http_server(host=args.host, port=args.port, db_path=db_path)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.wal.close()
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
