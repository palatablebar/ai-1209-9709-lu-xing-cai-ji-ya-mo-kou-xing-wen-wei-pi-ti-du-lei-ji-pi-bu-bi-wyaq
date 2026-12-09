import contextlib
import io
import json
import threading
import unittest
import urllib.request

from extrude_die_align.billet_bench_fuzz import BilletBenchFuzzService
from extrude_die_align.cli import main as cli_main
from extrude_die_align.extrude_state_wal import ExtrudeStateWalService
from extrude_die_align.http_api import ExtrudeApiApp, create_http_server


class TestCliAndHttpApi(unittest.TestCase):
    def test_cli_demo_and_fault_replay_return_zero(self) -> None:
        out_demo = io.StringIO()
        with contextlib.redirect_stdout(out_demo):
            rc1 = cli_main(["demo"])
        self.assertEqual(rc1, 0)
        demo_data = json.loads(out_demo.getvalue())
        self.assertTrue(demo_data["five_way_parity_passed"])

        out_fuzz = io.StringIO()
        with contextlib.redirect_stdout(out_fuzz):
            rc2 = cli_main(["fault-replay"])
        self.assertEqual(rc2, 0)
        fuzz_data = json.loads(out_fuzz.getvalue())
        self.assertTrue(fuzz_data["passed"])

    def test_cli_bench_outputs_linear_metrics(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli_main(["bench", "--items", "120", "--batch-size", "20"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["items"], 120)
        self.assertIsInstance(data["linear_ok"], bool)

    def test_http_dispatch_healthz_routes_state_and_404(self) -> None:
        app = ExtrudeApiApp(ExtrudeStateWalService(":memory:"))
        s1, b1 = app.dispatch("GET", "/healthz")
        self.assertEqual(s1, 200)
        self.assertEqual(b1["status"], "ok")

        s2, b2 = app.dispatch("GET", "/routes")
        self.assertEqual(s2, 200)
        self.assertGreaterEqual(len(b2["routes"]), 6)

        s3, b3 = app.dispatch("GET", "/api/v1/extrude/state")
        self.assertEqual(s3, 200)
        self.assertEqual(b3["revision"], 1)

        s4, _ = app.dispatch("GET", "/api/v1/unknown")
        self.assertEqual(s4, 404)
        app.wal.close()

    def test_http_dispatch_batch_commit_idempotent_replay_and_conflict(self) -> None:
        app = ExtrudeApiApp(ExtrudeStateWalService(":memory:"))
        recs = [r.to_dict() for r in BilletBenchFuzzService().generate_synthetic_billets(8, seed=7)]
        payload = {
            "batch_id": "http-b1",
            "expected_revision": 1,
            "rule_version": "die-rule-v1",
            "window_start_ms": 1_700_000_000_000,
            "window_end_ms": 1_700_000_050_000,
            "micro_batch_size": 4,
            "records": recs,
        }
        st1, res1 = app.dispatch("POST", "/api/v1/extrude/batches", payload)
        self.assertEqual(st1, 200)
        self.assertEqual(res1["status"], "committed")
        self.assertTrue(res1["parity_passed"])

        st2, res2 = app.dispatch("POST", "/api/v1/extrude/batches", payload)
        self.assertEqual(st2, 200)
        self.assertEqual(res2["status"], "deduplicated")

        conflict_payload = dict(payload, batch_id="http-b2", expected_revision=1)
        st3, _ = app.dispatch("POST", "/api/v1/extrude/batches", conflict_payload)
        self.assertEqual(st3, 409)
        app.wal.close()

    def test_http_dispatch_rollback_freezes_batch_and_updates_audit(self) -> None:
        app = ExtrudeApiApp(ExtrudeStateWalService(":memory:"))
        recs = [r.to_dict() for r in BilletBenchFuzzService().generate_synthetic_billets(6, seed=8)]
        app.dispatch("POST", "/api/v1/extrude/batches", {
            "batch_id": "http-rb1",
            "expected_revision": 1,
            "rule_version": "die-rule-v1",
            "window_start_ms": 1_700_000_000_000,
            "window_end_ms": 1_700_000_050_000,
            "records": recs,
        })
        st_rb, rb = app.dispatch("POST", "/api/v1/extrude/policies/rollback", {
            "expected_revision": 2,
            "target_revision": 1,
            "reason": "operator_reset",
        })
        self.assertEqual(st_rb, 200)
        self.assertEqual(rb["frozen_batch_count"], 1)

        st_aud, aud = app.dispatch("GET", "/api/v1/extrude/audit?limit=10")
        self.assertEqual(st_aud, 200)
        self.assertGreaterEqual(aud["count"], 2)
        app.wal.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            app.wal.close()


if __name__ == "__main__":
    unittest.main()
