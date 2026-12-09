"""HTTP dispatch, live-server concurrency and CLI coverage for press sharing."""

from __future__ import annotations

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


class TestPressShareHttpDispatch(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = ExtrudeStateWalService(":memory:")
        self.app = ExtrudeApiApp(self.wal)
        self.fuzz = BilletBenchFuzzService()
        self.base_ts = 1_700_000_000_000
        self.records = self.fuzz.generate_press_share_scenario(
            80, seed=20261209, window_start_ms=self.base_ts
        )
        self.window_end = self.base_ts + 80 * 250 + 60_000

    def tearDown(self) -> None:
        self.app.wal.close()

    def _payload(self, batch_id: str = "http-press-test") -> dict:
        return {
            "batch_id": batch_id,
            "micro_batch_size": 7,
            "window_start_ms": self.base_ts,
            "window_end_ms": self.window_end,
            "records": [r.to_dict() for r in self.records],
        }

    def test_post_press_check_publishes_coherent_version_and_names_stop_press(self) -> None:
        status, body = self.app.dispatch("POST", "/api/v1/extrude/press-checks", self._payload())
        self.assertEqual(status, 200, msg=body)
        self.assertEqual(body["version"], 1)
        self.assertTrue(body["publication_digest"])
        report = body["report"]
        self.assertTrue(report["all_coherent"])
        self.assertEqual(report["stop_press_ids"], ["PRESS-05"])
        self.assertEqual(report["press_group_map"]["PRESS-05"].startswith("ISOLATED-"), True)
        self.assertEqual(report["press_group_map"]["PRESS-06"].startswith("COHORT-"), True)
        hot_alerts = [a for a in report["alerts"] if a["press_id"] == "PRESS-05"]
        self.assertEqual(len(hot_alerts), 1)
        self.assertTrue(hot_alerts[0]["must_stop"])
        self.assertIn("PRESS-05", hot_alerts[0]["message_zh"])

        status, pub = self.app.dispatch("GET", "/api/v1/extrude/press-publication")
        self.assertEqual(status, 200)
        self.assertEqual(pub["version"], 1)
        self.assertEqual(pub["publication"]["report"]["stop_press_ids"], ["PRESS-05"])

        status, state = self.app.dispatch("GET", "/api/v1/extrude/state")
        self.assertEqual(status, 200)
        self.assertEqual(state["press_publication_version"], 1)
        self.assertEqual(state["press_stop_press_ids"], ["PRESS-05"])

    def test_alias_routes_and_invalid_payload(self) -> None:
        status, body = self.app.dispatch("POST", "/api/v1/extrude/press-sharing", self._payload("alias-1"))
        self.assertEqual(status, 200, msg=body)
        self.assertEqual(body["version"], 1)

        status, pub = self.app.dispatch("GET", "/api/v1/extrude/press-sharing")
        self.assertEqual(status, 200)
        self.assertEqual(pub["version"], 1)

        status, bad = self.app.dispatch(
            "POST", "/api/v1/extrude/press-checks", {"records": "not-a-list"}
        )
        self.assertEqual(status, 400)
        self.assertEqual(bad["error"], "invalid_press_check_payload")

        status, missing = self.app.dispatch("POST", "/api/v1/extrude/press-checks", {})
        self.assertEqual(status, 400)
        self.assertIn("detail", missing)

    def test_batch_response_carries_press_sharing_block(self) -> None:
        recs = [r.to_dict() for r in self.fuzz.generate_synthetic_billets(10, seed=7)]
        payload = {
            "batch_id": "http-batch-press",
            "expected_revision": 1,
            "rule_version": "die-rule-v1",
            "window_start_ms": self.base_ts,
            "window_end_ms": self.base_ts + 50_000,
            "micro_batch_size": 4,
            "records": recs,
        }
        status, body = self.app.dispatch("POST", "/api/v1/extrude/batches", payload)
        self.assertEqual(status, 200, msg=body)
        self.assertEqual(body["status"], "committed")
        self.assertIsNotNone(body["press_sharing"])
        self.assertTrue(body["press_sharing"]["all_coherent"])
        self.assertIn("PRESS-01", body["press_sharing"]["press_group_map"])


class TestPressShareCli(unittest.TestCase):
    def test_cli_press_check_reports_consistent_scope_and_stop(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli_main(["press-check", "--items", "80"])
        self.assertEqual(rc, 0, msg=out.getvalue())
        data = json.loads(out.getvalue())
        self.assertTrue(data["cli_ok"])
        self.assertTrue(data["mode_consistency"])
        self.assertEqual(data["mode_digest_count"], 1)
        self.assertEqual(data["report"]["stop_press_ids"], ["PRESS-05"])

    def test_cli_press_bench_meets_double_budget(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = cli_main(["press-bench", "--items", "200", "--batch-size", "40"])
        self.assertEqual(rc, 0, msg=out.getvalue())
        data = json.loads(out.getvalue())
        self.assertTrue(data["within_double_budget"], msg=data)
        self.assertTrue(data["all_modes_consistent"])
        self.assertLessEqual(data["time_ratio"], 2.0)
        self.assertLessEqual(data["memory_ratio"], 2.0)


class TestPressShareHttpConcurrency(unittest.TestCase):
    def test_concurrent_live_server_posts_all_coherent_same_version_family(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        fuzz = BilletBenchFuzzService()
        base_ts = 1_700_000_000_000
        records = fuzz.generate_press_share_scenario(60, seed=20261209, window_start_ms=base_ts)
        window_end = base_ts + 60 * 250 + 60_000
        port = server.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        results: list[tuple[int, int, bool, tuple[str, ...]]] = []
        errors: list[str] = []
        results_lock = threading.Lock()

        def post_worker(i: int) -> None:
            payload = {
                "batch_id": f"live-conc-{i}",
                "micro_batch_size": 5,
                "window_start_ms": base_ts,
                "window_end_ms": window_end,
                "records": [r.to_dict() for r in records],
            }
            try:
                req = urllib.request.Request(
                    base_url + "/api/v1/extrude/press-checks",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=15) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                with results_lock:
                    results.append((i, body["version"], body["report"]["all_coherent"], tuple(body["report"]["stop_press_ids"])))
            except Exception as exc:  # noqa: BLE001
                with results_lock:
                    errors.append(repr(exc))

        workers = [threading.Thread(target=post_worker, args=(i,)) for i in range(10)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=20)
            self.assertFalse(worker.is_alive())

        try:
            self.assertEqual(errors, [], msg=errors)
            self.assertEqual(len(results), 10)
            versions = sorted(version for _, version, _, _ in results)
            self.assertEqual(versions, list(range(1, 11)))
            self.assertTrue(all(coherent for _, _, coherent, _ in results))
            self.assertTrue(all(stops == ("PRESS-05",) for _, _, _, stops in results))

            with urllib.request.urlopen(base_url + "/api/v1/extrude/press-publication", timeout=10) as resp:
                current = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(current["version"], 10)
            self.assertTrue(current["publication"]["report"]["all_coherent"])
        finally:
            server.shutdown()
            server.server_close()
            app.wal.close()


if __name__ == "__main__":
    unittest.main()
