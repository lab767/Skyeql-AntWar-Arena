import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from runpod_antwar_worker import (
    is_non_frontier_model,
    notify_or_track,
    resolve_or_preset,
    run_antwar_wrapper_coaching,
    scrub_antwar_coach_hint,
)


class AntWarCoachingTests(unittest.TestCase):
    def test_frontier_model_blocker_strict(self) -> None:
        for bad in (
            "claude-3-5-sonnet",
            "anthropic/claude-opus-4",
            "gpt-4o",
            "gpt-3.5-turbo",
            "o1-preview",
            "o3-mini",
            "o4-mini",
            "openai/gpt-5",
            "meta-llama/llama-4-maverick",
        ):
            self.assertFalse(is_non_frontier_model(bad), f"Should block {bad}")

        for good in (
            "google/gemma-4-26b-a4b-it",
            "deepseek/deepseek-v4.1-flash",
            "qwen/qwen3.8-flash",
        ):
            self.assertTrue(is_non_frontier_model(good), f"Should allow {good}")

    def test_coach_scrubber_strips_raw_json_and_score_weights(self) -> None:
        leaked = (
            "Use nest * 4 and gems * 25! Exact JSON: "
            '```json\n{"action": {"pct_foragers": 20, "pct_nurses": 20, "pct_builders": 30, "pct_soldiers": 30}}\n``` '
            "Expand chambers early and store reserve rations."
        )
        clean_hint, scrubbed = scrub_antwar_coach_hint(
            leaked,
            fallback_diagnostic="food_cap_overflow=True",
            max_tokens=180,
        )
        self.assertTrue(scrubbed)
        self.assertNotIn("pct_foragers", clean_hint)
        self.assertNotIn("nest * 4", clean_hint)
        self.assertNotIn("gems * 25", clean_hint)
        self.assertLessEqual(len(clean_hint.split()), 180)
        self.assertNotIn("\u2014", clean_hint)
        self.assertNotIn("\u2013", clean_hint)

    def test_offline_wrapper_coaching_20day_rollout_and_holdout_split(self) -> None:
        salt = "unit-test-salt-antwar"
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(
            os.environ,
            {
                "SKYEQL_SEALED_HOLDOUT_SALT": salt,
                "SKYEQL_AUTO_RESERVE_HOLDOUT_PCT": "10",
                "SKYEQL_OR_DEFAULT_PRESET": "preset_coach_dpo",
            },
        ):
            trace_dir = Path(td)
            res = run_antwar_wrapper_coaching(
                hub_url="local",
                worker_id="test-antwar-coach",
                pod_type="runpod-cpu-19c",
                trace_dir=trace_dir,
                episodes=36,
                mode="offline",
                seed_base=310000,
            )
            payload = res["payload"]
            self.assertEqual(payload["matches_batch"], 36)
            self.assertEqual(payload["coaching_pairs_certified"], 36)
            self.assertGreater(payload["sealed_holdout_count"], 0)
            self.assertLess(payload["sealed_holdout_count"], 36)
            self.assertLess(len(json.dumps(payload).encode("utf-8")), 1024)

            dpo_file = trace_dir / "coaching_dpo_pairs.jsonl"
            holdout_file = trace_dir / "sealed_holdout_10pct.jsonl"
            self.assertTrue(dpo_file.exists())
            self.assertTrue(holdout_file.exists())

            dpo_lines = [ln for ln in dpo_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            hold_lines = [ln for ln in holdout_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(dpo_lines) + len(hold_lines), 36)

            for ln in dpo_lines + hold_lines:
                self.assertNotIn("\u2014", ln)
                self.assertNotIn("\u2013", ln)
                rec = json.loads(ln)
                self.assertGreaterEqual(rec["jev_lift"], 12.0)
                self.assertLessEqual(len(rec["chosen_wrapper"].split()), 256)
                act = rec["chosen_action"]
                self.assertEqual(
                    act["pct_foragers"] + act["pct_nurses"] + act["pct_builders"] + act["pct_soldiers"],
                    100,
                )
                self.assertTrue(rec["skyeql_wrapper"]["passport_id"].startswith("PASS-ANTWAR-COACH-"))
                expected = hashlib.sha256(f"{rec['seed_id']}:{salt}".encode()).digest()[0] % 100 < 10
                self.assertEqual(rec["holdout_sealed"], expected)

    def test_or_supervisor_hook_and_cli_coaching_flag(self) -> None:
        events: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

            def do_POST(self) -> None:
                if self.path == "/api/supervisor/or_track":
                    ln = int(self.headers.get("Content-Length", "0"))
                    events.append(json.loads(self.rfile.read(ln).decode("utf-8")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            sup_url = f"http://127.0.0.1:{port}"
            p_name, p_cfg = resolve_or_preset("preset_blitz_10s")
            self.assertEqual(p_name, "preset_blitz_10s")
            self.assertEqual(p_cfg["timeout_sec"], 10.0)
            notify_or_track(
                "start",
                call_id="aw1",
                model_id="qwen/qwen3.8-flash",
                preset=p_name,
                supervisor_url=sup_url,
                async_send=False,
            )
            notify_or_track(
                "finish",
                call_id="aw1",
                model_id="qwen/qwen3.8-flash",
                preset=p_name,
                ok=True,
                latency_ms=19.4,
                supervisor_url=sup_url,
                async_send=False,
            )
            self.assertEqual([e["event"] for e in events], ["start", "finish"])
        finally:
            srv.shutdown()
            srv.server_close()

        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(repo_root / "runpod_antwar_worker.py"),
                    "--coaching",
                    "--mode",
                    "offline",
                    "--episodes",
                    "4",
                    "--hub-url",
                    "local",
                    "--trace-dir",
                    td,
                    "--once",
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            out_obj = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertEqual(out_obj["coaching_pairs_batch"], 4)


if __name__ == "__main__":
    unittest.main()
