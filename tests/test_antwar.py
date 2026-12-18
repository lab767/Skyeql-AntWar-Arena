import json
from pathlib import Path
import tempfile
import unittest

import app as antwar_app
import runpod_antwar_worker


class AntWarArenaTests(unittest.TestCase):
    def test_non_frontier_guard_blocks_claude_and_allows_open_weights(self) -> None:
        self.assertFalse(antwar_app.is_non_frontier_model("anthropic/claude-opus-4"))
        self.assertFalse(antwar_app.is_non_frontier_model("openai/gpt-5"))
        self.assertTrue(antwar_app.is_non_frontier_model("google/gemma-4-26b-a4b-it"))
        self.assertTrue(antwar_app.is_non_frontier_model("deepseek/deepseek-v4.1-flash"))
        self.assertTrue(antwar_app.is_non_frontier_model("qwen/qwen3.8-flash"))

    def test_commit_match_stamps_sha256_passport(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_file = antwar_app.MATCHES_FILE
            antwar_app.MATCHES_FILE = Path(td) / "antwar_matches.jsonl"
            try:
                res = antwar_app.commit_match_passport(
                    {
                        "seed": 42019,
                        "days_played": 25,
                        "mode": "live_gemma_vs_deepseek",
                        "player_a": {"name": "Gemma 4", "pop": 18200, "nest": 420},
                        "player_b": {"name": "DeepSeek v4.1", "pop": 12400, "nest": 360},
                        "winner": "A",
                        "events": ["Scouts find leftover soda! +10 Food"],
                    }
                )
                self.assertTrue(res["ok"])
                wr = res["record"]["skyeql_wrapper"]
                self.assertTrue(wr["passport_id"].startswith("PASS-ANTWAR-"))
                self.assertEqual(len(wr["passport_sha256"]), 64)
                self.assertEqual(antwar_app.count_recorded_matches(), 1)
            finally:
                antwar_app.MATCHES_FILE = orig_file

    def test_runpod_worker_mock_match_writes_passported_trace_and_compact_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_dir = Path(td) / "traces"
            report = runpod_antwar_worker.run_one_match(
                hub_url="local",
                worker_id="runpod-test-1",
                pod_type="runpod-cpu-19c",
                trace_dir=trace_dir,
                days=8,
                mode="mock",
                seed=77711,
            )
            self.assertEqual(report["worker_id"], "runpod-test-1")
            self.assertEqual(report["mode"], "mock")
            self.assertEqual(report["traces_saved_on_pod"], 1)
            self.assertTrue(report["passport_id"].startswith("PASS-ANTWAR-"))
            self.assertLess(len(json.dumps(report).encode("utf-8")), 1024)

            jsonl_files = list(trace_dir.glob("antwar_1v1_*.jsonl"))
            self.assertEqual(len(jsonl_files), 1)
            rec = json.loads(jsonl_files[0].read_text(encoding="utf-8").strip())
            self.assertEqual(rec["skyeql_wrapper"]["schema"], "skyeql-antwar-v1")
            self.assertEqual(rec["skyeql_wrapper"]["br_flag"], 0)
            self.assertEqual(len(rec["turn_traces"]), 8)

    def test_worker_report_persists_and_updates_state(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            orig_workers = antwar_app.WORKERS_FILE
            antwar_app.WORKERS_FILE = Path(td) / "workers_state.json"
            try:
                out = antwar_app.record_worker_report(
                    {
                        "worker_id": "runpod-antwar-1",
                        "pod_type": "runpod-cpu-19c",
                        "mode": "live",
                        "matches_batch": 2,
                        "days_played": 25,
                        "last_matchup": "Gemma 4 26B vs DeepSeek v4.1 Flash",
                        "last_winner": "Gemma 4 26B",
                        "last_score_a": 920,
                        "last_score_b": 810,
                        "traces_saved_on_pod": 4,
                        "disk_mb": 0.125,
                        "openrouter_active": True,
                        "passport_id": "PASS-ANTWAR-123456789abc",
                    }
                )
                self.assertTrue(out["ok"])
                self.assertEqual(out["workers_online"], 1)
                state = antwar_app.get_workers_state()
                self.assertEqual(state["total_matches_offloaded"], 2)
                self.assertEqual(state["total_traces_on_pods"], 4)
                self.assertEqual(state["win_counts"]["Gemma 4 26B"], 1)
                self.assertEqual(len(state["recent_feed"]), 1)
            finally:
                antwar_app.WORKERS_FILE = orig_workers


if __name__ == "__main__":
    unittest.main()
