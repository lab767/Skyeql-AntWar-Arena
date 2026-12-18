"""
SkyeQL AntWar-Bench (1v1 Arena) Server (:9100)

Provides:
- Synchronized 1v1 Spectator Arena UI (`static/index.html`)
- Stateless 10.0s Non-Frontier OpenRouter Turn Proxy (`POST /api/antwar/llm_turn`)
- SHA-256 Passported Match Recording (`POST /api/antwar/commit_match`)
- JSONL Dataset Summary & Export (`GET /api/dataset/summary`, `GET /api/dataset/export`)
"""

from datetime import datetime, timezone
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATA_DIR = Path(os.environ.get("SKYEQL_ANTWAR_DATA_DIR", str(BASE_DIR / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)
MATCHES_FILE = DATA_DIR / "antwar_matches.jsonl"
WORKERS_FILE = DATA_DIR / "workers_state.json"

ALLOWED_PREFIXES = ("deepseek/", "qwen/", "google/gemma-")
BLOCKED_PREFIXES = ("claude", "gpt-", "o1", "o3", "o4", "openai/", "anthropic/")
BLOCKED_TERMS = ("claude", "anthropic", "gpt-", "openai/")
MODEL_PRESETS = [
    {"family": "Gemma 4 26B", "model_id": "google/gemma-4-26b-a4b-it"},
    {"family": "DeepSeek v4.1 Flash", "model_id": "deepseek/deepseek-v4.1-flash"},
    {"family": "Qwen 3.8 Flash", "model_id": "qwen/qwen3.8-flash"},
]

_WRITE_LOCK = threading.Lock()


def clean_no_dashes(text: str) -> str:
    return (text or "").replace("\u2014", "-").replace("\u2013", "-")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def is_non_frontier_model(model_id: str) -> bool:
    low = (model_id or "").strip().lower()
    if not low:
        return False
    if low.startswith(BLOCKED_PREFIXES) or any(b in low for b in BLOCKED_TERMS):
        return False
    tail = low.split("/", 1)[-1]
    if tail.startswith(("claude", "gpt-", "o1", "o3", "o4")):
        return False
    return any(low.startswith(p) for p in ALLOWED_PREFIXES)


def _extract_action_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    candidates = [cleaned]
    if "{" in cleaned and "}" in cleaned:
        a, b = cleaned.find("{"), cleaned.rfind("}")
        if b > a:
            candidates.insert(0, cleaned[a : b + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return {}


def run_openrouter_turn(
    *,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    timeout_ms: int = 10000,
    api_key: str | None = None,
) -> dict[str, Any]:
    if not is_non_frontier_model(model_id):
        return {"ok": False, "error": f"Blocked frontier or unapproved model: {model_id}"}
    key = (api_key or os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not key:
        return {"ok": False, "error": "OPENROUTER_API_KEY not configured on AntWar server."}

    timeout_sec = max(1.0, min(float(timeout_ms) / 1000.0, 10.0))
    payload = {
        "model": model_id,
        "temperature": 0,
        "max_tokens": 1200,
        "provider": {"data_collection": "deny"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://127.0.0.1:9100",
            "X-Title": "SkyeQL-AntWar-Arena",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as e:
        err = e.read().decode("utf-8", errors="replace")[:220]
        return {"ok": False, "error": clean_no_dashes(f"OpenRouter HTTP {e.code}: {err}")}
    except Exception as e:
        return {"ok": False, "error": clean_no_dashes(f"Turn timeout or transport error: {e}")}

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    msg_obj = raw.get("choices", [{}])[0].get("message", {}) or {}
    content = (msg_obj.get("content") or "").strip()
    reasoning = (msg_obj.get("reasoning") or msg_obj.get("reasoning_content") or "").strip()
    if not content and reasoning:
        content = reasoning
    parsed = _extract_action_json(content)
    action = parsed.get("action") if isinstance(parsed.get("action"), dict) else {}
    return {
        "ok": True,
        "model_id": model_id,
        "latency_ms": latency_ms,
        "reasoning_trace": clean_no_dashes(str(parsed.get("reasoning_trace") or content[:280])),
        "action": action,
        "next_day_wrapper": clean_no_dashes(str(parsed.get("next_day_wrapper") or ""))[:1000],
        "raw_content": clean_no_dashes(content),
        "usage": raw.get("usage") or {},
    }


def commit_match_passport(body: dict[str, Any]) -> dict[str, Any]:
    issued = utc_now_iso()
    core = {
        "seed": body.get("seed"),
        "days_played": body.get("days_played"),
        "mode": body.get("mode", "mock"),
        "player_a": body.get("player_a"),
        "player_b": body.get("player_b"),
        "winner": body.get("winner"),
        "events_sample": (body.get("events") or [])[:20],
        "recorded_utc": issued,
    }
    sha = sha256_hex(json.dumps(core, sort_keys=True))
    record = {
        "record_type": "antwar_1v1_match",
        "skyeql_wrapper": {
            "schema": "skyeql-antwar-v1",
            "passport_id": f"PASS-ANTWAR-{sha[:12]}",
            "passport_sha256": sha,
            "issuer": "SkyeQL-AntWar-Arena",
            "non_frontier_verified": True,
            "br_flag": 0,
            "issued_utc": issued,
        },
        **core,
    }
    line = clean_no_dashes(json.dumps(record, ensure_ascii=False))
    with _WRITE_LOCK:
        with open(MATCHES_FILE, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return {"ok": True, "record": record}


def count_recorded_matches() -> int:
    if not MATCHES_FILE.exists():
        return 0
    with open(MATCHES_FILE, "r", encoding="utf-8", errors="ignore") as fh:
        return sum(1 for ln in fh if ln.strip())


def _load_workers_raw() -> dict[str, Any]:
    if not WORKERS_FILE.exists():
        return {"workers": {}, "recent_feed": [], "win_counts": {}, "total_matches_offloaded": 0}
    try:
        data = json.loads(WORKERS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("workers", {})
            data.setdefault("recent_feed", [])
            data.setdefault("win_counts", {})
            data.setdefault("total_matches_offloaded", 0)
            return data
    except Exception:
        pass
    return {"workers": {}, "recent_feed": [], "win_counts": {}, "total_matches_offloaded": 0}


def record_worker_report(body: dict[str, Any]) -> dict[str, Any]:
    worker_id = clean_no_dashes(str(body.get("worker_id") or "runpod-antwar-1"))[:80]
    issued = clean_no_dashes(str(body.get("updated_utc") or utc_now_iso()))
    matches_batch = max(0, int(body.get("matches_batch", 1) or 0))
    last_winner = clean_no_dashes(str(body.get("last_winner") or ""))[:80]
    entry = {
        "worker_id": worker_id,
        "pod_type": clean_no_dashes(str(body.get("pod_type") or "runpod-cpu-19c"))[:48],
        "mode": clean_no_dashes(str(body.get("mode") or "mock"))[:24],
        "matches_batch": matches_batch,
        "days_played": int(body.get("days_played", 0) or 0),
        "last_matchup": clean_no_dashes(str(body.get("last_matchup") or ""))[:120],
        "last_winner": last_winner,
        "last_score_a": int(body.get("last_score_a", 0) or 0),
        "last_score_b": int(body.get("last_score_b", 0) or 0),
        "coaching_pairs_certified": int(body.get("coaching_pairs_certified", 0) or 0),
        "sealed_holdout_count": int(body.get("sealed_holdout_count", 0) or 0),
        "traces_saved_on_pod": int(body.get("traces_saved_on_pod", 0) or 0),
        "disk_mb": round(float(body.get("disk_mb", 0.0) or 0.0), 4),
        "openrouter_active": bool(body.get("openrouter_active", False)),
        "passport_id": clean_no_dashes(str(body.get("passport_id") or ""))[:40],
        "updated_utc": issued,
    }
    with _WRITE_LOCK:
        state = _load_workers_raw()
        prev = state["workers"].get(worker_id, {})
        entry["total_matches"] = int(prev.get("total_matches", 0)) + matches_batch
        state["workers"][worker_id] = entry
        state["total_matches_offloaded"] = int(state.get("total_matches_offloaded", 0)) + matches_batch
        if last_winner:
            wc = state["win_counts"]
            wc[last_winner] = int(wc.get(last_winner, 0)) + 1
        feed = list(state.get("recent_feed") or [])
        feed.insert(0, entry)
        state["recent_feed"] = feed[:15]
        WORKERS_FILE.write_text(clean_no_dashes(json.dumps(state, ensure_ascii=False, indent=2)), encoding="utf-8")
        workers_online = len(state["workers"])
    return {"ok": True, "workers_online": workers_online, "worker": entry}


def get_workers_state() -> dict[str, Any]:
    with _WRITE_LOCK:
        state = _load_workers_raw()
    workers = list((state.get("workers") or {}).values())
    total_traces = sum(int(w.get("traces_saved_on_pod", 0) or 0) for w in workers)
    total_disk = round(sum(float(w.get("disk_mb", 0.0) or 0.0) for w in workers), 4)
    return {
        "ok": True,
        "active_workers": workers,
        "workers_online": len(workers),
        "total_matches_offloaded": int(state.get("total_matches_offloaded", 0) or 0),
        "total_traces_on_pods": total_traces,
        "total_disk_mb": total_disk,
        "win_counts": state.get("win_counts") or {},
        "recent_feed": (state.get("recent_feed") or [])[:15],
        "updated_at": utc_now_iso(),
    }


class AntWarHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_bytes(self, status: int, content_type: str, data: bytes, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: Any) -> None:
        raw = clean_no_dashes(json.dumps(payload, ensure_ascii=False)).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(max(0, min(length, 524_288)))
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8", errors="replace"))

    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = clean_no_dashes((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html.encode("utf-8"))
            return
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"ok": True, "service": "Skyeql-AntWar-Arena"})
            return
        if path == "/api/antwar/config":
            self._send_json(
                HTTPStatus.OK,
                {
                    "has_api_key": bool((os.environ.get("OPENROUTER_API_KEY") or "").strip()),
                    "models": MODEL_PRESETS,
                    "matches_recorded": count_recorded_matches(),
                    "timeout_ms": 10000,
                },
            )
            return
        if path == "/api/dataset/summary":
            raw = MATCHES_FILE.read_bytes() if MATCHES_FILE.exists() else b""
            self._send_json(
                HTTPStatus.OK,
                {
                    "service": "Skyeql-AntWar-Arena",
                    "schema_version": "skyeql-antwar-v1",
                    "record_count": count_recorded_matches(),
                    "bytes_approx": len(raw),
                    "updated_at": utc_now_iso(),
                },
            )
            return
        if path == "/api/dataset/export":
            raw = MATCHES_FILE.read_bytes() if MATCHES_FILE.exists() else b""
            self._send_bytes(
                HTTPStatus.OK,
                "application/x-ndjson; charset=utf-8",
                raw,
                extra_headers={"Content-Disposition": 'attachment; filename="skyeql_antwar_1v1_dataset.jsonl"'},
            )
            return
        if path == "/download/runpod_antwar_worker.py":
            worker_path = BASE_DIR / "runpod_antwar_worker.py"
            if not worker_path.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Worker script missing"})
                return
            raw = clean_no_dashes(worker_path.read_text(encoding="utf-8")).encode("utf-8")
            self._send_bytes(
                HTTPStatus.OK,
                "text/x-python; charset=utf-8",
                raw,
                extra_headers={"Content-Disposition": 'attachment; filename="runpod_antwar_worker.py"'},
            )
            return
        if path == "/api/workers/state":
            self._send_json(HTTPStatus.OK, get_workers_state())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown route"})

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        body = self._read_json()
        if path == "/api/antwar/llm_turn":
            res = run_openrouter_turn(
                model_id=str(body.get("model_id", "")),
                system_prompt=str(body.get("system_prompt", "")),
                user_prompt=str(body.get("user_prompt", "")),
                timeout_ms=int(body.get("timeout_ms", 10000)),
            )
            self._send_json(HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST, res)
            return
        if path == "/api/antwar/commit_match":
            res = commit_match_passport(body)
            self._send_json(HTTPStatus.OK, res)
            return
        if path == "/api/worker/report":
            res = record_worker_report(body)
            self._send_json(HTTPStatus.OK, res)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown POST route"})


def main() -> None:
    port = int(os.environ.get("PORT", "9100"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), AntWarHandler)
    print(f"Skyeql-AntWar-Arena listening on http://127.0.0.1:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
