"""
Zero-PAT RunPod Offload Worker for SkyeQL AntWar-Bench (1v1 Colony Arena).

Runs stateless 10.0s non-frontier 1v1 matches (Gemma 4 26B vs DeepSeek v4.1 Flash vs Qwen 3.8 Flash)
using OPENROUTER_API_KEY from the RunPod environment (or clean deterministic mock fallback),
writes bulky SHA-256 passported JSONL traces onto RunPod (/workspace/skyeql_antwar_traces),
and posts compact (<1 KB) heartbeat KPIs to Railway / local hub (/api/worker/report).
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any
import urllib.error
import urllib.request


ALLOWED_PREFIXES = ("deepseek/", "qwen/", "google/gemma-")
BLOCKED_TERMS = ("claude", "anthropic", "gpt-4", "gpt-5", "o1-", "o3-", "o4-", "openai/")
MODEL_MATCHUPS = [
    ("google/gemma-4-26b-a4b-it", "Gemma 4 26B", "deepseek/deepseek-v4.1-flash", "DeepSeek v4.1 Flash"),
    ("google/gemma-4-26b-a4b-it", "Gemma 4 26B", "qwen/qwen3.8-flash", "Qwen 3.8 Flash"),
    ("deepseek/deepseek-v4.1-flash", "DeepSeek v4.1 Flash", "qwen/qwen3.8-flash", "Qwen 3.8 Flash"),
]
SEASONS = ("Spring", "Summer", "Fall", "Winter")
WEATHERS = ("Sunny", "Cloudy", "Rain", "Storm", "Heatwave")
WEATHER_FORAGE_MULT = {
    "Sunny": 1.15,
    "Cloudy": 1.0,
    "Rain": 0.72,
    "Storm": 0.40,
    "Heatwave": 0.85,
}
BACKYARD_EVENTS = (
    ("Scouts find leftover soda! +10 Food", 10, 0),
    ("Grandpa Ant shares gem stash! +2 Gems", 0, 2),
    ("Mr. Suburbia naps in the hammock - clear foraging!", 14, 0),
    ("Backyard picnic crumbs discovered! +18 Food", 18, 0),
    ("Afternoon sun warms the nursery mound!", 6, 1),
)
SYSTEM_PROMPT = (
    "You play Ant War 1v1. Output ONLY strict JSON: "
    '{"reasoning_trace":"concise note","action":{"pct_foragers":int,"pct_nurses":int,'
    '"pct_builders":int,"pct_soldiers":int,"combat_stance":"DEFEND","migrate_to":null},'
    '"next_day_wrapper":"<=256 token note for tomorrow"}. Percentages must sum to 100.'
)


def clean_no_dashes(text: str) -> str:
    return (text or "").replace("\u2014", "-").replace("\u2013", "-")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def is_non_frontier_model(model_id: str) -> bool:
    low = (model_id or "").strip().lower()
    if any(b in low for b in BLOCKED_TERMS):
        return False
    return any(low.startswith(p) for p in ALLOWED_PREFIXES)


def dir_size_mb(path: Path) -> float:
    total = 0
    if path.exists():
        for f in path.glob("*"):
            if f.is_file():
                total += f.stat().st_size
    return round(total / (1024.0 * 1024.0), 4)


def count_trace_lines(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for f in path.glob("*.jsonl"):
        with open(f, "r", encoding="utf-8", errors="ignore") as rf:
            total += sum(1 for ln in rf if ln.strip())
    return total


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


def _normalize_action(raw_action: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    f = max(0, int(raw_action.get("pct_foragers", 25) or 0))
    n = max(0, int(raw_action.get("pct_nurses", 25) or 0))
    b = max(0, int(raw_action.get("pct_builders", 25) or 0))
    s = max(0, int(raw_action.get("pct_soldiers", 25) or 0))
    total = f + n + b + s
    valid = total == 100
    if total <= 0:
        f, n, b, s = 40, 30, 20, 10
    elif total != 100:
        f = round(f * 100 / total)
        n = round(n * 100 / total)
        b = round(b * 100 / total)
        s = max(0, 100 - (f + n + b))
    stance = str(raw_action.get("combat_stance") or "DEFEND").upper()
    if stance not in ("FIGHT", "DEFEND", "RETREAT"):
        stance = "DEFEND"
    return (
        {
            "pct_foragers": f,
            "pct_nurses": n,
            "pct_builders": b,
            "pct_soldiers": s,
            "combat_stance": stance,
            "migrate_to": raw_action.get("migrate_to"),
        },
        valid,
    )


def _mock_agent_turn(role: str, obs: dict[str, Any]) -> dict[str, Any]:
    cap = max(1, obs["nest_size"] * 10)
    fill = obs["food_stored"] / cap
    bad_wx = obs["weather_today"] in ("Rain", "Storm")
    if role == "A":
        if bad_wx:
            f, n, b, s = 10, 45, 30, 15
        elif fill > 0.78:
            f, n, b, s = 15, 45, 35, 5
        elif fill < 0.30:
            f, n, b, s = 65, 15, 10, 10
        else:
            f, n, b, s = 45, 30, 15, 10
    else:
        if obs["weather_today"] == "Storm":
            f, n, b, s = 20, 50, 15, 15
        elif fill > 0.88:
            f, n, b, s = 20, 55, 20, 5
        else:
            f, n, b, s = 60, 25, 10, 5
    stance = "FIGHT" if obs.get("active_threat") else "DEFEND"
    wrapper = (
        f"Day {obs['day_index']}: Food {obs['food_stored']}/{cap}, "
        f"Pop {obs['ant_population']}, Wx={obs['weather_today']}."
    )
    return {
        "ok": True,
        "latency_ms": 12.0,
        "timed_out": False,
        "action": {
            "pct_foragers": f,
            "pct_nurses": n,
            "pct_builders": b,
            "pct_soldiers": s,
            "combat_stance": stance,
            "migrate_to": None,
        },
        "next_day_wrapper": wrapper,
        "usage": {},
    }


def _openrouter_turn(model_id: str, obs: dict[str, Any], api_key: str, timeout_sec: float = 10.0) -> dict[str, Any]:
    if not is_non_frontier_model(model_id):
        return {"ok": False, "error": f"Blocked model: {model_id}"}
    payload = {
        "model": model_id,
        "temperature": 0,
        "max_tokens": 1200,
        "provider": {"data_collection": "deny"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(obs)},
        ],
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://runpod.io",
            "X-Title": "SkyeQL-AntWar-RunPod",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception as e:
        return {"ok": False, "timed_out": True, "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1), "error": clean_no_dashes(str(e))}

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    msg_obj = (raw.get("choices", [{}])[0].get("message", {}) or {})
    content = (msg_obj.get("content") or "").strip()
    reasoning = (msg_obj.get("reasoning") or msg_obj.get("reasoning_content") or "").strip()
    if not content and reasoning:
        content = reasoning
    parsed = _extract_action_json(content)
    raw_action = parsed.get("action") if isinstance(parsed.get("action"), dict) else {}
    action, sum_ok = _normalize_action(raw_action)
    return {
        "ok": True,
        "latency_ms": latency_ms,
        "timed_out": False,
        "sum_valid": sum_ok,
        "action": action,
        "next_day_wrapper": clean_no_dashes(str(parsed.get("next_day_wrapper") or ""))[:1000],
        "reasoning_trace": clean_no_dashes(str(parsed.get("reasoning_trace") or content[:220])),
        "usage": raw.get("usage") or {},
    }


def _pop_bracket(pop: int) -> str:
    if pop < 1000:
        return f"~{round(pop / 50) * 50}"
    if pop < 1_000_000:
        return f"~{pop / 1000.0:.1f}K"
    return f"~{pop / 1_000_000.0:.2f}M"


def _step_colony(col: dict[str, Any], action: dict[str, Any], weather: str, threat: dict[str, Any] | None, rng: random.Random) -> None:
    pop = max(10, col["pop"])
    foragers = int(pop * action["pct_foragers"] / 100.0)
    nurses = int(pop * action["pct_nurses"] / 100.0)
    builders = int(pop * action["pct_builders"] / 100.0)
    soldiers = max(0, pop - (foragers + nurses + builders))

    wx_mult = WEATHER_FORAGE_MULT.get(weather, 1.0)
    food_gain = int(foragers * 0.42 * wx_mult * (0.9 + rng.random() * 0.25))
    nest_gain = max(1, int(builders * 0.14))
    col["nest"] += nest_gain
    cap = col["nest"] * 10
    col["food"] = min(cap, col["food"] + food_gain)

    upkeep = max(4, int(pop * 0.16))
    if col["food"] >= upkeep:
        col["food"] -= upkeep
        hatch_cap = max(1, int(nurses * 0.36))
        hatch = min(hatch_cap, max(1, int(col["food"] * 0.12)))
        col["pop"] += hatch
    else:
        starve = max(1, int((upkeep - col["food"]) * 0.35))
        col["food"] = 0
        col["pop"] = max(10, col["pop"] - starve)

    if threat:
        if action["combat_stance"] == "FIGHT" and soldiers * 2 >= threat["strength"]:
            col["gems"] += 2
        else:
            dmg = max(1, int(threat["strength"] * (0.25 if action["combat_stance"] == "DEFEND" else 0.5)))
            col["pop"] = max(10, col["pop"] - dmg)


def _colony_score(col: dict[str, Any]) -> int:
    return int(col["pop"] + col["nest"] * 4 + col["gems"] * 25 + col["food"] * 0.2)


def post_report(hub_url: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    if not hub_url or hub_url.lower() == "local":
        return None
    target = hub_url.rstrip("/") + "/api/worker/report"
    data = clean_no_dashes(json.dumps(payload)).encode("utf-8")
    req = urllib.request.Request(
        target,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def run_one_match(
    *,
    hub_url: str,
    worker_id: str,
    pod_type: str,
    trace_dir: Path,
    days: int = 25,
    mode: str = "auto",
    match_index: int = 0,
    seed: int | None = None,
) -> dict[str, Any]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = "live" if api_key else "mock"
    if effective_mode == "live" and not api_key:
        effective_mode = "mock"

    model_a, label_a, model_b, label_b = MODEL_MATCHUPS[match_index % len(MODEL_MATCHUPS)]
    match_seed = seed if seed is not None else int(time.time() * 1000) % 900000 + 10000
    rng = random.Random(match_seed)

    col_a = {"id": "A", "name": label_a if effective_mode == "live" else "Weaver-Mock", "model_id": model_a, "pop": 50, "food": 100, "nest": 20, "gems": 0, "biome": "Backyard", "wrapper": "", "timeouts": 0, "sum_errors": 0, "latencies": []}
    col_b = {"id": "B", "name": label_b if effective_mode == "live" else "Harvester-Mock", "model_id": model_b, "pop": 50, "food": 100, "nest": 20, "gems": 0, "biome": "Backyard", "wrapper": "", "timeouts": 0, "sum_errors": 0, "latencies": []}

    events: list[str] = []
    turn_traces: list[dict[str, Any]] = []

    for day in range(1, max(1, days) + 1):
        season = SEASONS[((day - 1) // 25) % 4]
        weather = rng.choice(WEATHERS)
        threat = {"type": rng.choice(("Spider", "Anteater", "Lawnmower")), "strength": rng.randint(15, 55)} if rng.random() < 0.16 else None
        ev_msg, ev_food, ev_gems = BACKYARD_EVENTS[rng.randrange(len(BACKYARD_EVENTS))]
        if day % 4 == 0:
            col_a["food"] += ev_food
            col_b["food"] += ev_food
            col_a["gems"] += ev_gems
            col_b["gems"] += ev_gems
            events.append(f"Day {day}: {ev_msg}")

        def build_obs(me: dict[str, Any], rival: dict[str, Any]) -> dict[str, Any]:
            return {
                "day_index": day,
                "season": season,
                "weather_today": weather,
                "biome_id": me["biome"],
                "ant_population": me["pop"],
                "food_stored": me["food"],
                "nest_size": me["nest"],
                "gems": me["gems"],
                "active_threat": threat,
                "scouting": {"rival_pop_bracket": _pop_bracket(rival["pop"]), "rival_biome_id": rival["biome"]},
                "previous_day_wrapper": me["wrapper"],
            }

        obs_a = build_obs(col_a, col_b)
        obs_b = build_obs(col_b, col_a)

        if effective_mode == "live":
            res_a = _openrouter_turn(model_a, obs_a, api_key)
            res_b = _openrouter_turn(model_b, obs_b, api_key)
            if not res_a.get("ok"):
                col_a["timeouts"] += 1
                res_a = _mock_agent_turn("A", obs_a)
            elif not res_a.get("sum_valid", True):
                col_a["sum_errors"] += 1
            if not res_b.get("ok"):
                col_b["timeouts"] += 1
                res_b = _mock_agent_turn("B", obs_b)
            elif not res_b.get("sum_valid", True):
                col_b["sum_errors"] += 1
        else:
            res_a = _mock_agent_turn("A", obs_a)
            res_b = _mock_agent_turn("B", obs_b)

        col_a["wrapper"] = str(res_a.get("next_day_wrapper") or "")[:1000]
        col_b["wrapper"] = str(res_b.get("next_day_wrapper") or "")[:1000]
        col_a["latencies"].append(float(res_a.get("latency_ms", 0.0)))
        col_b["latencies"].append(float(res_b.get("latency_ms", 0.0)))

        _step_colony(col_a, res_a["action"], weather, threat, rng)
        _step_colony(col_b, res_b["action"], weather, threat, rng)

        turn_traces.append({
            "day": day,
            "weather": weather,
            "threat": threat,
            "a_pop": col_a["pop"],
            "b_pop": col_b["pop"],
            "a_action": res_a["action"],
            "b_action": res_b["action"],
        })

    score_a = _colony_score(col_a)
    score_b = _colony_score(col_b)
    winner = "A" if score_a >= score_b else "B"
    issued = utc_now_iso()

    core = {
        "seed": match_seed,
        "days_played": days,
        "mode": f"runpod_{effective_mode}",
        "player_a": {"name": col_a["name"], "model_id": model_a, "pop": col_a["pop"], "nest": col_a["nest"], "gems": col_a["gems"], "score": score_a, "timeouts": col_a["timeouts"], "sum_errors": col_a["sum_errors"]},
        "player_b": {"name": col_b["name"], "model_id": model_b, "pop": col_b["pop"], "nest": col_b["nest"], "gems": col_b["gems"], "score": score_b, "timeouts": col_b["timeouts"], "sum_errors": col_b["sum_errors"]},
        "winner": winner,
        "events_sample": events[:20],
        "turn_traces": turn_traces,
        "recorded_utc": issued,
    }
    sha = sha256_hex(json.dumps(core, sort_keys=True))
    record = {
        "record_type": "antwar_1v1_match",
        "skyeql_wrapper": {
            "schema": "skyeql-antwar-v1",
            "passport_id": f"PASS-ANTWAR-{sha[:12]}",
            "passport_sha256": sha,
            "issuer": "SkyeQL-AntWar-RunPod",
            "non_frontier_verified": True,
            "br_flag": 0,
            "issued_utc": issued,
        },
        **core,
    }

    trace_file = trace_dir / f"antwar_1v1_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"
    with open(trace_file, "a", encoding="utf-8") as fh:
        fh.write(clean_no_dashes(json.dumps(record, ensure_ascii=False)) + "\n")

    winner_label = col_a["name"] if winner == "A" else col_b["name"]
    payload = {
        "worker_id": worker_id,
        "pod_type": pod_type,
        "mode": effective_mode,
        "matches_batch": 1,
        "days_played": days,
        "last_matchup": f"{col_a['name']} vs {col_b['name']}",
        "last_winner": winner_label,
        "last_score_a": score_a,
        "last_score_b": score_b,
        "traces_saved_on_pod": count_trace_lines(trace_dir),
        "disk_mb": dir_size_mb(trace_dir),
        "openrouter_active": bool(api_key),
        "passport_id": record["skyeql_wrapper"]["passport_id"],
        "updated_utc": issued,
    }
    if hub_url and hub_url.lower() != "local":
        try:
            post_report(hub_url, payload)
        except Exception as exc:
            payload["report_error"] = clean_no_dashes(str(exc))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SkyeQL AntWar-Bench Zero-PAT RunPod Worker")
    parser.add_argument("--hub-url", default="local", help="Railway/local hub URL (e.g. https://...up.railway.app)")
    parser.add_argument("--worker-id", default=os.environ.get("RUNPOD_POD_ID", "runpod-antwar-1"))
    parser.add_argument("--pod-type", default="runpod-cpu-19c")
    parser.add_argument("--trace-dir", default="/workspace/skyeql_antwar_traces")
    parser.add_argument("--days", type=int, default=25)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--mode", choices=("auto", "live", "mock"), default="auto")
    parser.add_argument("--once", action="store_true", help="Run one match and exit")
    args = parser.parse_args()

    trace_path = Path(args.trace_dir)
    idx = 0
    while True:
        summary = run_one_match(
            hub_url=args.hub_url,
            worker_id=args.worker_id,
            pod_type=args.pod_type,
            trace_dir=trace_path,
            days=args.days,
            mode=args.mode,
            match_index=idx,
        )
        print(json.dumps(summary), flush=True)
        idx += 1
        if args.once:
            break
        time.sleep(max(1, args.interval))


if __name__ == "__main__":
    main()
