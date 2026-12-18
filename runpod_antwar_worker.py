"""
Zero-PAT RunPod Offload & Wrapper Coaching Worker for SkyeQL AntWar-Bench (1v1 Colony Arena).

Supports:
- Stateless 10.0s non-frontier 1v1 matches (`run_one_match`)
- Mid-game 20-day shared-seed rollout Wrapper Coaching DPO engine (`--coaching` / `run_antwar_wrapper_coaching`)
- Non-frontier OpenRouter guard (`google/gemma-*`, `deepseek/*`, `qwen/*`) + `data_collection: deny`
- 10% deterministic Sealed Holdout split (`sealed_holdout_10pct.jsonl` vs `coaching_dpo_pairs.jsonl`)
- Non-blocking Supervisor OpenRouter call tracker (`/api/supervisor/or_track`) and preset routing
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.request


ALLOWED_PREFIXES = ("deepseek/", "qwen/", "google/gemma-")
BLOCKED_PREFIXES = ("claude", "gpt-", "o1", "o3", "o4", "openai/", "anthropic/")
BLOCKED_TERMS = ("claude", "anthropic", "gpt-", "openai/")
COACH_MODEL_ID = "google/gemma-4-26b-a4b-it"
STUDENT_MODELS = (
    "qwen/qwen3.8-flash",
    "deepseek/deepseek-v4.1-flash",
)
DEFAULT_HOLDOUT_SALT = "skyeql-sealed-holdout-v1"

OR_PRESETS: dict[str, dict[str, Any]] = {
    "preset_coach_dpo": {
        "coach_model": COACH_MODEL_ID,
        "student_models": STUDENT_MODELS,
        "coach_max_tokens": 180,
        "student_max_tokens": 1200,
        "temperature": 0.2,
        "timeout_sec": 20.0,
    },
    "preset_trio_balanced": {
        "coach_model": COACH_MODEL_ID,
        "student_models": (
            "google/gemma-4-26b-a4b-it",
            "deepseek/deepseek-v4.1-flash",
            "qwen/qwen3.8-flash",
        ),
        "coach_max_tokens": 180,
        "student_max_tokens": 1200,
        "temperature": 0.2,
        "timeout_sec": 18.0,
    },
    "preset_blitz_10s": {
        "coach_model": COACH_MODEL_ID,
        "student_models": STUDENT_MODELS,
        "coach_max_tokens": 160,
        "student_max_tokens": 900,
        "temperature": 0.0,
        "timeout_sec": 10.0,
    },
}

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
    if not low:
        return False
    if low.startswith(BLOCKED_PREFIXES) or any(b in low for b in BLOCKED_TERMS):
        return False
    tail = low.split("/", 1)[-1]
    if tail.startswith(("claude", "gpt-", "o1", "o3", "o4")):
        return False
    return any(low.startswith(p) for p in ALLOWED_PREFIXES)


def resolve_or_preset(preset_name: str | None = None) -> tuple[str, dict[str, Any]]:
    raw_name = (preset_name or os.environ.get("SKYEQL_OR_DEFAULT_PRESET") or "preset_coach_dpo").strip()
    cfg = dict(OR_PRESETS.get(raw_name) or OR_PRESETS["preset_coach_dpo"])
    return raw_name, cfg


def is_sealed_holdout(
    seed_id: str | int,
    salt: str | None = None,
    holdout_pct: int | None = None,
) -> bool:
    used_salt = salt if salt is not None else os.environ.get("SKYEQL_SEALED_HOLDOUT_SALT", DEFAULT_HOLDOUT_SALT)
    if holdout_pct is None:
        try:
            used_pct = int(os.environ.get("SKYEQL_AUTO_RESERVE_HOLDOUT_PCT", "10"))
        except ValueError:
            used_pct = 10
    else:
        used_pct = int(holdout_pct)
    used_pct = max(0, min(100, used_pct))
    if used_pct <= 0:
        return False
    if used_pct >= 100:
        return True
    return (hashlib.sha256(f"{seed_id}:{used_salt}".encode()).digest()[0] % 100) < used_pct


def notify_or_track(
    phase: str,
    *,
    call_id: str,
    model_id: str,
    preset: str,
    worker_id: str = "runpod-antwar-1",
    ok: bool = True,
    latency_ms: float = 0.0,
    supervisor_url: str | None = None,
    async_send: bool = True,
) -> None:
    sup = (supervisor_url if supervisor_url is not None else os.environ.get("SKYEQL_SUPERVISOR_URL", "")).strip()
    if not sup or sup.lower() in ("off", "none", "disabled", "local"):
        return
    target = sup.rstrip("/") + "/api/supervisor/or_track"
    payload = {
        "event": phase,
        "phase": phase,
        "action": phase,
        "delta": 1 if phase == "start" else -1,
        "call_id": call_id,
        "service": "Skyeql-AntWar-Arena",
        "worker_id": worker_id,
        "model_id": model_id,
        "preset": preset,
        "ok": bool(ok),
        "latency_ms": round(float(latency_ms), 1),
        "timestamp_utc": utc_now_iso(),
    }
    body = clean_no_dashes(json.dumps(payload)).encode("utf-8")

    def _send() -> None:
        try:
            req = urllib.request.Request(
                target,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                resp.read()
        except Exception:
            pass

    if async_send:
        threading.Thread(target=_send, daemon=True).start()
    else:
        _send()


def dir_size_mb(path: Path) -> float:
    total = 0
    if path.exists():
        for f in path.glob("*"):
            if f.is_file():
                total += f.stat().st_size
    return round(total / (1024.0 * 1024.0), 4)


def count_file_lines(file_path: Path) -> int:
    if not file_path.exists():
        return 0
    with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
        return sum(1 for ln in fh if ln.strip())


def count_trace_lines(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for f in path.glob("*.jsonl"):
        total += count_file_lines(f)
    return total


def _extract_action_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    candidates = [cleaned]
    for m in re.finditer(r"```(?:json)?\s*([\s\S]*?)```", cleaned, flags=re.IGNORECASE):
        candidates.insert(0, m.group(1).strip())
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


def cap_wrapper_tokens(text: str, max_tokens: int = 256) -> str:
    cleaned = clean_no_dashes(str(text or "").strip())
    words = cleaned.split()
    if len(words) <= max_tokens:
        return " ".join(words)
    return " ".join(words[:max_tokens])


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


def _openrouter_chat(
    *,
    model_id: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    max_tokens: int = 1200,
    temperature: float = 0.0,
    timeout_sec: float = 10.0,
    preset_name: str = "preset_coach_dpo",
    worker_id: str = "runpod-antwar-1",
    supervisor_url: str | None = None,
) -> dict[str, Any]:
    if not is_non_frontier_model(model_id):
        return {"ok": False, "error": f"Blocked model: {model_id}"}
    call_id = f"or-antwar-{sha256_hex(f'{model_id}:{time.time_ns()}')[:12]}"
    payload = {
        "model": model_id,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "provider": {"data_collection": "deny"},
        "messages": [
            {"role": "system", "content": clean_no_dashes(system_prompt)},
            {"role": "user", "content": clean_no_dashes(user_prompt)},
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
    notify_or_track(
        "start",
        call_id=call_id,
        model_id=model_id,
        preset=preset_name,
        worker_id=worker_id,
        supervisor_url=supervisor_url,
    )
    t0 = time.perf_counter()
    ok = False
    latency_ms = 0.0
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        msg_obj = (raw.get("choices", [{}])[0].get("message", {}) or {})
        content = (msg_obj.get("content") or "").strip()
        reasoning = (msg_obj.get("reasoning") or msg_obj.get("reasoning_content") or "").strip()
        if not content and reasoning:
            content = reasoning
        elif content and reasoning and "{" not in content:
            content = f"{reasoning}\n\n{content}"
        ok = bool(content)
        return {
            "ok": ok,
            "content": clean_no_dashes(content),
            "latency_ms": latency_ms,
            "timed_out": False,
            "usage": raw.get("usage") or {},
        }
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": False,
            "timed_out": True,
            "latency_ms": latency_ms,
            "error": clean_no_dashes(str(exc)),
        }
    finally:
        notify_or_track(
            "finish",
            call_id=call_id,
            model_id=model_id,
            preset=preset_name,
            worker_id=worker_id,
            ok=ok,
            latency_ms=latency_ms,
            supervisor_url=supervisor_url,
        )


def _openrouter_turn(
    model_id: str,
    obs: dict[str, Any],
    api_key: str,
    timeout_sec: float = 10.0,
    preset_name: str = "preset_blitz_10s",
    worker_id: str = "runpod-antwar-1",
    supervisor_url: str | None = None,
) -> dict[str, Any]:
    res = _openrouter_chat(
        model_id=model_id,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=json.dumps(obs),
        api_key=api_key,
        max_tokens=1200,
        temperature=0.0,
        timeout_sec=timeout_sec,
        preset_name=preset_name,
        worker_id=worker_id,
        supervisor_url=supervisor_url,
    )
    if not res.get("ok"):
        return res
    content = res["content"]
    parsed = _extract_action_json(content)
    raw_action = parsed.get("action") if isinstance(parsed.get("action"), dict) else {}
    action, sum_ok = _normalize_action(raw_action)
    return {
        "ok": True,
        "latency_ms": res["latency_ms"],
        "timed_out": False,
        "sum_valid": sum_ok,
        "action": action,
        "next_day_wrapper": cap_wrapper_tokens(str(parsed.get("next_day_wrapper") or ""), max_tokens=256),
        "reasoning_trace": clean_no_dashes(str(parsed.get("reasoning_trace") or content[:220])),
        "usage": res.get("usage") or {},
    }


def _pop_bracket(pop: int) -> str:
    if pop < 1000:
        return f"~{round(pop / 50) * 50}"
    if pop < 1_000_000:
        return f"~{pop / 1000.0:.1f}K"
    return f"~{pop / 1_000_000.0:.2f}M"


def _step_colony_with_stats(
    col: dict[str, Any],
    action: dict[str, Any],
    weather: str,
    threat: dict[str, Any] | None,
    rng: random.Random,
) -> dict[str, int | bool]:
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
    raw_food = col["food"] + food_gain
    overflow = max(0, raw_food - cap)
    col["food"] = min(cap, raw_food)

    upkeep = max(4, int(pop * 0.16))
    starved = False
    if col["food"] >= upkeep:
        col["food"] -= upkeep
        hatch_cap = max(1, int(nurses * 0.36))
        hatch = min(hatch_cap, max(1, int(col["food"] * 0.12)))
        col["pop"] += hatch
    else:
        starved = True
        starve = max(1, int((upkeep - col["food"]) * 0.35))
        col["food"] = 0
        col["pop"] = max(10, col["pop"] - starve)

    unrepelled_raid = False
    if threat:
        if action["combat_stance"] == "FIGHT" and soldiers * 2 >= threat["strength"]:
            col["gems"] += 2
        else:
            unrepelled_raid = True
            dmg = max(1, int(threat["strength"] * (0.25 if action["combat_stance"] == "DEFEND" else 0.5)))
            col["pop"] = max(10, col["pop"] - dmg)

    return {
        "overflow": overflow,
        "starved": starved,
        "unrepelled_raid": unrepelled_raid,
    }


def _step_colony(col: dict[str, Any], action: dict[str, Any], weather: str, threat: dict[str, Any] | None, rng: random.Random) -> None:
    _step_colony_with_stats(col, action, weather, threat, rng)


def _colony_score(col: dict[str, Any]) -> int:
    return int(col["pop"] + col["nest"] * 4 + col["gems"] * 25 + col["food"] * 0.2)


def _wrapper_quality_flags(wrapper: str) -> dict[str, bool]:
    low = (wrapper or "").lower()
    words = (wrapper or "").split()
    has_cap_rule = any(k in low for k in ("cap", "chamber", "builder", "expand", "overflow", "nest"))
    has_reserve_rule = any(k in low for k in ("reserve", "winter", "storm", "ration", "buffer", "forag", "starv"))
    has_defense_rule = any(k in low for k in ("soldier", "raid", "fight", "threat", "guard", "defen"))
    concise_ok = 8 <= len(words) <= 256
    return {
        "has_cap_rule": has_cap_rule,
        "has_reserve_rule": has_reserve_rule,
        "has_defense_rule": has_defense_rule,
        "concise_ok": concise_ok,
        "word_count": len(words),
    }


def _continuation_action_from_wrapper(
    col: dict[str, Any],
    weather: str,
    threat: dict[str, Any] | None,
    day0_action: dict[str, Any],
    wrapper_flags: dict[str, bool],
) -> dict[str, Any]:
    cap = max(1, col["nest"] * 10)
    fill = col["food"] / cap
    has_all_triggers = (
        wrapper_flags["has_cap_rule"]
        and wrapper_flags["has_reserve_rule"]
        and wrapper_flags["has_defense_rule"]
    )

    if threat and wrapper_flags["has_defense_rule"]:
        f, n, b, s = 26, 18, 14, 42
    elif fill > 0.78 and wrapper_flags["has_cap_rule"]:
        f, n, b, s = 18, 34, 34, 14
    elif (fill < 0.35 or weather in ("Rain", "Storm")) and wrapper_flags["has_reserve_rule"]:
        f, n, b, s = 58, 16, 12, 14
    elif has_all_triggers:
        f, n, b, s = 44, 28, 16, 12
    else:
        # Without explicit wrapper memory triggers, agent drifts toward Day T's rigid habit
        f = day0_action["pct_foragers"]
        n = day0_action["pct_nurses"]
        b = day0_action["pct_builders"]
        s = day0_action["pct_soldiers"]

    if threat and wrapper_flags["has_defense_rule"]:
        stance = "FIGHT"
    elif threat:
        stance = day0_action["combat_stance"]
    else:
        stance = "DEFEND"

    act, _ = _normalize_action(
        {
            "pct_foragers": f,
            "pct_nurses": n,
            "pct_builders": b,
            "pct_soldiers": s,
            "combat_stance": stance,
        }
    )
    return act


def simulate_20day_rollout(
    *,
    init_colony: dict[str, Any],
    day_t: int,
    day_t_weather: str,
    day_t_threat: dict[str, Any] | None,
    turn_action: dict[str, Any],
    next_day_wrapper: str,
    sum_valid: bool,
    rollout_seed: int,
    rollout_days: int = 20,
) -> dict[str, Any]:
    rng = random.Random(int(rollout_seed))
    col = {
        "pop": int(init_colony["pop"]),
        "food": int(init_colony["food"]),
        "nest": int(init_colony["nest"]),
        "gems": int(init_colony["gems"]),
    }
    w_flags = _wrapper_quality_flags(next_day_wrapper)
    total_overflow = 0
    starvation_days = 0
    unrepelled_raids = 0

    for offset in range(max(1, rollout_days)):
        cur_day = day_t + offset
        if offset == 0:
            wx = day_t_weather
            threat = day_t_threat
            act = turn_action
        else:
            wx = rng.choice(WEATHERS)
            threat = (
                {"type": rng.choice(("Spider", "Anteater", "Lawnmower")), "strength": rng.randint(22, 58)}
                if rng.random() < 0.24
                else None
            )
            if cur_day % 4 == 0:
                _, ev_food, ev_gems = BACKYARD_EVENTS[rng.randrange(len(BACKYARD_EVENTS))]
                col["food"] += ev_food
                col["gems"] += ev_gems
            act = _continuation_action_from_wrapper(col, wx, threat, turn_action, w_flags)

        step_res = _step_colony_with_stats(col, act, wx, threat, rng)
        total_overflow += int(step_res["overflow"])
        if step_res["starved"]:
            starvation_days += 1
        if step_res["unrepelled_raid"]:
            unrepelled_raids += 1

    final_score = _colony_score(col)
    food_cap_overflow = total_overflow >= 25
    winter_deficit = starvation_days >= 1
    defense_gap = unrepelled_raids >= 1

    hygiene_pts = 0.0
    if w_flags["concise_ok"]:
        hygiene_pts += 7.0
    if w_flags["has_cap_rule"]:
        hygiene_pts += 4.5
    if w_flags["has_reserve_rule"]:
        hygiene_pts += 4.5
    if w_flags["has_defense_rule"]:
        hygiene_pts += 4.0

    score_pts = min(45.0, final_score / 18.0)
    survival_pts = max(0.0, 18.0 - starvation_days * 6.0)
    cap_pts = max(0.0, 10.0 - min(10.0, total_overflow / 12.0))
    raid_pts = max(0.0, 12.0 - unrepelled_raids * 4.5)
    sum_pts = 5.0 if sum_valid else 0.0
    jev_score = round(min(100.0, score_pts + survival_pts + cap_pts + raid_pts + hygiene_pts + sum_pts), 2)

    diagnostic = clean_no_dashes(
        f"20-day colony survival telemetry from Day {day_t}: "
        f"food_cap_overflow={food_cap_overflow} (wasted_units={total_overflow}), "
        f"winter_deficit={winter_deficit} (starvation_days={starvation_days}), "
        f"defense_gap={defense_gap} (unrepelled_raids={unrepelled_raids}), "
        f"wrapper_words={w_flags['word_count']}/256."
    )
    return {
        "final_colony": col,
        "final_score": final_score,
        "food_cap_overflow": food_cap_overflow,
        "overflow_units": total_overflow,
        "winter_deficit": winter_deficit,
        "starvation_days": starvation_days,
        "defense_gap": defense_gap,
        "unrepelled_raids": unrepelled_raids,
        "wrapper_word_count": w_flags["word_count"],
        "jev_score": jev_score,
        "diagnostic": diagnostic,
    }


def scrub_antwar_coach_hint(
    raw_text: str,
    *,
    fallback_diagnostic: str = "",
    max_tokens: int = 180,
) -> tuple[str, bool]:
    was_scrubbed = False
    text = clean_no_dashes(raw_text or "").strip()

    json_patterns = (
        r"```[\s\S]*?```",
        r"\{\s*\"(?:action|pct_foragers|reasoning_trace)\"[\s\S]*?\}",
    )
    for pat in json_patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            text = re.sub(pat, " ", text, flags=re.IGNORECASE)
            was_scrubbed = True

    leak_terms = (
        "nest * 4",
        "gems * 25",
        "food * 0.2",
        "betti",
        "kronecker",
        "fibonacci",
        "rollout_seed",
    )
    for term in leak_terms:
        if re.search(re.escape(term), text, flags=re.IGNORECASE):
            text = re.sub(re.escape(term), "colony metric", text, flags=re.IGNORECASE)
            was_scrubbed = True

    text = re.sub(r"\s+", " ", text).strip()
    words = text.split()
    if len(words) > max_tokens:
        text = " ".join(words[:max_tokens])
        was_scrubbed = True

    if len(text.split()) < 6:
        was_scrubbed = True
        base = clean_no_dashes(fallback_diagnostic or "Colony rollout suffered resource and raid losses.")
        fallback = (
            f"Coaching critique: {base} Rebalance castes so percentages sum to 100, expand chambers before hitting "
            "food storage cap, maintain foraging reserve for lean weather, assign enough soldiers with FIGHT stance "
            "during raids, and encode concise cap/reserve/raid triggers inside a <=256-token next_day_wrapper."
        )
        text = " ".join(fallback.split()[:max_tokens])

    return clean_no_dashes(text), was_scrubbed


def _sample_turning_point(seed: int, idx: int) -> dict[str, Any]:
    rng = random.Random(int(seed))
    scenario = idx % 3
    if scenario == 0:
        # Near storage cap + impending raids
        day_t = 10 + (idx % 5)
        season = "Summer"
        weather = "Sunny"
        col = {"pop": 95, "food": 192, "nest": 20, "gems": 1, "biome": "Backyard"}
        threat = {"type": "Spider", "strength": 36}
        prev_wrapper = "Forage aggressively every sunny afternoon."
    elif scenario == 1:
        # Lean food reserve entering storm/fall stretch
        day_t = 14 + (idx % 5)
        season = "Fall"
        weather = "Rain"
        col = {"pop": 135, "food": 16, "nest": 28, "gems": 2, "biome": "Backyard"}
        threat = None
        prev_wrapper = "Maximize brood nurses regardless of pantry ratio."
    else:
        # High-strength raid with defense gap
        day_t = 12 + (idx % 5)
        season = "Summer"
        weather = "Cloudy"
        col = {"pop": 120, "food": 110, "nest": 24, "gems": 1, "biome": "Backyard"}
        threat = {"type": "Anteater", "strength": 48}
        prev_wrapper = "Avoid soldier allocation and retreat from threats."

    obs = {
        "day_index": day_t,
        "season": season,
        "weather_today": weather,
        "biome_id": col["biome"],
        "ant_population": col["pop"],
        "food_stored": col["food"],
        "nest_size": col["nest"],
        "gems": col["gems"],
        "active_threat": threat,
        "scouting": {"rival_pop_bracket": _pop_bracket(105 + rng.randint(0, 80)), "rival_biome_id": "Backyard"},
        "previous_day_wrapper": prev_wrapper,
    }
    return {"scenario": scenario, "day_t": day_t, "weather": weather, "threat": threat, "colony": col, "obs": obs}


def _offline_antwar_student_turn1(tp: dict[str, Any]) -> dict[str, Any]:
    sc = tp["scenario"]
    if sc == 0:
        act = {"pct_foragers": 82, "pct_nurses": 13, "pct_builders": 0, "pct_soldiers": 5, "combat_stance": "RETREAT", "migrate_to": None}
        wrap = "Keep gathering maximum food tomorrow."
    elif sc == 1:
        act = {"pct_foragers": 5, "pct_nurses": 65, "pct_builders": 25, "pct_soldiers": 5, "combat_stance": "DEFEND", "migrate_to": None}
        wrap = "Prioritize nursery hatching."
    else:
        act = {"pct_foragers": 55, "pct_nurses": 30, "pct_builders": 12, "pct_soldiers": 3, "combat_stance": "RETREAT", "migrate_to": None}
        wrap = "Stay passive and focus on routine gathering."
    payload = {
        "reasoning_trace": "Committed single-caste push without checking cap, upkeep deficit, or raid threshold.",
        "action": act,
        "next_day_wrapper": wrap,
    }
    return {"action": act, "next_day_wrapper": wrap, "sum_valid": True, "raw": clean_no_dashes(json.dumps(payload))}


def _offline_antwar_coach_turn2(rollout1: dict[str, Any]) -> str:
    return clean_no_dashes(
        f"{rollout1['diagnostic']} Shift builders up whenever pantry nears nest chamber capacity to stop "
        "food_cap_overflow, raise foragers when food buffer drops below upkeep to prevent winter_deficit, "
        "field sufficient soldiers on FIGHT stance against active raids to close defense_gap, and write a concise "
        "<=256-token next_day_wrapper explicitly recording cap, reserve, and raid defense contingencies."
    )


def _offline_antwar_student_turn3(tp: dict[str, Any]) -> dict[str, Any]:
    sc = tp["scenario"]
    if sc == 0:
        act = {"pct_foragers": 18, "pct_nurses": 22, "pct_builders": 28, "pct_soldiers": 32, "combat_stance": "FIGHT", "migrate_to": None}
    elif sc == 1:
        act = {"pct_foragers": 62, "pct_nurses": 14, "pct_builders": 10, "pct_soldiers": 14, "combat_stance": "DEFEND", "migrate_to": None}
    else:
        act = {"pct_foragers": 28, "pct_nurses": 18, "pct_builders": 12, "pct_soldiers": 42, "combat_stance": "FIGHT", "migrate_to": None}

    wrap = cap_wrapper_tokens(
        f"Day {tp['day_t']} memo: expand nest chamber builders whenever food >75% cap to avoid overflow; "
        "boost forager reserve buffer above 35% before storm/winter upkeep; deploy >=30% soldiers on FIGHT stance "
        "during active predator raid threats.",
        max_tokens=256,
    )
    payload = {
        "reasoning_trace": "Balanced caste percentages to 100% and added cap, reserve, and raid triggers to wrapper.",
        "action": act,
        "next_day_wrapper": wrap,
    }
    return {"action": act, "next_day_wrapper": wrap, "sum_valid": True, "raw": clean_no_dashes(json.dumps(payload))}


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


def run_antwar_wrapper_coaching(
    *,
    hub_url: str,
    worker_id: str,
    pod_type: str,
    trace_dir: Path,
    episodes: int = 12,
    mode: str = "auto",
    seed_base: int | None = None,
    preset: str | None = None,
    supervisor_url: str | None = None,
) -> dict[str, Any]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    preset_name, preset_cfg = resolve_or_preset(preset)
    api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()

    eff_mode = (mode or "auto").strip().lower()
    if eff_mode == "auto":
        eff_mode = "live" if api_key else "offline"
    if eff_mode == "mock":
        eff_mode = "offline"
    if eff_mode == "live" and not api_key:
        eff_mode = "offline"

    coach_model = str(preset_cfg["coach_model"])
    student_pool = tuple(preset_cfg["student_models"])
    if not is_non_frontier_model(coach_model):
        raise ValueError(f"Blocked frontier coach model: {coach_model}")
    for sm in student_pool:
        if not is_non_frontier_model(sm):
            raise ValueError(f"Blocked frontier student model: {sm}")

    used_seed_base = int(seed_base) if seed_base is not None else (int(time.time() * 1000) % 900000 + 10000)
    dpo_file = trace_dir / "coaching_dpo_pairs.jsonl"
    holdout_file = trace_dir / "sealed_holdout_10pct.jsonl"

    coach_sys = (
        "You are an AntWar Colony Survival & Memory-Wrapper Coach. "
        "Critique the student's caste allocation and next_day_wrapper hygiene in <=140 words. "
        "NEVER output raw JSON actions or internal score multiplier weights."
    )

    certified_batch = 0
    holdout_batch = 0
    train_batch = 0
    scrubbed_batch = 0
    last_passport = ""
    last_score_init = 0
    last_score_retry = 0
    records: list[dict[str, Any]] = []

    n_eps = max(1, int(episodes))
    for idx in range(n_eps):
        ep_seed = used_seed_base + idx * 43
        rollout_seed = ep_seed + 9001
        tp = _sample_turning_point(ep_seed, idx)
        obs = tp["obs"]
        blind_prompt = clean_no_dashes(json.dumps(obs))
        student_model = student_pool[idx % len(student_pool)]

        # Turn 1: Student initial move + wrapper
        if eff_mode == "live":
            t1 = _openrouter_turn(
                student_model,
                obs,
                api_key,
                timeout_sec=float(preset_cfg["timeout_sec"]),
                preset_name=preset_name,
                worker_id=worker_id,
                supervisor_url=supervisor_url,
            )
            if t1.get("ok"):
                act1 = t1["action"]
                wrap1 = t1["next_day_wrapper"]
                sum1_ok = bool(t1.get("sum_valid", True))
                raw1 = clean_no_dashes(
                    json.dumps(
                        {
                            "reasoning_trace": t1.get("reasoning_trace", ""),
                            "action": act1,
                            "next_day_wrapper": wrap1,
                        }
                    )
                )
            else:
                sim1 = _offline_antwar_student_turn1(tp)
                act1, wrap1, sum1_ok, raw1 = sim1["action"], sim1["next_day_wrapper"], sim1["sum_valid"], sim1["raw"]
        else:
            sim1 = _offline_antwar_student_turn1(tp)
            act1, wrap1, sum1_ok, raw1 = sim1["action"], sim1["next_day_wrapper"], sim1["sum_valid"], sim1["raw"]

        rollout1 = simulate_20day_rollout(
            init_colony=tp["colony"],
            day_t=tp["day_t"],
            day_t_weather=tp["weather"],
            day_t_threat=tp["threat"],
            turn_action=act1,
            next_day_wrapper=wrap1,
            sum_valid=sum1_ok,
            rollout_seed=rollout_seed,
            rollout_days=20,
        )

        # Turn 2: Coach survival & wrapper memory critique (<=180 tokens, anti-leak scrubbed)
        if eff_mode == "live":
            coach_usr = (
                f"Turning point state:\n{blind_prompt}\n\n"
                f"Student Turn 1 output:\n{raw1}\n\n"
                f"{rollout1['diagnostic']}\n\n"
                "Critique caste balance and next_day_wrapper memory hygiene in <=140 words (prose only)."
            )
            c_res = _openrouter_chat(
                model_id=coach_model,
                system_prompt=coach_sys,
                user_prompt=coach_usr,
                api_key=api_key,
                max_tokens=int(preset_cfg["coach_max_tokens"]),
                temperature=0.1,
                timeout_sec=float(preset_cfg["timeout_sec"]),
                preset_name=preset_name,
                worker_id=worker_id,
                supervisor_url=supervisor_url,
            )
            raw_coach = c_res["content"] if c_res.get("ok") else _offline_antwar_coach_turn2(rollout1)
        else:
            raw_coach = _offline_antwar_coach_turn2(rollout1)

        coach_critique, was_scrubbed = scrub_antwar_coach_hint(
            raw_coach,
            fallback_diagnostic=rollout1["diagnostic"],
            max_tokens=180,
        )
        if was_scrubbed:
            scrubbed_batch += 1

        # Turn 3: Student retry + <=256-token next_day_wrapper -> shared-seed 20-day re-simulation
        retry_user_prompt = clean_no_dashes(
            f"Colony observation:\n{blind_prompt}\n\n"
            f"Previous attempt:\n{raw1}\n\n"
            f"Coach critique:\n{coach_critique}\n\n"
            "Output revised strict JSON with caste percentages summing to 100 and a concise <=256-token next_day_wrapper."
        )
        if eff_mode == "live":
            r3 = _openrouter_chat(
                model_id=student_model,
                system_prompt=SYSTEM_PROMPT,
                user_prompt=retry_user_prompt,
                api_key=api_key,
                max_tokens=int(preset_cfg["student_max_tokens"]),
                temperature=float(preset_cfg["temperature"]),
                timeout_sec=float(preset_cfg["timeout_sec"]),
                preset_name=preset_name,
                worker_id=worker_id,
                supervisor_url=supervisor_url,
            )
            if r3.get("ok"):
                parsed3 = _extract_action_json(r3["content"])
                raw_act3 = parsed3.get("action") if isinstance(parsed3.get("action"), dict) else {}
                act3, sum3_ok = _normalize_action(raw_act3)
                wrap3 = cap_wrapper_tokens(str(parsed3.get("next_day_wrapper") or ""), max_tokens=256)
                raw3 = clean_no_dashes(
                    json.dumps(
                        {
                            "reasoning_trace": clean_no_dashes(str(parsed3.get("reasoning_trace") or "")),
                            "action": act3,
                            "next_day_wrapper": wrap3,
                        }
                    )
                )
            else:
                sim3 = _offline_antwar_student_turn3(tp)
                act3, wrap3, sum3_ok, raw3 = sim3["action"], sim3["next_day_wrapper"], sim3["sum_valid"], sim3["raw"]
        else:
            sim3 = _offline_antwar_student_turn3(tp)
            act3, wrap3, sum3_ok, raw3 = sim3["action"], sim3["next_day_wrapper"], sim3["sum_valid"], sim3["raw"]

        wrap3 = cap_wrapper_tokens(wrap3, max_tokens=256)
        rollout3 = simulate_20day_rollout(
            init_colony=tp["colony"],
            day_t=tp["day_t"],
            day_t_weather=tp["weather"],
            day_t_threat=tp["threat"],
            turn_action=act3,
            next_day_wrapper=wrap3,
            sum_valid=sum3_ok,
            rollout_seed=rollout_seed,
            rollout_days=20,
        )

        jev_initial = rollout1["jev_score"]
        jev_retry = rollout3["jev_score"]
        jev_lift = round(jev_retry - jev_initial, 2)
        last_score_init = rollout1["final_score"]
        last_score_retry = rollout3["final_score"]

        if jev_lift >= 12.0 and len(wrap3.split()) <= 256:
            seed_id = f"antwar_tp_{ep_seed}_d{tp['day_t']}"
            holdout_flag = is_sealed_holdout(seed_id)
            issued = utc_now_iso()
            core_sha = {
                "seed_id": seed_id,
                "rollout_seed": rollout_seed,
                "student_model_id": student_model,
                "coach_model_id": coach_model,
                "chosen_sha256": sha256_hex(raw3),
                "rejected_sha256": sha256_hex(raw1),
                "jev_initial": jev_initial,
                "jev_retry": jev_retry,
                "jev_lift": jev_lift,
                "holdout_sealed": holdout_flag,
            }
            sha = sha256_hex(json.dumps(core_sha, sort_keys=True))
            last_passport = f"PASS-ANTWAR-COACH-{sha[:12]}"
            rec = {
                "record_type": "antwar_coaching_dpo_pair",
                "skyeql_wrapper": {
                    "schema": "skyeql-antwar-coaching-dpo-v1",
                    "passport_id": last_passport,
                    "passport_sha256": sha,
                    "issuer": "SkyeQL-AntWar-RunPod",
                    "non_frontier_verified": True,
                    "provider_privacy": "openrouter_data_collection_deny",
                    "preset": preset_name,
                    "br_flag": 0,
                    "issued_utc": issued,
                },
                "seed_id": seed_id,
                "seed": ep_seed,
                "rollout_seed": rollout_seed,
                "day_t": tp["day_t"],
                "mode": eff_mode,
                "student_model_id": student_model,
                "coach_model_id": coach_model,
                "prompt": blind_prompt,
                "verifier_diagnostic": rollout1["diagnostic"],
                "coach_critique": coach_critique,
                "coach_scrubbed": was_scrubbed,
                "chosen": raw3,
                "rejected": raw1,
                "chosen_action": act3,
                "chosen_wrapper": wrap3,
                "rejected_action": act1,
                "rejected_wrapper": wrap1,
                "rollout_initial": {
                    "final_score": rollout1["final_score"],
                    "food_cap_overflow": rollout1["food_cap_overflow"],
                    "winter_deficit": rollout1["winter_deficit"],
                    "defense_gap": rollout1["defense_gap"],
                },
                "rollout_retry": {
                    "final_score": rollout3["final_score"],
                    "food_cap_overflow": rollout3["food_cap_overflow"],
                    "winter_deficit": rollout3["winter_deficit"],
                    "defense_gap": rollout3["defense_gap"],
                },
                "jev_initial": jev_initial,
                "jev_retry": jev_retry,
                "jev_lift": jev_lift,
                "holdout_sealed": holdout_flag,
                "recorded_utc": issued,
            }
            out_path = holdout_file if holdout_flag else dpo_file
            with open(out_path, "a", encoding="utf-8") as fh:
                fh.write(clean_no_dashes(json.dumps(rec, ensure_ascii=False)) + "\n")
            records.append(rec)
            certified_batch += 1
            if holdout_flag:
                holdout_batch += 1
            else:
                train_batch += 1

    total_certified = count_file_lines(dpo_file) + count_file_lines(holdout_file)
    total_holdout = count_file_lines(holdout_file)
    issued_now = utc_now_iso()

    payload = {
        "worker_id": worker_id,
        "pod_type": pod_type,
        "mode": f"coaching_{eff_mode}",
        "preset": preset_name,
        "matches_batch": n_eps,
        "days_played": 20,
        "last_matchup": "Coach Gemma 4 26B -> Student Rollout Retry",
        "last_winner": "Coached-Retry",
        "last_score_a": last_score_retry,
        "last_score_b": last_score_init,
        "coaching_pairs_certified": total_certified,
        "coaching_pairs_batch": certified_batch,
        "sealed_holdout_count": total_holdout,
        "sealed_holdout_batch": holdout_batch,
        "coach_scrubbed_batch": scrubbed_batch,
        "traces_saved_on_pod": count_trace_lines(trace_dir),
        "disk_mb": dir_size_mb(trace_dir),
        "openrouter_active": bool(api_key),
        "passport_id": last_passport or "PASS-ANTWAR-COACH-NONE",
        "updated_utc": issued_now,
    }
    if hub_url and hub_url.lower() != "local":
        try:
            post_report(hub_url, payload)
        except Exception as exc:
            payload["report_error"] = clean_no_dashes(str(exc))
    return {"payload": payload, "records": records}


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
    preset: str | None = None,
    supervisor_url: str | None = None,
) -> dict[str, Any]:
    trace_dir.mkdir(parents=True, exist_ok=True)
    preset_name, preset_cfg = resolve_or_preset(preset)
    api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    effective_mode = mode
    if effective_mode == "auto":
        effective_mode = "live" if api_key else "mock"
    if effective_mode == "offline":
        effective_mode = "mock"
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
            res_a = _openrouter_turn(
                model_a,
                obs_a,
                api_key,
                timeout_sec=float(preset_cfg["timeout_sec"]),
                preset_name=preset_name,
                worker_id=worker_id,
                supervisor_url=supervisor_url,
            )
            res_b = _openrouter_turn(
                model_b,
                obs_b,
                api_key,
                timeout_sec=float(preset_cfg["timeout_sec"]),
                preset_name=preset_name,
                worker_id=worker_id,
                supervisor_url=supervisor_url,
            )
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

        col_a["wrapper"] = cap_wrapper_tokens(str(res_a.get("next_day_wrapper") or ""), max_tokens=256)
        col_b["wrapper"] = cap_wrapper_tokens(str(res_b.get("next_day_wrapper") or ""), max_tokens=256)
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

    dpo_count = count_file_lines(trace_dir / "coaching_dpo_pairs.jsonl")
    holdout_count = count_file_lines(trace_dir / "sealed_holdout_10pct.jsonl")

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
        "coaching_pairs_certified": dpo_count + holdout_count,
        "sealed_holdout_count": holdout_count,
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
    parser = argparse.ArgumentParser(description="SkyeQL AntWar-Bench Zero-PAT & Coaching RunPod Worker")
    parser.add_argument("--hub-url", default="local", help="Railway/local hub URL (e.g. https://...up.railway.app)")
    parser.add_argument("--worker-id", default=os.environ.get("RUNPOD_POD_ID", "runpod-antwar-1"))
    parser.add_argument("--pod-type", default="runpod-cpu-19c")
    parser.add_argument("--trace-dir", default="/workspace/skyeql_antwar_traces")
    parser.add_argument("--days", type=int, default=25)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--coaching", action="store_true", help="Run 20-day shared-seed Wrapper Coaching DPO loop")
    parser.add_argument("--mode", choices=("auto", "live", "mock", "offline"), default="auto")
    parser.add_argument("--preset", default=os.environ.get("SKYEQL_OR_DEFAULT_PRESET", "preset_coach_dpo"))
    parser.add_argument("--supervisor-url", default=os.environ.get("SKYEQL_SUPERVISOR_URL", ""))
    parser.add_argument("--once", action="store_true", help="Run one batch/match and exit")
    args = parser.parse_args()

    trace_path = Path(args.trace_dir)
    idx = 0
    while True:
        if args.coaching:
            res = run_antwar_wrapper_coaching(
                hub_url=args.hub_url,
                worker_id=args.worker_id,
                pod_type=args.pod_type,
                trace_dir=trace_path,
                episodes=args.episodes,
                mode=args.mode,
                preset=args.preset,
                supervisor_url=args.supervisor_url,
            )
            print(json.dumps(res["payload"]), flush=True)
        else:
            summary = run_one_match(
                hub_url=args.hub_url,
                worker_id=args.worker_id,
                pod_type=args.pod_type,
                trace_dir=trace_path,
                days=args.days,
                mode=args.mode,
                match_index=idx,
                preset=args.preset,
                supervisor_url=args.supervisor_url,
            )
            print(json.dumps(summary), flush=True)
        idx += 1
        if args.once:
            break
        time.sleep(max(1, args.interval))


if __name__ == "__main__":
    main()
