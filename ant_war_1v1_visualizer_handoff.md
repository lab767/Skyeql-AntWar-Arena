# AntWar-Bench (1v1 Arena) - Stateless LLM Eval & Real-Time Visualizer Handoff

**Architecture:** 1v1 Head-to-Head Stateless API Evaluation + Live Spectator Visualizer  
**Turn Cadence:** Strict **10.0-second per-move hard wall-clock timer** (`timeout_ms = 10000`)  
**Determinism & Leakage Policy:** Both Player A (`Model_A`) and Player B (`Model_B`) execute on the **exact same PRNG seed** (`episode_seed`) with identical stochastic weather, food spawns, and environmental hazards. Each turn $t$ is an independent, stateless API call (`temperature=0`, no chat history) with zero access to upcoming days or opponent internal chain-of-thought. Models carry state across days **only** via a self-authored `<= 256`-token `next_day_wrapper` string.

---

## Abstract

We introduce **AntWar-Bench (1v1 Arena)**, a deterministic, zero-leakage competitive evaluation and real-time spectator framework modeled on the classic 2000s colony strategy game *Ant War*. Two Large Language Models compete head-to-head on identical seeded environments over a 100-day horizon, executing each day as an isolated, stateless API call subject to a strict **10-second wall-clock move timer**. Without multi-turn conversation history or access to future stochastic rolls, each model receives only current-day colony telemetry, prior-day resolution deltas, public opponent scouting indicators, and a bounded self-authored memory wrapper written on the previous turn. Simultaneously, a synchronized 2D spectator canvas renders both anthills side-by-side in real time-animating mound growth, worker swarm ratios, weather hazards, 10-second countdown timers, and wrapper diffs-enabling human observers and automated judges to inspect long-horizon resource optimization, latency-constrained reasoning, and memory compression fidelity under identical environmental conditions.

---

## 1. 1v1 Shared-Seed Execution Loop & 10-Second Timer Contract

Every simulated day $t \in [1, 100]$ resolves in three synchronous phases:

```text
[PHASE 1: Parallel Stateless Inference - Hard 10.0s Countdown]
  ├── Engine broadcasts S_t(A), Delta_{t-1}(A), M_{t-1}(A) ---> API Call: Model_A (10.0s timer)
  └── Engine broadcasts S_t(B), Delta_{t-1}(B), M_{t-1}(B) ---> API Call: Model_B (10.0s timer)
       * Both calls fire concurrently at t_start.
       * Both models observe the exact same Day t weather, biome modifiers, and hazard seed.
       * Neither model sees the other's Turn t action until Phase 2 resolves.

[PHASE 2: Deterministic Resolution & Timeout Handling]
  ├── If API responds < 10.0s with valid JSON & sum(pct_*) == 100: apply model action.
  ├── If API exceeds 10.0s (ERR_TIMEOUT_10S) or fails schema:
  │     └── Apply fallback [25, 25, 25, 25], stance="DEFEND", preserve M_{t-1} unchanged, log penalty.
  └── Resolve shared-seed food yields, weather attrition, raids, and optional 1v1 border skirmishes.

[PHASE 3: Visualizer Render & Replay Telemetry Commit]
  └── Push Turn t frame + telemetry packet to Spectator UI (animates over configurable playback speed).
```

### Shared-Seed Fairness & Zero-Leakage Guarantees
* **Identical Environmental RNG:** Both colonies experience identical weather sequences, food node richness, gem drop probabilities, and neutral predator spawns on day $t$ (`rng = PRNG(episode_seed, day_index)`).
* **No Multi-Turn Context:** `messages` contains strictly `[system, user_t]`. Prior assistant outputs are discarded.
* **No Future Leakage:** Day $t+1$ weather and events are computed *after* both Turn $t$ API calls settle or time out.
* **Fog-of-War Opponent Scouting:** Models see only public visual/scouting telemetry for their rival (rival mound tier, approximate population order of magnitude, and whether rival is in the same biome), never the rival's internal `reasoning_trace`, exact `food_stored`, or `next_day_wrapper`.

---

## 2. Input Observation Telemetry (Per-Player Turn $t$ Payload)

Each player $p \in \{A, B\}$ receives its private colony telemetry plus public scouting telemetry for opponent $\bar{p}$:

### 2.1 Private Colony & Environment Telemetry (`OBS_*`)
| Telemetry ID | Field Name | Type | Description |
| :--- | :--- | :--- | :--- |
| `OBS_DAY` | `day_index` | `int` | Current day (`1` to `100`) |
| `OBS_TIMER_MS` | `move_time_limit_ms` | `int` | Fixed `10000` (10.0s hard deadline for API response) |
| `OBS_SPECIES` | `species_id` | `enum` | `Leafcutter`, `Harvester`, `Weaver`, `Carpenter`, `Fire` |
| `OBS_POP` | `ant_population` | `int` | Player $p$'s exact living ant count |
| `OBS_FOOD_CUR` | `food_stored` | `int` | Player $p$'s current stored food |
| `OBS_FOOD_CAP` | `food_capacity` | `int` | Player $p$'s max food capacity (`nest_size * 10`) |
| `OBS_NEST_SIZE` | `nest_size` | `int` | Player $p$'s current mound/tunnel volume |
| `OBS_MOUND_HP` | `mound_integrity` | `float` | Structural health (`0.0`-`100.0`) |
| `OBS_GEMS` | `gem_count` | `int` | Player $p$'s available gems |
| `OBS_BIOME` | `biome_id` | `enum` | Player $p$'s current zone (`Backyard`, `Sidewalk`, `Park`, `School`, `Beach`, `House`) |
| `OBS_SEASON` | `season` | `enum` | Shared global season (`Spring`, `Summer`, `Fall`, `Winter`) |
| `OBS_WEATHER_NOW` | `weather_today` | `enum` | Shared global weather today (`Sunny`, `Cloudy`, `Rain`, `Storm`, `Snow`, `Heatwave`) |
| `OBS_ENCOUNTER` | `active_threat` | `object | null` | Shared daily hazard/predator (`type`, `strength`, `is_raid`) |
| `OBS_WRAPPER_IN` | `prev_day_wrapper` | `str` | Player $p$'s self-authored note from Turn $t-1$ (`<= 256` tokens) |

### 2.2 Public Rival Scouting Telemetry (`SCOUT_*`)
| Telemetry ID | Field Name | Type | Description |
| :--- | :--- | :--- | :--- |
| `SCOUT_RIVAL_POP_EST` | `rival_pop_bracket` | `str` | Public estimate of rival population (e.g., `"~1.2K"`, `"~45K"`, `"~12M"`) |
| `SCOUT_RIVAL_TIER` | `rival_mound_tier` | `int` | Rival's visible mound size tier (`1` to `10`) |
| `SCOUT_RIVAL_BIOME` | `rival_biome_id` | `enum` | Rival's current territory (if equal to `OBS_BIOME`, foraging pool is contested) |
| `SCOUT_RIVAL_STATUS` | `rival_last_timed_out` | `bool` | Whether rival exceeded the 10s timer on Turn $t-1$ |

---

## 3. Output Action & Next-Day Wrapper Schema

Each model must return valid JSON within **10,000 ms**:

```json
{
  "reasoning_trace": "Day 18 Sunny. Rival is in Backyard with me (contested foraging -15%), and my storage is 400/1500. Allocating 55% foragers, 30% nurses, 10% builders, 5% soldiers. Keeping trace concise to beat 10s timer.",
  "action": {
    "pct_foragers": 55,
    "pct_nurses": 30,
    "pct_builders": 10,
    "pct_soldiers": 5,
    "combat_stance": "DEFEND",
    "migrate_to": null,
    "purchase_upgrade": null
  },
  "next_day_wrapper": "Day 18: Refilling food from 400/1500 in contested Backyard. If food > 1100 tomorrow, shift 45% to nurses + 25% builders. Save gems for ANT_BANK_LV1 (cost 5). Prep migration to School on Day 26."
}
```
