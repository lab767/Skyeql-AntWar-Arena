# AntWar-Bench (1v1 Arena) Asset Bundle

## Included Files
1. `index.html` - Single-file, zero-dependency HTML/JS/Canvas 1v1 Spectator Arena featuring:
   - Synchronized split-screen 2D colony canvases (dynamic 10-tier dirt mounds, underground food/nursery chambers, animated worker swarms, weather particles, and threat alerts).
   - Dual live 10.0-second move countdown timers (`AbortController` hard timeout at `10,000 ms`).
   - Built-in deterministic mock agents (`Weaver` vs. `Harvester`) on shared PRNG seeds, plus a **Live API Config** modal for connecting any OpenAI-compatible endpoint (`temperature=0`, zero multi-turn history, self-authored `<= 256`-token `next_day_wrapper`).
2. `ant_war_1v1_visualizer_handoff.md` - Complete technical handoff, telemetry dictionary (`OBS_*`, `SCOUT_*`, `LOG_*`, `ACT_*`, `ERR_*`), zero-leakage isolation contract, and evaluation metrics.

## Quick Start
Open `index.html` directly in any modern browser and click **Start Match** (or configure live model endpoints via **Live API Config**).
