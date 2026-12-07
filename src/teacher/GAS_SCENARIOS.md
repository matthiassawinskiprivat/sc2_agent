# Teacher gas mining scenarios (source of truth)

Prose in chat and even `ECONOMY.md` / `AGENTS.md` gets overwritten. **These named
scenarios + their pytest tests** are what must not regress. Future sessions:
read this file **before** changing gas quota, force-gas, sticky tags, or
speed-mining gas pull-off.

Repo rule summary: `AGENTS.md` → **Preserving behavior across chat sessions**.

When changing Teacher gas / mining:

1. Find the scenario(s) you touch below.
2. Update or add the linked test in the **same** change.
3. Do **not** add a latch (e.g. “trust assigned_harvesters”) that silently
   contradicts another row — resolve conflicts in **Conflict priority** first.

Related docs: [`ECONOMY.md`](ECONOMY.md), [`bo_phase.py`](bo_phase.py),
executor `_force_gas_saturation`, `SpeedMiningController._fill_gas`.

## Single authority (do not fork)

| Role | Owner | Rule |
|------|-------|------|
| **Quota number** | Planner / `bo_phase.enforce_roach_transition` → standing `MINE_GAS` → `bot._gas_worker_quota` | YAML alone must not fight phase lock |
| **Who recruits / trims / pulls off** | `TeacherExecutor._force_gas_saturation` when `bot._executor_owns_gas is True` | Speed-mining **must not** recruit or steal gas gathers in that mode |
| **Quota-0 cargo delivery** | Same hammer (`_pull_worker_off_gas`) | Speed-mining may also redirect; force-gas must not undo with stop→minerals on carriers |
| **Hard cap** | `min(quota, 3 × ready_extractors)` | Never >3 visible cycle workers per ready extractor |

Occupancy for recruit/trim = **visible gas cycle** = drones gathering from
extractor/geyser **or** carrying/returning vespene. Do **not** keep sticky
*ghost* tags (dead / reassigned) as occupied slots.

## Decision matrix

| ID | Situation | Expected behavior | Must **not** do | Regression test(s) |
|----|-----------|-------------------|-----------------|-------------------|
| G1 | Quota ≥1, ready extractor, **0** drones in gas cycle (even if SC2 `assigned_harvesters` is stale high) | Recruit up to cap onto gas | Treat stale assigned as full and leave income at 0 | `test_g1_refills_empty_gas_despite_stale_assigned` |
| G2 | Quota=3, **2** visible, sticky **ghost** tags, SC2 `assigned` ≤ visible | Recruit the **3rd** (ghosts alone must not block) | Freeze forever because sticky still lists a dead tag | `test_g2_recruits_third_despite_sticky_ghost_when_assigned_not_full` |
| G3 | Quota=3, **4** drones gathering on **one** extractor (ling speed or post-roach) | Trim to **3** (empty surplus → minerals); also trim per-extractor overfill under dual-gas quota | Leave 4 mining; reshuffle between geysers | `test_g3_trims_fourth_on_single_extractor`, `test_g3_trims_fourth_on_one_geyser_under_dual_quota` |
| G13 | Quota=3, **2** visible + SC2 `assigned=3` (drone inside **or** inflated) | Do **not** recruit — wait until assigned drops or a visible slot frees | Recruit a 3rd/4th into a full extractor → **persistent 4** on gas | `test_g13_does_not_recruit_when_assigned_already_three` |
| G4 | Quota=3, **3** on extractor + **1** returning with gas | Cycle count = 4 → trim one **empty** gatherer; do not recruit a 5th | Recruit a 4th/5th because the returner “freed a slot”; yank the returner to minerals | `test_g4_returner_does_not_free_recruit_slot` |
| G5 | Quota=0 (expand / Metabolic Boost bank ≥100 / bleed) + drone **carrying vespene** | SMART / return to **hatch** first; clear sticky | `stop` + mineral gather while holding gas (freezes beside mineral line) | `test_g5_quota_zero_returns_vespene_before_minerals` |
| G6 | Quota=0 + empty drones on gas | `stop` + gather minerals; clear sticky | Leave sticky gas workers on extractors | `test_g6_quota_zero_pulls_empty_drones_to_minerals` |
| G7 | `EXPAND` / pre-natural / `SATURATE` (no warren yet) | Planner gas_workers=**0**; phase lock enforces | Keep ling-rush gas during expand/saturate | `test_g7_expand_and_saturate_force_zero_gas` |
| G8 | Warren **started**, drones briefly &lt; `EXPAND_SATURATE_DRONES` (warren morph spent a drone) | `SATURATE` milestone **DONE**; primary → Roach ball; gas fill (**3** on opening) | Stay on `SATURATE` primary → drone flood + gas=0 / undersat | `test_g8_warren_started_exits_saturate_gas_fills` |
| G9 | `ROACH_BALL` / warren phase, opening extractor ready | Keep **≤3** gas; continuous Roach spends | Drop gas to 0 because minerals banked / surplus pull-off | `test_g9_roach_ball_keeps_three_gas` |
| G10 | Dual-gas quota (6) with **2** ready extractors, **7** on gas | Trim to **6**; do not bounce drones extractor↔extractor | Thrash geyser targets every frame | `test_g10_dual_gas_trims_surplus_no_reshuffle` |
| G11 | Worker gathering **minerals** while standing near extractor | Not counted on-gas; may be recruited onto gas | Footprint-only “on gas” that freezes need=0 | `test_g11_mineral_miners_near_extractor_not_on_gas` |
| G12 | Worker order_target is **geyser** tag (SC2) while gathering | Count as on-gas; do not stop/re-gather | Only match extractor tags → flat income | `test_g12_geyser_order_target_counts_as_on_gas` |
| G14 | Minerals **> 500** (or latched) after warren / Lair / army-tech; continuous Roach spends | Keep gas filled (`saturate_gas_workers`); **no** gas-bleed pull-off; unlock + build next extractor under phase max | Pull drones off gas because upgrade/compose cost is already banked; bleed at 500 gas while minerals sit >1k; cancel 2nd gas when minerals briefly dip | `test_g14_keeps_gas_when_minerals_high_and_vespene_banked`, `test_g14_no_gas_bleed_when_minerals_high`, `test_g14_mineral_bank_latch_keeps_second_extractor` |

## Conflict priority (highest wins)

1. **G5** — never interrupt vespene cargo with mineral gather (quota 0 or surplus trim of carriers).  
2. **G3 / G4 / G10** — never leave more cycle workers than `min(quota, 3×extractors)`. Prefer trim over recruit.  
3. **G7** — expand / mineral saturate → gas=0 (overrides “fill for Roaches” until warren started).  
4. **G14 / G8 / G9** — once warren started (incl. Lair / army-tech), keep gas filled; stranded minerals (>500) cancel gas-bleed (overrides “banked research gas → pull off”).  
5. **G13 / G3** — when anyone is visible on an extractor, recruit occupancy = `max(visible, assigned)` so we never create a 4th while a drone is inside.  
6. **G1 / G2** — refill when the cycle is empty (ignore stale assigned) or when assigned shows a real vacancy; sticky **ghosts** never count as occupied.  
7. **G11 / G12** — order_target / gathering semantics for “on gas”.

Classic false tradeoff: “never recruit a 4th while a drone is inside” vs “always fill to 3 when assigned is stale.”  
**Resolution (owner):** **never create a 4th** (G3/G13 wins). Brief undersat at 2 while `assigned=3` is acceptable; G1 still refills when **nobody** is visible. Sticky ghosts must not block (G2) when assigned already shows a free slot.

## Replay analyzer flags

| Flag | Scenario | Meaning |
|------|----------|---------|
| `gas_bleed_with_mineral_bank` | G14 | Post-warren: minerals ≥500 while gas drones empty/undersat for long enough |
| `dual_gas_stall` | G14 | Minerals ≥500 (2-base / Lair) stuck on **1** extractor — never took bank dual-gas |

Tool: [`tools/analyze_teacher_replay.py`](../../tools/analyze_teacher_replay.py). Proxies `gas_undersaturated` / `bank_minerals_starved` still fire for generic bank skew; prefer the G14-named flags when diagnosing pull-off / missing 2nd gas.

## How to change behavior safely

- Prefer **new scenario row + new test** over editing a shared heuristic several rows share.
- If two chat requests conflict (“always 3 after warren” vs “never overfill when inside”), resolve **here** first; do not encode both latches in code.
- `ECONOMY.md` / `AGENTS.md` should **link** here, not duplicate a competing gas paragraph.
- Gate before merging gas edits:  
  `pytest tests/test_teacher_gas_scenarios.py -q`
