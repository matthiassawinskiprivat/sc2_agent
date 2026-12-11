# Teacher gas mining scenarios (source of truth)

Prose in chat and even `ECONOMY.md` / `AGENTS.md` gets overwritten. **These named
scenarios + their pytest tests** are what must not regress. Future sessions:
read this file **before** changing gas quota, force-gas, sticky tags, or
speed-mining gas pull-off.

Repo rule summary: `AGENTS.md` → **Preserving behavior across chat sessions**.
Economy layering (race / strategy): [`ECONOMY.md`](ECONOMY.md) → **How to read**.

When changing Teacher gas / mining:

1. Find the **layer** (all-race / Zerg general / strategy) and the scenario row.
2. Update or add the linked test in the **same** change.
3. Do **not** add a latch that silently contradicts another row — resolve
   conflicts in that layer’s **Conflict priority** first.
4. Do **not** promote a Roach-transition rule into “all Zerg” or “all races”
   without moving it explicitly.

Related: [`ECONOMY.md`](ECONOMY.md), [`bo_phase.py`](bo_phase.py),
executor `_force_gas_saturation`, `SpeedMiningController._fill_gas`.

---

## How to read (layers)

| Layer | Scope | Rows |
|-------|--------|------|
| **All races** | Worker gas cycle mechanics any race Teacher can reuse | **G1–G6**, **G10–G13**, **G19** |
| **Zerg general** | Extractor / drone semantics shared by all Zerg strategies | Authority table; link to ECONOMY Layer 1 gas-hunger vs Hatch |
| **`ling_rush`** | Main opening | Speed / Metabolic Boost pull-off notes — not Roach fill-all-gas |
| **Roach transitions** | `roach_transition` / `roach_contain` only | **G7–G9**, **G14–G15** |
| **`bane_transition` / `roach_timing`** | Own sections when filled | Do not inherit G7–G15 by silence |
| **Terran / Protoss** | Stubs | Refinery / Assimilator later |

---

## Single authority (Zerg executor today)

| Role | Owner | Rule |
|------|-------|------|
| **Quota number** | Planner / phase enforce → standing `MINE_GAS` → `bot._gas_worker_quota` | YAML alone must not fight phase lock on transition BOs |
| **Who recruits / trims / pulls off** | `TeacherExecutor._force_gas_saturation` when `bot._executor_owns_gas is True` | Speed-mining **must not** recruit or steal gas gathers in that mode |
| **Quota-0 cargo delivery** | Same hammer (`_pull_worker_off_gas`) | Speed-mining may also redirect; force-gas must not undo with stop→minerals on carriers |
| **Hard cap** | `min(quota, 3 × ready_extractors)` | Never >3 visible cycle workers per ready extractor |

Occupancy for recruit/trim = **visible gas cycle** = workers gathering from
extractor/geyser **or** carrying/returning vespene. Do **not** keep sticky
*ghost* tags (dead / reassigned) as occupied slots.

---

## Layer — All races / shared occupancy (G1–G6, G10–G13)

These are about **not breaking gas income**, independent of Zerg Roach BO.

| ID | Situation | Expected behavior | Must **not** do | Regression test(s) |
|----|-----------|-------------------|-----------------|-------------------|
| G1 | Quota ≥1, ready gas building, **0** workers in gas cycle (even if SC2 `assigned_harvesters` is stale high) | Recruit up to cap onto gas | Treat stale assigned as full and leave income at 0 | `test_g1_refills_empty_gas_despite_stale_assigned` |
| G2 | Quota=3, **2** visible, sticky **ghost** tags, SC2 `assigned` ≤ visible | Recruit the **3rd** (ghosts alone must not block) | Freeze forever because sticky still lists a dead tag | `test_g2_recruits_third_despite_sticky_ghost_when_assigned_not_full` |
| G3 | Quota=3, **4** workers gathering on **one** gas building | Trim to **3** (empty surplus → minerals); also trim per-building overfill under dual-gas quota | Leave 4 mining; reshuffle between geysers every frame | `test_g3_trims_fourth_on_single_extractor`, `test_g3_trims_fourth_on_one_geyser_under_dual_quota` |
| G13 | Quota=3, **2** visible + SC2 `assigned=3` (worker inside **or** inflated) | Do **not** recruit — wait until assigned drops or a visible slot frees | Recruit a 3rd/4th into a full building → **persistent 4** on gas | `test_g13_does_not_recruit_when_assigned_already_three` |
| G4 | Quota=3, **3** on gas + **1** returning with gas | Cycle count = 4 → trim one **empty** gatherer; do not recruit a 5th | Recruit because the returner “freed a slot”; yank the returner to minerals | `test_g4_returner_does_not_free_recruit_slot` |
| G5 | Quota=0 + worker **carrying** gas | Return cargo to townhall first; clear sticky | `stop` + mineral gather while holding gas | `test_g5_quota_zero_returns_vespene_before_minerals` |
| G6 | Quota=0 + empty workers on gas | `stop` + gather minerals; clear sticky | Leave sticky gas workers on extractors | `test_g6_quota_zero_pulls_empty_drones_to_minerals` |
| G19 | Ready drones **&lt; 10** (militia wipe / critical eco), any phase incl. post-warren | Planner `gas_workers=**0**` (and no new extractor); survivors mine **minerals** only until drones recover. Above 10, still reserve ≥6 mineral seats | Fill every extractor seat with the last 3–4 drones so minerals stay ~0 forever | `test_g19_critical_drones_force_zero_gas_even_after_warren` |
| G10 | Dual-gas quota (6) with **2** ready buildings, **7** on gas | Trim to **6**; do not bounce workers building↔building | Thrash geyser targets every frame | `test_g10_dual_gas_trims_surplus_no_reshuffle` |
| G11 | Worker gathering **minerals** while standing near gas building | Not counted on-gas; may be recruited onto gas | Footprint-only “on gas” that freezes need=0 | `test_g11_mineral_miners_near_extractor_not_on_gas` |
| G12 | Worker order_target is **geyser** tag (SC2) while gathering | Count as on-gas; do not stop/re-gather | Only match extractor tags → flat income | `test_g12_geyser_order_target_counts_as_on_gas` |

### Conflict priority — occupancy (highest wins)

1. **G5** — never interrupt gas cargo with mineral gather.  
2. **G3 / G4 / G10** — never leave more cycle workers than `min(quota, 3×buildings)`. Prefer trim over recruit.  
3. **G13 / G3** — when anyone is visible on a building, recruit occupancy = `max(visible, assigned)` so we never create a 4th while a worker is inside.  
4. **G1 / G2** — refill when the cycle is empty (ignore stale assigned) or when assigned shows a real vacancy; sticky **ghosts** never count as occupied.  
5. **G11 / G12** — order_target / gathering semantics for “on gas”.

Classic false tradeoff: “never recruit a 4th while a worker is inside” vs “always fill to 3 when assigned is stale.”  
**Resolution:** **never create a 4th** (G3/G13 wins). Brief undersat at 2 while `assigned=3` is acceptable; G1 still refills when **nobody** is visible.

---

## Layer — Zerg general

- Extractor = Zerg gas building; drones = workers in the rows above.
- **Quota 0** must clear drones (**G5/G6**).
- **Critical drone wipe** (**G19**): gas stays 0 until ≥10 drones — beats
  post-warren fill (**G8/G14**) so minerals recover after L53 militia.
- **Structure spend** (next Hatch vs next extractor): follow [`ECONOMY.md`](ECONOMY.md)
  Layer 1 (gas hunger vs E3/E4 income crisis) — **not** “always dual gas before
  every Hatch” as Zerg-wide law.

---

## Layer — Strategy: `ling_rush` (main opening)

| Topic | Contract |
|-------|----------|
| Role | Default opening — minerals-first ling timing |
| Gas | May take gas for Metabolic Boost / speed then clear; cargo return is **G5**. While on pure `ling_rush`, do **not** apply Roach-transition “fill every extractor after warren” (**G14**). |
| Hydra AA | Bank-gated path may open dual gas for Hydras — see [`ARMY.md`](ARMY.md); add named G-rows if occupancy bugs appear |

---

## Layer — Strategy: Roach transitions (`roach_transition` / `roach_contain`)

Midgame **transitions** from `ling_rush` (not the default opening). Phase lock:
[`ECONOMY.md`](ECONOMY.md) → expand → saturate → warren. Quota enforce:
`bo_phase.enforce_roach_transition`.

| ID | Situation | Expected behavior | Must **not** do | Regression test(s) |
|----|-----------|-------------------|-----------------|-------------------|
| G7 | `EXPAND` / pre-natural / `SATURATE` (no warren yet) | Planner `gas_workers=**0**`; phase lock enforces | Keep ling-rush gas during expand/saturate | `test_g7_expand_and_saturate_force_zero_gas` |
| G8 | Warren **started**, drones briefly &lt; `EXPAND_SATURATE_DRONES` | `SATURATE` **DONE**; primary → Roach ball; gas fill (**3** on opening); executor must **not** re-block Lair on the drone dip | Stay on `SATURATE` → drone flood + gas=0; chat-block Lair forever while warren is up | `test_g8_warren_started_exits_saturate_gas_fills`, `test_executor_allows_lair_when_warren_started_even_under_drone_cap` |
| G9 | `ROACH_BALL` / warren phase, opening extractor ready | Keep **≤3** gas; continuous Roach spends | Drop gas to 0 because minerals banked | `test_g9_roach_ball_keeps_three_gas` |
| G14 | Minerals **> 500** (or latched) **after warren** on this transition; continuous Roach / upgrade spends | Keep **ready** extractors filled; **no** gas-bleed pull-off; unlock + build next extractor under **phase** max, including while drones are still filling seats and while Lair is waiting on gas — unless ECONOMY **E3/E4** says Hatch wins this frame, or the supply gap still needs Overlords | Pull off gas because research is banked; bleed at 500 gas while minerals &gt;1k; cancel 2nd gas on brief mineral dip; treat G14 as blocking **all** bank Hatches forever; let an extra extractor replace a needed Overlord while supply is blocked | `test_g14_keeps_gas_when_minerals_high_and_vespene_banked`, `test_g14_no_gas_bleed_when_minerals_high`, `test_g14_mineral_bank_latch_keeps_second_extractor`, `test_needed_overlords_keep_macro_over_extra_extractor` |
| G15 | 3+ **ready** extractors after warren / Lair (multi-base / contain) | Fill **3 × ready_ext**; phase max scales toward **2 extractors / base** after Lair + bank | Cap seats at 6 while a 3rd+ extractor sits empty | `test_g15_saturate_gas_fills_all_ready_extractors`, `test_g15_phase_max_scales_extractors_with_bases` |

### Conflict priority — Roach transitions (after occupancy)

1. Occupancy priority (G5 / G3 / …) always wins.  
2. **G19** — critical drone count → gas=0 (beats G8/G14 fill).  
3. **G7** — expand / mineral saturate → gas=0 until warren started.  
4. **ECONOMY E3/E4** — income crisis → Hatch over next extractor (does not empty ready extractors).  
5. **G14 / G15 / G8 / G9** — after warren, keep gas filled; stranded minerals cancel bleed and unlock more geysers when **not** in E3/E4 Hatch-first / G19.  

---

## Layer — Strategy stubs

### `bane_transition`

Do **not** inherit Roach G7–G15. Phase authority: `bane_transition_phase` /
`bane_gas_workers` / `enforce_bane_transition`.

| ID | Layer | Situation | Expected | Must **not** | Test |
|----|-------|-----------|----------|--------------|------|
| G16 | `bane_transition` | Expand / nest (EXPAND then PRE_NEST) | Keep **3** gas drones on the opening extractor (nest 50 gas + Lair bank); **natural before nest** | Pause gas to 0 until 20 drones; dual gas before Hooks; nest-first while 1-base floats 300m | `test_bane_gas_trio_through_expand`, `test_bane_phase_expand_before_nest` |
| G17 | `bane_transition` | Lair / Hooks researching | Fill ready seats on the **single** geyser; no second extractor | Open dual gas before Hooks; bleed the bank into Banelings without threat | `test_bane_single_gas_until_hooks`, `test_bane_no_gas_bleed_before_hooks` |
| G18 | `bane_transition` | Hooks finished (ARMY) | Unlock **second** geyser + **+3** drones; fill both trios | Stay on one geyser after Hooks while minerals bank | `test_bane_second_gas_after_hooks` |

Combat owns pre-Hooks Baneling morph (**L40**): leave gas for Lair → Hooks
unless an attack is incoming.

### `roach_timing` (future main)

YAML exists; not default matrix. Add G-rows + phase contract when it becomes a
main strategy — **do not** copy transition G14 by default.

### Terran / Protoss (future)

Add Refinery / Assimilator occupancy under **All races** or a race layer; keep
BO-specific fill rules under that race’s strategies.

---

## Replay analyzer flags

| Flag | Scenario | Meaning |
|------|----------|---------|
| `gas_bleed_with_mineral_bank` | G14 (Roach transition) | Post-warren: minerals ≥500 while gas drones empty/undersat for long enough |
| `dual_gas_stall` | G14 (Roach transition) | Minerals ≥500 (2-base / Lair) stuck on **1** extractor — never took bank dual-gas |

Tool: [`tools/analyze_teacher_replay.py`](../../tools/analyze_teacher_replay.py).

## How to change behavior safely

- Prefer **new scenario row + new test** in the correct **layer**.
- If two chat requests conflict, resolve **here** (and ECONOMY layer map) first.
- `ECONOMY.md` / `AGENTS.md` should **link** here, not duplicate a competing gas paragraph.
- Gate: `pytest tests/test_teacher_gas_scenarios.py -q`
