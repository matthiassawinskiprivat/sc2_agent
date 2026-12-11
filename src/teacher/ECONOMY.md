# Teacher economy planner — invariants

Shared rules for goal-conditioned economy (Primary + Lookahead + Eco/Defense).
Strategies declare a **milestone pipeline**; [`economy_planner.py`](economy_planner.py)
owns gas workers and larva spend (drone vs army vs tech).

**Gas mining occupancy / trim / pull-off / cargo return:** do **not** invent rules
from chat — follow [`GAS_SCENARIOS.md`](GAS_SCENARIOS.md) and
`tests/test_teacher_gas_scenarios.py`. Repo summary: [`AGENTS.md`](../../AGENTS.md)
→ **Teacher bot — invariants vs strategy contracts**.

---

## How to read this file (do not flatten)

Rules are layered. **A lower layer must not silently override a higher one**
without an explicit conflict note in that section.

| Layer | Scope | Examples |
|-------|--------|----------|
| **1. All races** | Future Terran / Protoss teachers share these ideas | Income vs production bases; do not starve the BO’s gas/mineral mix |
| **2. Race — Zerg** | Current Teacher is Zerg-only | Hatcheries / larva, Queens, Overlords, extractors, long-distance mining **E1–E4** |
| **3. Strategy** | One YAML / pipeline | **`ling_rush`** = current **main opening**; Roach / Bane YAMLs = **midgame transitions** (or future mains) |

**Strategy roles (Zerg today):**

| Strategy | Role | Notes |
|----------|------|--------|
| `ling_rush` | **Main opening** (default matrix start) | Ling timing / run-by / FE flood; may switch midgame |
| `roach_transition` | Midgame **transition** from `ling_rush` | Expand → saturate → warren → Roach ball |
| `roach_contain` | Midgame **transition** (Protoss-leaning) | Same early phase lock; then 3rd + mass Roaches |
| `bane_transition` | Midgame **transition** (Terran-leaning) | Baneling path — own contract |
| `roach_timing` | **Future main** (YAML exists; not default matrix) | Treat as its own strategy section when fleshed out — do **not** copy transition prose blindly |

Terran / Protoss sections below are **stubs** so later teachers do not dump race-specific rules into “general”.

---

## Layer 1 — All races (general)

1. **Primary owns the income mix.** Worker split (minerals vs gas) tracks the
   **active** primary milestone’s remaining cost — not a fixed “always dual gas”
   or “always minerals only” law.
2. **Lookahead uses slack — never jumps the queue.** Only the *immediate* next
   milestone. Started buildings count as progress (race-specific morph rules
   may refine this).
3. **No idle slack / spend the bank.** If production capacity and resources
   exist, prefer tech, workers, or army — never sit on a stranded bank while
   under-saturated. **Floating both minerals and gas** (e.g. 2k+/1k+ for
   minutes) is a top-priority failure — not only one-sided skew. Post-Lair
   ``MINERAL_SATURATE`` soft-completes when both banks are stranded so Glial /
   Roaches unlock (`mineral_saturate_soft_done`); analyzer flag
   `floating_bank`. **While waiting on gas for Lair / upgrades:** still spend
   excess minerals on army (leave the tech’s mineral cost reserved). **If larva
   can spend** (supply left), army beats ordinary ``EXPAND_BANK`` (**E5/E7**) —
   do not let ``expand_map`` / bank Hatch starve TRAIN. **If larva is empty**
   and minerals float → next Hatch for more inject seats (**E5**).
4. **Only primary + one lookahead** (V1).
5. **Gas hunger vs new base (structure spend).** When choosing the next
   **building** spend:
   - Keep **existing** gas buildings **filled** whenever the BO wants gas
     workers &gt; 0 (never pull off into a bleed while minerals are stranded —
     details in [`GAS_SCENARIOS.md`](GAS_SCENARIOS.md)).
   - If **income is in crisis** (long-distance mining required, or a base’s
     local minerals are fading — Zerg **E3 / E4**): prefer a **new base**
     (Hatch / CC / Nexus) over opening another gas building.
   - Else if the **active BO is gas-hungry** (upcoming units/upgrades need
     vespene and the gas bank / geyser count is short): prefer the **next
     gas building** under the strategy’s cap.
   - Else if minerals are stranded and army/workers are healthy: prefer
     another **base** for production (Zerg **E1** / bank expand).
6. **Do not** encode Roach-warren timing, SCVs, or Chrono as “all-race” law.

---

## Layer 2 — Race: Zerg (current Teacher)

### Planner principles (Zerg)

1. **Primary owns the income mix** for the active milestone. Strategy sections
   below may force **gas=0** on specific steps (e.g. Hatch-only expand).
2. **Lookahead** = immediate next milestone only. **Started** Hatch / Warren /
   Lair count as progress. **Research is different:** an upgrade stays primary
   until it **finishes**; while `PENDING`, spend larva on army (not the next
   upgrade PRIMARY) so back-to-back warren upgrades do not pile a 1k+ bank.
   **``MINERAL_SATURATE`` must not block tech forever:** once Lair is in and
   minerals/gas both float (≥800/≥200), soft-complete saturate so Glial becomes
   PRIMARY — drones catch up on slack. Regression:
   `test_mineral_saturate_soft_done_unlocks_glial_when_dual_bank_floats`.
3. **Overlords are dynamic** ([`supply.py`](supply.py)): queue enough so
   `supply_left + pending·8` covers the next dump; never “one pending OL then wait”.
   **Stop at the 200 supply cap** — once `supply_cap + pending_OL·8 ≥ 200`,
   train **zero** more Overlords (they no longer raise the cap). Regression:
   `tests/test_teacher_supply.py` (`test_no_overlords_when_supply_cap_at_200`,
   `test_overlords_clamp_to_cap_headroom`).
   When the supply gap asks for Overlords, that train keeps the macro slot.
   Extra extractors, affordable research, and bank expands must not replace it
   while supply is too tight for the next army dump. Regression:
   `test_needed_overlords_keep_macro_over_extra_extractor`.
4. **Eco vs defense:**
   - `drone_cap = 16 * bases + 3 * ready_extractors` (strategy caps may clamp lower)
   - `army_floor` is strategy-defined (Roach transitions often `max(6, 2 * bases)`)
   - Under cap, drone production must not be disabled by tech `after`/`when` alone
   - Below army floor: alternate drone/army (unless primary affordable or threat)
   - At/above floor and under cap: drones first
   - `under_threat`: **army only**
   - Under `DRONE` preference: **one Queen per townhall** before more drones
   - `larva == 0`: keep YAML expand/build macros (no fake TRAIN)
5. **Never place buildings on mineral or gas paths.** Pool / nest / warren /
   evo (any hatch-local tech) must not sit between Hatch↔minerals or Hatch↔geyser.
   Executor: `blocks_base_worker_paths` + `perimeter_building_anchor`.
   Regression: `tests/test_teacher_pool_placement.py`,
   `tests/test_build_placement_retries.py`.

### Late-game expand / long-distance mining (Zerg general — E1–E4)

Applies across Zerg strategies unless a strategy section explicitly overrides.

**Terms (read before the table):**

| Short form | Meaning |
|------------|---------|
| **Long-distance mining** | Drones gather from mineral patches **not** on their Hatchery’s local mineral line (another base or farther map patches). Temporary bridge — **not** the steady-state plan. |
| **Local mineral line** | Mineral fields within ~15 game units of a **ready** (finished) Hatchery / Lair / Hive. A still-building Hatch does **not** open a local line. Normal mining: **2 drones per field**. |
| **Oversaturated** | More mineral drones on a Hatch’s local line than `2 × local fields`. |
| **`EXPAND_BANK`** | Planner preference: spend a healthy mineral bank on the **next Hatchery** instead of more army (when strategy allows). |
| **Bank expand** | Extra bases after the planned BO because minerals are stranded / production needs another Hatch. |
| **Replacement expand** (**E4**) | Any local field **&lt; ~100** (or empty line) → that Hatch is due for a **new** Hatch elsewhere. |
| **Gas-hungry** | Active BO still needs substantial vespene (e.g. Roach army + Glial/Burrow/Claws) and geyser count / gas bank is short — see Layer 1 conflict. |

Three bases is **not** a cap. Surplus drones from oversaturated Hatcheries always
do **long-distance mining**; when that mining is needed, **expand is high
priority** among structure spends (Layer 1). Resolve conflicts here + Layer 1
before changing `_should_bank_expand` / `mining_controller` /
`_allow_long_distance_mining`.

| ID | Situation | Expected behavior | Must **not** do | Regression test(s) |
|----|-----------|-------------------|-----------------|-------------------|
| E1 | Strategy allows bank expand; drones at cap; army ≥ floor; minerals **≥ 500**; free expo slot; already at **3+** Hatch; **larva cannot spend** (empty or supply-blocked) | Keep **`EXPAND_BANK`** — next Hatch (4th, 5th, …). No townhall ceiling. **Yields to army** while larva + supply can buy Roaches/Lings (**E5/E7**) | Stop expanding after a planned 3rd; sit on a mineral bank; steal the macro slot from army while larva idles | `test_bank_expand_continues_past_three_hatch`, `test_e7_floating_bank_with_larva_prefers_army_over_expand` |
| E2 | Local line **oversaturated**, or cannot seat all mineral drones at 2/field | Surplus drones → **long-distance mining**. Keep **2/field** local (seat cap = patches×2, not a flat 16). **Two-phase assign:** fill every local patch to 2 first; distant enters the pool **only after** that (or local line empty) — never because minerals &lt; 300 alone. Seat pressure **ignores building drones**. Prefer the distant line **closest to any Hatch** (shortest haul). LD drones use **plain gather** (no speed-mine boost). Never soft-overfill; never park under-saturated drones on the Hatch. **Unfinished Hatch ≠ local seats** — while a new expo is morphing, keep mining the ready main (resource efficiency); do not walk drones to the building natural to wait. Debug without SC2: `python tools/debug_mining_assign.py` | Stack 3+ per field; park drones on the Hatch while the main still has open 2/field seats; send LD while main has open seats; open LD solely because minerals &lt; 300; send gas pull-off to a far empty expo while a nearer line has seats; pick LD by drone proximity instead of base proximity; speed-boost LD drones across the map; assign drones to a still-building expo while the main has open 2/field seats | `test_oversat_drones_always_long_distance`, `test_speed_mining_partial_line_caps_at_two_per_patch_and_long_distance`, `test_speed_mining_single_patch_base_does_not_stack_ten`, `test_speed_mining_gas_pulloff_stays_on_main_when_seats_open`, `test_long_distance_workers_use_plain_gather_not_speed_boost`, `test_long_distance_prefers_minerals_closest_to_any_base`, `test_long_distance_reclaimed_when_local_seats_reopen`, `test_one_base_underfilled_does_not_park_drones_at_hatch`, `test_unfinished_natural_does_not_steal_drones_while_main_underfilled`, `tools/debug_mining_assign.py` |
| E3 | Long-distance mining **in use** or **required** | **Expand** high priority (`EXPAND_BANK` / expand PRIMARY) ahead of army slack / non-critical tech. Long-distance mining is a **bridge** | Treat long-distance mining as steady-state; ignore free expo slots | `test_long_distance_makes_expand_top_priority` |
| E4 | Any local field **&lt; ~100** (or line empty / SC2 “Mineral field depleted”) | **Replacement expand** — same urgency as E3. Surplus may long-distance mine (E2); Hatch is the fix. **Beats** drone-cap / ``MINERAL_SATURATE`` / contain 3rd-pre-ARMY_TECH holds — income crisis outranks the Roach-ball gate | Wait for full mine-out / bank &lt; 300; live on long-distance mining only; stay on 2-base after a patch depletes because drones &lt; cap or Lair/20 Roaches unfinished | `test_low_mineral_field_triggers_expand_replace`, `test_e4_expand_beats_mineral_saturate_and_under_drone_cap`, `test_e4_executor_allows_third_before_army_tech` |
| E5 | Minerals float (≥500) while **larva can spend** *or* larva is empty; waiting on gas for Lair / Hooks / upgrades | **With larva on 2+ bases:** dump excess minerals into army (leave tech mineral cost reserved) — demote ``expand_map`` / ``EXPAND_BANK`` so compose wins. **Never demote the first natural** (1-base) — queens must not steal expand-before-warren. **Larva empty:** ``EXPAND_BANK`` / expand for more inject seats. Strategy phase locks (bane pre-Hooks 3rd) still apply | Bank 2k–3k minerals with idle larva; starve lings because expand_map priority beats compose; refuse army spend until Lair gas arrives; 1-base queens steal the natural | `test_expand_map_yields_to_lings_when_larva_available`, `test_expand_map_wins_when_larva_empty_and_banked`, `test_bane_waiting_lair_gas_still_spends_lings`, `test_larva_starved_bank_expands`, `test_roach_contain_expand_gap_beats_queens_on_one_base_with_larva` |
| E6 | `army_crushed` **or** ready drones **&lt; 10** after a home raid / militia (phase drone cap still unmet) | **Rebuild eco first:** all leftover drones on **minerals** (gas **0** — **G19**); train drones back to the **phase-appropriate** cap. Then build **army before RESEARCH** (Glial/Burrow/Claws wait). Stay defensive (**L54**) while inferior | Leave 3–4 drones on gas-only; research upgrades on a dead ball; tip/push while the bank cannot recover | `test_e6_critical_drones_prefer_drone_rebuild`, `test_e6_crushed_rebuilds_drones_then_army_before_research`, `test_g19_critical_drones_force_zero_gas_even_after_warren` |
| E7 | Dual bank floats (minerals **and** gas stranded) **with larva + supply** that can buy army; macro slot may be RESEARCH / Hatch / Queen / building — **including ``ling_rush``** (no economy pipeline) | **Always dump larva into army** (Roach / Ling / Hydra) — compose gaps boost over OL-speed / Queens when minerals ≥400; executor dumps army after non-army macros (works without a pipeline). Supply-blocked → 0 fake TRAINs | Sit on 4k–10k minerals + idle larva while researching Overlord speed / making Queens / expanding only; skip the dump because ``ling_rush`` has no pipeline | `test_e7_floating_bank_with_larva_prefers_army_over_expand`, `test_e7_executor_dumps_army_after_research_macro`, `test_e7_ling_rush_compose_beats_ol_speed_when_banked`, `test_e7_executor_dumps_lings_on_ling_rush_without_pipeline`, `test_compose_deficit_roach_zero_when_supply_blocked` |
| E8 | Core tech **destroyed** (Spawning Pool / Roach Warren / Baneling Nest / Lair / Hydra Den / Evo) while **bases + drones remain** | **Rebuild immediately** — HAVE gaps reopen; missing core tech wins the macro slot over army / Glial RESEARCH / dual-gas. Clear once-build locks so pending does not fake “still have tech”. Stay able to recover after a home raid | Leave 2 bases + 20 drones with no pool/warren forever while training Roaches or researching Glial; treat a destroyed building as still pending from the original order | `test_rebuild_pool_after_destroyed`, `test_e8_destroyed_pool_beats_glial_and_army_macro`, `test_e8_destroyed_warren_selected_over_research`, `test_e8_once_lock_clears_when_structure_ready`, `test_e8_destroyed_tech_not_faked_by_pending` |

**Conflict with next extractor (Zerg):** E3/E4 beat “open another geyser first.”
Gas-hungry BO still wins when income is **not** in E3/E4 crisis (Layer 1).
Do **not** use a blanket “never Hatch until 2 extractors” as Zerg-general law —
that belongs only where a **strategy** section says so.

---

## Layer 2 stub — Race: Terran (future)

No Teacher Terran economy yet. When added: Command Center / Orbital /
Planetary, SCVs, refineries, depot supply — **new section here**, not under Zerg
E-rows or Roach phase lock.

---

## Layer 2 stub — Race: Protoss (future)

No Teacher Protoss economy yet. When added: Nexus, probes, assimilators,
pylon supply, chrono — **new section here**.

---

## Layer 3 — Strategy: `ling_rush` (main opening)

Default matrix start. Economy today is mostly **YAML goals** + combat/scout
latches (FE → lings-only compose, Hydra AA on mineral bank — see [`ARMY.md`](ARMY.md)).

| Topic | Contract |
|-------|----------|
| Role | Opening BO; switches into transitions on hard defense / warren spy / etc. |
| Gas | Often minerals-first for the ling timing; Metabolic Boost / speed may pull gas then clear (**G5**-class cargo return). Do not inherit Roach “fill all extractors after warren” while still on pure `ling_rush`. |
| Expand / drones | Follow YAML + FE latch (no drone rebuild while enemy_expanded flood — combat **L5**). Late game still obeys Zerg **E1–E4** once the game goes long. |
| Pipeline file | [`strategies/ling_rush.yaml`](strategies/ling_rush.yaml) |

---

## Layer 3 — Strategy: expand → saturate → warren transitions

**Applies to:** `roach_transition`, `roach_contain` (`uses_expand_saturate_warren`).
These are **midgame transitions** from `ling_rush`, not the default opening.
**Not** automatic law for `ling_rush` or future `roach_timing` unless that
strategy opts into the same phase lock.

Pipelines: [`milestones.py`](milestones.py). Gas occupancy detail:
[`GAS_SCENARIOS.md`](GAS_SCENARIOS.md) → **Zerg · Roach transitions**.

### Order

Pause **~12 drones** → bank 300 → **EXPAND** natural →
**`EXPAND_SATURATE_DRONES` (20)** → `WARREN` (**150/0** on AI Arena) →
opening gas for Roaches → **20 Roaches** → `LAIR` → **`MINERAL_SATURATE`**
(16 minerals / base + gas seats) → `GLIAL` / `BURROW` / `TUNNELINGCLAWS` while
training Roaches. **Second gas** when minerals **> 500** (bank latch; +3 drones
on rush eco). Expand/saturate force **gas=0**.

`roach_contain`: planned **3rd** only after warren + 20 Roaches + Lair /
`ARMY_TECH`; mass toward **60** Roaches (attack gate **40** / supply-block — combat L20).

**Home raid before Roaches (L58):** after the switch, larva waits for Roaches.
If a raid hits while fewer than 4 Roaches and fewer than 8 Lings exist, and a
Roach cannot be trained yet, spend larva on emergency Zerglings. Prefer Roaches
once the warren is ready and one Roach is affordable.

### Phase lock ([`bo_phase.py`](bo_phase.py))

| Phase | Gas | Allowed tech |
|-------|-----|--------------|
| `PRE_EXPAND` | **0** | expand / drones — **no warren/lair** |
| `SATURATE` | **0** | drones to **20** — **no warren/lair / no 3rd** |
| `WARREN` | **fill** ≤3 opening (warren build itself **0 gas**) | warren only |
| `ROACH_BALL` | keep ≤3 (or dual if minerals **> 500**) | 20 Roaches — **no lair / no 3rd** |
| `LAIR` | dual if bank / sticky | lair — **no 3rd** until `ARMY_TECH` |
| `ARMY_TECH` | dual if bank / sticky | `MINERAL_SATURATE` then upgrades + Roach slack; contain **3rd** OK (Lair *started*/pending counts — executor must match planner or it chat-blocks every frame) |

**Executor saturate gate:** `executor_blocks_warren_pre_saturate` must return
**False** once the warren is started (drone dips / militia deaths must not
re-block Lair). Otherwise Lair stays chat-blocked → no Glial/Claws → tip-12
never yields to the L20 attack gate → 3rd Hatch keeps hitting
`executor_blocks_third_pre_army_tech`. Regression:
`test_executor_allows_lair_when_warren_started_even_under_drone_cap`.

`townhalls_started()` = **in-game** only (not speculative expand latch).
Extractor scaling after Lair: toward **2 per base** (ceiling 8) — strategy gas
rows **G14 / G15**. After warren: keep **ready** extractors filled; no gas-bleed
while minerals &gt;500. Kernel may build `want_extractor` but must not steal the
macro slot from an **`EXPAND_BANK`** Hatch (Layer 1 / E3–E4).

**Bank expand** for these transitions: once `ARMY_TECH`, drones at cap, army ≥
floor, minerals ≥ 500 → prefer `EXPAND_BANK` (see E1). Thresholds are transition-
specific; the E-table remains the Zerg income source of truth.

---

## Layer 3 — Strategy: `bane_transition`

Midgame **Terran** rush transition (not an eco expand). Own phase lock —
do **not** reuse Roach G7–G15.

| Step | Contract |
|------|----------|
| Gas trio | Open 1 extractor, add **3 drones for gas**. Keep the trio — never pause gas to chase a drone count. |
| Natural **first** | Expand (bank 300) **before** Baneling Nest — nest/Lair wait until 2-base is started (Magannatha: nest-first floated the Hatch). |
| Nest | Build Baneling Nest (100/50) once the natural is started. While the nest is waiting, keep its mineral cost reserved against drones, Queens, and larva army dumps so spending cannot delay the nest until after the first bio push. |
| Lair / Hooks | Morph **Lair as soon as nest ready + 100 gas** — parallel with Lings / drone cap. Research **Centrifugal Hooks**; leave gas for this (**L40**). |
| Drone cap | ~**20** through Lair/Hooks (2-base minerals + 1 gas); **+3** when second gas opens after Hooks. No further eco drones — Queens / injects / Overlords still get fed. |
| Second gas | **After Hooks** only; fill both trios. |
| Macro Hatch | Extra Hatch after Hooks is **larva only** — not an eco expand. |
| Army | Keep making **Lings** the whole time; Banelings freely only after Hooks (emergency morph under threat before). Before Hooks, once at least 10 drones remain, rebuild Ling/Baneling bodies up to 16 before filling more drones. Attack / retreat: combat **L39 / L41 / L42**. |

Gas occupancy rows: [`GAS_SCENARIOS.md`](GAS_SCENARIOS.md) **G16–G18**.

---

## Layer 3 — Strategy: `roach_timing` (future main)

YAML exists ([`strategies/roach_timing.yaml`](strategies/roach_timing.yaml)).
Intended as a **main** strategy later (not only a `ling_rush` switch).

**Placeholder:** do not assume expand→saturate→warren phase lock or G7–G9 /
post-warren G14 until this section is filled with its own milestone contract +
tests. Matrix may force it as a start for drills; default suite stays `ling_rush`.
