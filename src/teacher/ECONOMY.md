# Teacher economy planner — invariants

Shared rules for goal-conditioned economy (Primary + Lookahead + Eco/Defense).
Strategies declare a **milestone pipeline**; [`economy_planner.py`](economy_planner.py)
owns gas workers and larva spend (drone vs army vs tech).

**AI assistants:** cross-strategy invariants vs `roach_transition` contracts are in
repo-root [`AGENTS.md`](../../AGENTS.md) under **Teacher bot — invariants vs strategy contracts**.
**Gas mining occupancy / trim / pull-off / cargo return:** do **not** invent rules
from chat — follow [`GAS_SCENARIOS.md`](GAS_SCENARIOS.md) (**G1–G12**) and
`tests/test_teacher_gas_scenarios.py`.

## Principles

1. **Primary owns the income mix.** Choose gas workers to minimize
   \(\max(t_\text{minerals}, t_\text{vespene})\) for the primary milestone’s
   remaining cost.    **`EXPAND` → 0 gas** (Hatch is minerals-only).
   **`SATURATE` → `EXPAND_SATURATE_DRONES` (20) total (gas=0 for the whole
   phase)** — not full 16/base. Warren is **150/0** on AI Arena — build it as
   soon as minerals allow after saturate.
   Opening gas for **Roaches** starts in **`WARREN`**. Executor pull-off / fill /
   trim rules are owned by [`GAS_SCENARIOS.md`](GAS_SCENARIOS.md) (expand gas=0,
   Metabolic Boost cargo return, never >3 per extractor, fill after warren).
2. **Lookahead uses slack — but never jumps the queue.** Lookahead is only the
   *immediate* next milestone. Started morphs count as done so the BO does not
   stall; surplus larva still goes to drones / next tech when appropriate.
3. **No idle slack.** If larva and resources exist, prefer tech, drone, or army —
   never sit on a bank under saturation.
4. **Only primary + one lookahead.** No multi-objective solver in V1.
5. **Overlords are dynamic** ([`supply.py`](supply.py)): queue
   \(\lceil\) enough OLs so `supply_left + pending·8` covers
   `affordable_larva × unit_supply + min_left` \(\rceil\), where the next unit
   is inferred from tech (warren→Roach / pool→Ling / else Drone) and affordable
   larva is capped by the mineral/gas bank. Multiple OLs per tick when the
   dump would supply-block; never “one pending OL then wait”.
6. **Eco vs defense is fixed policy**, not YAML gate luck:
   - `drone_cap = 16 * bases + 3 * ready_extractors`
   - `army_floor = max(6, 2 * bases)` (roach transitions)
   - Under cap, drone production must not be disabled by tech `after`/`when` gates
   - Below army floor: alternate drone/army (unless primary affordable or threat)
   - At/above floor and under cap: drones first (eco advantage)
   - `under_threat` (home raid **or** enemy army advancing): **army only** —
     skips tech PRIMARY and drones until clear
   - Under a `DRONE` preference, fill **one Queen per townhall** before more drones
   - With `larva == 0`, keep YAML expand/build macros (no fake TRAIN)

## Enabled strategies

Pipelines are registered in [`milestones.py`](milestones.py) for
`roach_transition` and `roach_contain`. Other strategies keep legacy YAML gas/drone
goals until migrated.

### Expand → saturate → warren (`roach_transition` / `roach_contain`)

Both share the early order (`uses_expand_saturate_warren`): pause **~12 drones**
→ bank 300 → **EXPAND** natural → **`EXPAND_SATURATE_DRONES` (20)** → `WARREN`
(**150/0** on AI Arena; opening gas for Roaches) → **20 Roaches** → `LAIR` →
**`MINERAL_SATURATE`** (full **16 minerals / base** + gas seats) → `GLIAL` /
`BURROW` / `TUNNELINGCLAWS` while training Roaches. **Second gas** opens
whenever minerals **> 500** (general bank rule; +3 drones on rush eco).
Expand/saturate still force gas=0.
`roach_contain` then takes a **3rd** (only after that early tech path) and
masses toward **60 Roaches** (attack gate opens at **40** / supply-block — L20). Pre-expand drone cap =
`ROACH_TRANSITION_PRE_EXPAND_DRONES`. Post-expand drone stop =
`EXPAND_SATURATE_DRONES` (held through the Roach ball); full 16/base returns
only after Lair via `MINERAL_SATURATE`.

**Phase lock** ([`bo_phase.py`](bo_phase.py)) is the single authority — YAML and
planner intents cannot bypass it:

| Phase | Gas | Allowed tech |
|-------|-----|--------------|
| `PRE_EXPAND` (game townhalls < 2) | **0** | expand natural / drones only — **no warren/lair** |
| `SATURATE` | **0** | drones to **`EXPAND_SATURATE_DRONES` (20)** — **no warren/lair / no 3rd** |
| `WARREN` | **fill** ≤3 opening for upcoming Roaches (warren itself is **0 gas**) | warren only — **no lair / no 3rd** |
| `ROACH_BALL` | **keep** ≤3 opening (or dual gas when minerals **> 500**) — continuous 25-gas Roach spends; **never** drop back to SATURATE/gas=0 when the warren-drone is spent (`SATURATE` milestone is DONE once `ROACHWARREN≥1`). Executor details: **G2/G3/G8/G9** in [`GAS_SCENARIOS.md`](GAS_SCENARIOS.md) | train to 20 Roaches — **no lair / no 3rd**; 2nd gas on mineral bank |
| `LAIR` | dual if bank / sticky | lair — **no 3rd** until `ARMY_TECH` |
| `ARMY_TECH` | dual if bank / sticky (contain 3rd gas after Lair) | after Lair: `MINERAL_SATURATE` (16/base) then glial → burrow → claws (+ Roach slack); contain **3rd** OK |

Saturate / early drone caps stop at **`EXPAND_SATURATE_DRONES`** (not 16×bases).
A premature 3rd must not reopen a drone flood or keep gas=0 before warren.

`townhalls_started()` counts **in-game** morphing Hatcheries only — not a
speculative teacher expand latch (drone still walking). That latch previously
unlocked `townhall_gte: 2` → gas→warren on 1-base. Expand milestone completion
still uses `townhalls_committed()` (game + issued order). The **pre-expand
drone pause (12)** and **gas=0** gates also key off in-game townhalls — an
issued expand must not open the post-expand drone cap or keep gas workers.
Pending drones count toward the pause cap (no 11+egg → 13 overshoot).

Extractor cap (`_phase_max_extractors`): minerals **> 500** unlocks another
geyser (`bank_skew_allows_dual_gas`) and **+3** drones on the rush eco stop.
Sticky once latched on the bot **or** once the second is started (brief
mineral dips while spending must not cancel the 2nd). Contain's **3rd** gas
only after Lair. **Never** dual gas in `PRE_EXPAND` / `SATURATE` (phase clamp,
G7). Kernel honors `want_extractor` and builds the extractor. After warren:
keep gas filled through Lair / army-tech (**G14**); do not gas-bleed while
minerals are stranded (>500).

**Never wait for buildings to finish.** Pending Hatch / Warren / Lair / research
counts as milestone progress once actually started in game.

**Never place buildings on mineral or gas paths.** Pool / Baneling Nest / Roach
Warren / Evo Chamber (and any other hatch-local tech) must not sit between the
Hatchery and the mineral line **or** between the Hatchery and a geyser — both
block drone paths and tank income. Executor: `blocks_base_worker_paths` +
`perimeter_building_anchor` / filtered pool-ring placement in
[`executor.py`](executor.py). Do **not** place the pool on the hatch↔gas
corridor. Regression: `tests/test_teacher_pool_placement.py`,
`tests/test_build_placement_retries.py`.

**Warren-before-expand:** phase lock + immediate-next lookahead only. Expand
primary forces gas=0 and pauses drones at 12 until 300 minerals.
