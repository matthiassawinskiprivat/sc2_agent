# Teacher army planner — invariants

Shared rules for combat **mode + target** selection (Primary modes only).
Micro (soft-retreat, focus fire, all-in pathing) stays in
[`StubCombatController`](../runtime/stub_combat_controller.py).
Roach **Tunneling Claws** burrow-heal on the march is **L21**
([`COMBAT_SCENARIOS.md`](COMBAT_SCENARIOS.md)); analyzer: `tunneling_claws_unused`.

**AI assistants:** ramp-park / mode invariants are summarized in repo-root
[`AGENTS.md`](../../AGENTS.md) under **Teacher bot — invariants vs strategy contracts**.

Strategies keep YAML **gates** (`attack_main` / `defend_natural` when allowed);
[`army_planner.py`](army_planner.py) chooses *where* and whether to take the
enemy army.

## Principles

1. **Modes are exclusive.** Exactly one of `DEFEND`, `PUSH_MAIN`,
   `HARASS_EXPO`, `MOP_UP`, `HOLD` per frame.
2. **MOP_UP only after Main is dead (L22/L23).** Latch `enemy_main_cleared` only
   when there is no townhall at the enemy start **and** a pack unit is inside
   vision of that start (~12). Never latch from fog + a tip 20+ out, and never
   while another enemy townhall is still visible. Siege / all-in **razes the
   main before expos** — do not clean the map first. After the main falls:
   **raze already-detected buildings first** (L24), then keep mopping until
   the game ends — every enemy expansion **including the enemy main**
   (rebuilds; tip vision clears a pad), then midpoints **between**
   expansions, then restart the cycle. With a large army, split into
   **2–3 search wings** on different pads so cleanup is faster. Never sit
   forever on one empty expo, and never sweep empty pads while a structure
   is already in vision.
3. **Expo detachments + ling scout phases.**
   - **Contain scout** (`DEFEND` at enemy natural): **2** Zerglings for vision;
     remainder on the **main ramp** (never hatch / mineral line) — unless
     `ling_runby` is still active (see below).
   - **`ling_rush` / early post-switch** (`roach_transition` / `roach_contain`
     / `bane_transition`):
     1. **Enemy expanded (FE):** full-pack ling flood onto the **natural**
        (all Lings, never tip-2); **fight defending army first**, then
        workers / the expo building (L25 — do not only chew the TH); when
        the FE is wiped, **continue into the main** (L26 — do not camp the
        empty pad); keep making **Lings only** (skip drone rebuild/saturate);
        spend minerals on **own expand + Queens**. No roach/bane switch; do
        not tip-peel into passivity. Scout must count townhall **instances**
        (and latch / natural TH) — not unique type names.
     2. **1-base, no Zealot/Adept/Roach ball yet:** pool **≥6** Lings (more if
        enemy combat is visible — L32), then dive the main for workers
        (`force_forward`, `engage_army=False`) to **distract mining**.
        **Banelings dive with the pack** (not ramp-parked while 2 Lings
        trickle). Abort when Zealot/Adept are already on the pack (preserve
        run-by bodies). Once committed, combat attacks **per unit** as soon
        as a ling reaches workers — do not wait for pack centroid.
        ZvZ: if enemy Lings are in the fight, **kill them before drones**
        (L28). Vs Terran (etc.): if Marines/bio are in the fight, **kill
        them before SCVs** — do not retarget workers mid-trade (L31).
        A **Queen with drones nearby** needs ~**12** Lings — with fewer,
        peel to run-by (L29). Spying an enemy **Roach Warren** switches
        to `roach_transition` immediately (L30).
     3. **1-base + Zealot/Adept/Roaches / ZvZ ling parity / Queen+drones
        with &lt;12 Lings (hard defense):**
        peel to **run-by** immediately — even if already in the mineral line.
        **Never** stay to fight those units (or tip-feed 2s into equal
        Zergling armies — L27). **2 tip** at the **enemy natural** (stay alive,
        scout move-out); **rest** park **as close as possible to the enemy
        main** but **off** the leave path (see `runby_geometry.py` / L3).
        **Park until the enemy leaves their natural toward us**, then rest
        dive the main (workers if visible, else attack-move). Do **not** wait
        until they are already in our base, and do **not** re-enter a held
        main. Mid-corridor balls block the dive (L12). If their army
        hits our base while peel is latched, **keep the run-by** — do not
        recall via `home_under_attack`. With **ranged** defenders, tip must
        **not** poke into fire. If a Zealot chases the staging pack: flee
        off-path, or surround only a *lone* melee when heavily outnumbering.
        Eco → contain / roach / bane. While Roaches are still massing /
        upgrading, **only Lings** run tip/rest or leftover dive — **Roaches
        never join run-by**; they park on the **own main ramp** when safe
        (L18), and **attack** if home/ramp is raided (never move soft-lock).
        After **Glial + Burrow + Tunneling Claws** finish: drop run-by and
        **full-army push** (L19). Matrix:
        [`COMBAT_SCENARIOS.md`](COMBAT_SCENARIOS.md).
     4. Eco switches only on 1-base hard defense / crushed wave (not
        empty-natural alone).

**Conflict rule:** anti-ling peel (3) always beats “we already arrived” /
worker-kill greed. Scenario matrix: [`COMBAT_SCENARIOS.md`](COMBAT_SCENARIOS.md).
   - **`HARASS_EXPO`**: at least **12** Zerglings to pressure an unprotected
     expo; remainder parks on the **main ramp**.
   Tip never fights the enemy army: kill only an *isolated* worker; if their
   army leaves the main, **shadow** it; otherwise hold at the expo. Dead tip
   bodies are replaced next frame.
4. **Attack gate (L20).** When open (≥40 Roaches on contain, or supply-blocked
   with ≥20 Roaches / L19 upgrades): **always** full-army `PUSH_MAIN`
   (`engage_army=True`) — never tip-12 expo harass and never tip-2 contain.
   **Sticky:** latch `scout.roach_push_latched` until the Roach ball is wiped
   (&lt;8) so count flicker / brief home defense cannot flip back to tip-12.
   Combat **all-ins** the ball so units leave together. Before the gate: ling
   run-by / contain tip / expo harass / HOLD. Analyzer:
   `chat_tip12_blocks_roach_push`.
5. **Home threat interrupts** — except latched ling run-by peel: keep tip/rest
   forward and dive their main (Queens hold the hatch). Otherwise bases under
   attack → `DEFEND` at home/natural with `engage_army=True`.
6. **Strategies declare gates, not targets.** YAML opens ATTACK/DEFEND;
   the planner replaces the hardcoded `enemy_start` target.

## Decision order

1. Home under attack → `DEFEND` (**unless** latched `ling_runby` peel → keep run-by)
2. `enemy_main_cleared` → `MOP_UP`
3. `ling_runby` → main dive, or tip/off-path rest run-by after strong anti-ling army
4. Attack gate open → full-army `PUSH_MAIN` (superior or timing) — beats expo tip-12
5. Unprotected expo → `HARASS_EXPO` (`engage_army=False`) — **pre-attack-gate only**
6. Else → contain `DEFEND` tip if gated / `HOLD`

## Enabled strategies

`ling_rush`, `roach_transition`, `roach_contain`, and `bane_transition`.

## Baneling morph (executor)

After `bane_transition` builds a ready Baneling Nest, the executor morphs
Zerglings every frame (`_maybe_morph_banelings`) **before** combat orders.
Live SC2 ability ids drift from burnysc2 enums (`MORPHTOBANELING=4121` is
stale; a ready nest exposes raw id **4119** on lings). Morph issues that
live id and latches tags so combat cannot cancel the cocoon. Regression:
`tests/test_baneling_morph_live_ability.py`.

**Analyzer:** `baneling_morph_stall` fires when nest + morph-affordable banks +
army exist for ≥45s with **zero** Banelings — distinct from `missing_gas_tech`
(no nest/warren at all). See `tools/analyze_teacher_replay.py`
(`baneling_morph_stall_seconds`) and MD **Flag hints**. Do not treat a gas
bank under a finished nest as “eco fine”; check the morph ability path first.
Placement / builder stalls chat `no placement → BANELINGNEST` /
`no builder → …` (via `TeacherExecutor._intent_warn`) and flag as
`chat_nest_placement_fail` / `chat_nest_builder_fail` (warren equivalents too).
