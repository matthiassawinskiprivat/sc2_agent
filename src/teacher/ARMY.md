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
2. **Siege order + mop (L22 / L36 / L23 / L24).** Latch `enemy_main_cleared` only
   when there is no townhall at the enemy start **and** a pack unit is inside
   vision of that start (~12). Never latch from fog + a tip 20+ out, and never
   while another enemy townhall is still visible. **Single-ball** all-in (**L22**)
   prefers **known expos** over the main when both are visible (richer income)
   and stays committed — no mid-map hesitation. Under **Brood Lord multiprong
   (L36)**, attack **every known base at once** (overrides L22’s single target).
   After townhalls fall: **raze already-detected buildings first** (L24), then
   keep mopping until the game ends — every enemy expansion **including the
   enemy main** (rebuilds; tip vision clears a pad), then midpoints **between**
   expansions, then restart the cycle. With a large army, split into
   **2–3 search wings** on different pads so cleanup is faster. Never sit
   forever on one empty expo, and never sweep empty pads while a structure
   is already in vision. A revealed **lifted / flying** structure still counts
   as known (L57): Queens / AA chase it once no grounded building remains.
3. **Expo detachments + ling scout phases.**
   - **Contain scout** (`DEFEND` at enemy natural): **2** Zerglings for vision;
     remainder on **natural front** when 2-base / **main ramp** on 1-base
     (never hatch / mineral line) — unless `ling_runby` is still active
     (see below).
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
        enemy combat is visible — L32), **form up in front of the enemy
        base** (a clustered pack already at that front still opens if the
        straight-line pad is across a cliff), then dive the main for workers (`force_forward`,
        `engage_army=False`) to **distract mining**. Do **not** send
        hatchlings across the map 1–2 at a time. **Banelings dive with the
        pack**. Abort when Zealot/Adept are already on the pack (preserve
        run-by bodies). Once the staging pack commits, combat attacks
        **per unit** as soon as a ling reaches workers — do not wait for
        pack centroid.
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
        dive the main (workers if visible, else attack-move) — even if the
        leaving ball brushes the rest park (L17: dive beats flee). Do **not**
        wait until they are already in our base, and do **not** re-enter a held
        main. Mid-corridor balls block the dive (L12). If their army
        hits our base while peel is latched, **keep the run-by** — do not
        recall via `home_under_attack`. With **ranged** defenders, tip must
        **not** poke into fire. If a Zealot chases the staging pack: flee
        off-path, or surround only a *lone* melee when heavily outnumbering.
        Eco → contain / roach / bane. While Roaches are still massing /
        upgrading, **only Lings** run tip/rest or leftover dive — **Roaches
        never join run-by**; they park **in front of own natural** when
        2-base (main ramp on 1-base) when safe (L18), and **fight** if
        home/natural is raided (attack when ready; **L55** short cooldown
        kite vs combatants — never forever park-`move` soft-lock).
        After **Glial + Burrow + Tunneling Claws** finish: drop run-by and
        **full-army push** (L19). Matrix:
        [`COMBAT_SCENARIOS.md`](COMBAT_SCENARIOS.md).
     4. Eco switches only on 1-base hard defense / crushed wave (not
        empty-natural alone).

**Conflict rule:** anti-ling peel (3) always beats “we already arrived” /
worker-kill greed. Scenario matrix: [`COMBAT_SCENARIOS.md`](COMBAT_SCENARIOS.md).

**Home raid with no army (L53):** on **≥2** ready bases with **0**
fighting army (Lings/Roaches/Banelings/Hydras), pull **all** drones into one
form-up pad then attack together. Drones at **≤20%** HP peel to the hatch
farthest from the fight and remine. Queens alone do not block this.
   - **`HARASS_EXPO` tip-12**: **Roach-era only** (≈8–19 Roaches home) — send
     **12** Zerglings to an unprotected expo; remainder parks on the **main
     ramp**. Tip never fights the enemy army: kill only an *isolated* worker;
     if their army leaves the main, **shadow** it; otherwise hold at the expo.
     Dead tip bodies are replaced next frame.
   - **`ling_flood_expo` (L56)**: ling-heavy packs (≤7 Roaches, ≥6 Lings) —
     **full-pack** the expo (`force_forward`) — never tip-12 during a ZvT ling
     attack.
4. **Attack gate (L20).** When open (≥40 Roaches on contain, supply-blocked
   with ≥20 Roaches, **or** L19 upgrades + ≥20 Roaches on contain/transition):
   **always** full-army `PUSH_MAIN` (`engage_army=True`) — never tip-12 expo
   harass and never tip-2 contain. **Also:** once ≥20 Roaches exist, tip-12 is
   banned even if the gate is still closed (contain tip / HOLD until push).
   **Sticky:** latch `scout.roach_push_latched` until the Roach ball is wiped
   (&lt;8) so count flicker / brief home defense cannot flip back to tip-12.
   Combat **all-ins** the ball so units leave together. Before the ball: ling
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
5. Unprotected expo → ling flood (`force_forward`) if ling-heavy (**L56**); else tip-12 `HARASS_EXPO` if 8–19 Roaches — **pre-attack-gate only**
6. Else → contain `DEFEND` tip if gated / `HOLD`

## Enabled strategies

`ling_rush`, `roach_transition`, `roach_contain`, and `bane_transition`.

## Anti-air (Hydralisks) — all Lair strategies

When scout latches **`enemy_air`** (air units **or** Starport / Stargate /
Spire — any race) **and** minerals **≥ 500**, open **Hydralisk Den** once
**Lair is ready**, then train Hydras. Applies to `ling_rush` (which also
opens Lair for this path) and midgame `roach_transition` / `roach_contain` /
`bane_transition` (**L44**). Target count = `hydra_target_vs_air` (floor
**8**, ceiling **30**, weighted by air type — e.g. ~2/Phoenix, ~3/Void Ray,
~6/Carrier). Dual gas opens for the tech; army / Glial larva must not steal
the Den macro slot. Do **not** open this path without a mineral bank.

Regression: `tests/test_ling_rush_anti_air.py`,
`tests/test_midgame_hydra_anti_air.py`.

## Midgame Roach push vs Brood Lords / enemy air

For **`roach_transition` / `roach_contain` pushes** after L19/L20. Separate
from home Hydra tech (**L44**). Once the **Roach attack gate** is open and
enemy air (especially **Brood Lords**) is on the map:

1. **Do not stall mid-map** fighting Broodlings or dueling Brood Lords
   (**L33 / L34**) — keep the army marching while home opens Den.
2. **Do not recall the Roach ball home** for Mutalisk / Brood Lord raids
   when the attack gate is open and Hydras are still thin (**L34**) —
   Queens / home guards fight locally; the ball stays on the base
   objective so burrow-split (**L35 / L36**) can still fire.
3. **Brute-force bases** with the Roach ball already out — flank around air,
   or **burrow-move** with Tunneling Claws when no detector is near
   (**L35 / L38**). Once Hydras join, shoot air normally.
4. Brood Lords **or Mutas** + ≥2 known bases → **split packs across enemy
   bases** and keep using Claws (**L36**). Under that multi-prong only,
   **Spore Crawlers** are high focus on each prong (**L37**) — not a
   global Spore-first rule.

Source of truth: [`COMBAT_SCENARIOS.md`](COMBAT_SCENARIOS.md) **L33–L38**.
Late-game income while these fights drag: Zerg-general expand /
long-distance mining ([`ECONOMY.md`](ECONOMY.md) **E1–E4** + layer map) —
surplus drones do **long-distance mining**, but expand is high priority
whenever that mining is needed; do not mine out and stall.

## Detection vs cloaked / burrowed (L43)

When scout latches **`enemy_cloak`** (Dark Templar / Dark Shrine, Lurkers /
Lurker Den, Ghost Academy, or any visible cloaked / burrowed combatant —
`enemy_dark_templar` remains the DT subset), strategies with a ready Lair
morph Overseers at **1 per 5** cloaked/burrowed (floor **1**, peak count
sticks through FoW) and the executor keeps them **with the army**
(slightly behind toward home; natural-front park if no army yet) but
**outside enemy anti-air range**. After Lair finishes, research
**Overlord speed** on the hatch (elevated when cloak is latched; parallel
with warren Glial) so OLs / Overseers keep up with the army. Source of
truth: [`COMBAT_SCENARIOS.md`](COMBAT_SCENARIOS.md) **L43**.

## Siege Tanks (L49–L52)

When scout latches **`enemy_siege_tanks`** (mobile or sieged), research
**Overlord speed** at elevated priority after Lair, park spare Overlords on a
~12-range vision ring around the tank ball (natural perch stays on expo
watch), and for Ling/Baneling attack waves: **hold outside sieged range**
(surround on the ring), **dive when tanks unsiege**, then **never peel**
(all-in, no fragile retreat). Source of truth:
[`COMBAT_SCENARIOS.md`](COMBAT_SCENARIOS.md) **L49–L52**.

## Baneling morph (executor)

After `bane_transition` builds a ready Baneling Nest, the executor morphs
Zerglings (`_maybe_morph_banelings`) **before** combat orders — but **L40**
gates morph: **before Centrifugal Hooks**, morph only when `under_threat`
(incoming raid / advancing army / bio already on our half) so gas funds
**Lair → Hooks**; after Hooks finishes, morph freely and spend banks on
Lings/Banes. **L46**: morph
**home / near-Hatch** Lings only — never tip bodies already in the enemy
base. **L39**: attack gate needs Hooks **and** ≥60 Ling+Baneling bodies.
**L41**: until then tip-2 scout + rest at own natural front (refill tip when
dead). Before Hooks, with a ready nest and fewer than 4 Banelings, defense
holds the park against approaching bio and fights at once if that bio is
already inside a base. **L42**: wave rebuild when Ling+Baneling bodies &lt; 10 unless superior.
**L45**: attack-gate `engage_army` latches Baneling **all-in** (same path as
Roach L20) so Banelings march with Lings — not wave-hold home. **L47**:
Banelings hard-prefer Marine / Hellion / Hellbat / SCV over buildings.
Live SC2 ability ids drift from burnysc2 enums (`MORPHTOBANELING=4121` is
stale; a ready nest exposes raw id **4119** on lings). Morph issues that live
id and latches tags so combat cannot cancel the cocoon. Regression:
`tests/test_baneling_morph_live_ability.py`,
`tests/test_maybe_morph_banelings.py`, `tests/test_army_planner.py` (L39–L42),
`tests/test_bane_transition_bo.py`, `tests/test_stub_combat_all_in.py` (L45),
`tests/test_stub_combat_focus.py` (L47).

**Analyzer:** `baneling_morph_stall` fires when nest + morph-affordable banks +
army exist for ≥45s with **zero** Banelings — distinct from `missing_gas_tech`
(no nest/warren at all). See `tools/analyze_teacher_replay.py`
(`baneling_morph_stall_seconds`) and MD **Flag hints**. Do not treat a gas
bank under a finished nest as “eco fine”; check the morph ability path first.
Placement / builder stalls chat `no placement → BANELINGNEST` /
`no builder → …` (via `TeacherExecutor._intent_warn`) and flag as
`chat_nest_placement_fail` / `chat_nest_builder_fail` (warren equivalents too).
