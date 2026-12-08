# Teacher ling combat scenarios (source of truth)

Prose in chat and even `AGENTS.md` gets overwritten. **These named scenarios + their pytest tests** are what must not regress. Future sessions: read this file before changing dive / run-by / peel logic. Repo rule summary: `AGENTS.md` → **Preserving behavior across chat sessions**.

When changing army planner / dive micro / strategy switches:

1. Find the scenario(s) you touch below.
2. Update or add the linked test in the **same** change.
3. Do **not** add a latch (e.g. “already in main”) that silently contradicts another row.

**Product intent (owner) — run-by mode (locked):**

1. **2 tip** Zerglings stay at the **enemy natural** — stay alive as long as possible, scout the enemy, watch for move-out.
2. **Rest** park **out of the attack / leave path** but **as close as possible to the enemy main** (near the ramp outside high-ground free-shot — not mid-map, not on natural→own).
3. **Only after move-out is confirmed** (army **left the enemy natural toward us** — not waiting until mid-map / our base) does the rest enter the main and kill as many workers as possible.
4. Until move-out: rest **parks**. Do **not** repeatedly dive a held main and wipe the pack.
5. While the Roach ball / upgrades are still building: **only Zerglings** run the tip/rest counter-attack; **Roaches never join run-by** — they stay on the **own main ramp** (L18).
6. After **Glial + Burrow + Tunneling Claws** are done (and ≥20 Roaches): **drop run-by** and **full-army attack** — all Roaches + leftover lings push together (L19).

Also: early 1-base with no hard anti-ling → full-pack worker dive; enemy expanded (FE) → full-pack ling flood onto the natural + lings-only eco (no tip-2, no roach switch); tip keep-out vs ranged; no home recall while peel latched.

Related docs: [`ARMY.md`](ARMY.md), [`ECONOMY.md`](ECONOMY.md), strategy YAML comments.

## Decision matrix (ling_rush / early leftover lings)

| ID | Situation | Expected behavior | Must **not** do | Regression test(s) |
|----|-----------|-------------------|-----------------|-------------------|
| L1 | 1-base, no Zealot/Adept/Roach ball; **≥6** Lings (or Lings+Banelings) ready | Full-pack `force_forward` dive on **main**; harass/distract workers. Banelings join the dive (not home-parked). | Camp natural; tip-split home; leave with 1–2 bodies | `test_ling_runby_all_lings_pressure_workers_before_zealot`, `test_force_forward_marches_past_natural_to_main`, `test_force_forward_includes_banelings_in_dive` |
| L32 | `force_forward` / FE flood; fewer than 6 divers, **or** fewer divers than visible enemy combatants (capped at 12) | **Hold / form up** on own main ramp until the pool is ready — never trickle 2 Lings onto SCVs | Send 1–2 Lings (or leftover Lings while Banelings sit home) into the fight | `test_force_forward_holds_until_six_lings`, `test_force_forward_floor_scales_with_enemy_combat` |
| L2 | ≥6 divers committed; some reach main workers (pack still straggling) | **Per-unit** attack workers that arrived; stragglers keep moving to main | Entire pack `move(main)` with no attacks while on mineral line; leave before pool of 6 | `test_force_forward_early_arrival_attacks_while_pack_still_approaching` |
| L3 | 1-base + Zealot/Adept/≥3 Marines/≥2 Roaches **or ZvZ enemy Lings roughly as many as ours** (L27) (any time, including mid mineral-line); also when their army hits our base while peel latched | Peel to **run-by**: **2 tip at enemy natural** (stay alive, scout); **rest** near main, **off leave path** (natural→own / own↔enemy ≥20; ≥28 from main, ≤55 from main); **park until move-out confirmed**, then dive workers / attack-move main. **Keep run-by** if home threatened. Eco switch. Latch peel so FoW does not re-dive | Re-enter held main again and again; tip poke ramp into fire; rest on leave path / mid-map / under HG; dive before move-out; recall via `home_under_attack`; keep diving / tip-feeding 2s into equal Zergling armies | `test_ling_runby_tip_splits_after_zealot_or_adept`, `test_ling_runby_peels_to_runby_even_when_already_in_main`, `test_kernel_peels_to_runby_when_zealot_appears_mid_dive`, `test_kernel_keeps_runby_when_adept_leaves_vision`, `test_planner_runby_hold_pos_off_attack_path`, `test_planner_runby_overrides_home_under_attack`, `test_rest_parks_until_move_out_confirmed`, `test_rest_dives_only_after_move_out`, `test_rest_staging_close_to_main_off_leave_path`, `test_tip_at_enemy_natural`, `test_zvz_ling_parity_peels_to_runby`, `test_zvz_ling_parity_switches_to_roach` |
| L27 | 1-base ZvZ; enemy Zerglings **roughly as many as ours** (`enemy >= max(4, own - 2)`, own ≥4) | Latch `enemy_hard_defense`; peel to run-by (L3); switch `roach_transition` — do not keep force-forward diving or feeding tip-2 into their ling/drone ball | Exact-count-only parity; ignore Zerglings as hard defense; keep diving equal ling armies | `test_enemy_ling_parity_thresholds`, `test_zvz_ling_parity_peels_to_runby`, `test_zvz_ling_parity_switches_to_roach` |
| L28 | `force_forward` dive; enemy Zerglings in reach of the pack / main (and drones visible) | **Kill enemy Lings first** (focus / return-fire); only then harass drones | Ignore enemy lings mid-trade and peel onto drones | `test_force_forward_kills_enemy_lings_before_drones` |
| L31 | `force_forward` dive; enemy **combat** in reach (Marines / Marauders / … — not Zealot/Adept) and workers visible | **Kill combat first**; only then harass SCVs/drones/probes — do not retarget the mineral line mid-trade | Drop Marine focus the moment SCVs enter vision and feed the bio for free | `test_force_forward_kills_marines_before_scvs` |
| L29 | 1-base dive; **Queen** with **drones nearby** and own Lings **&lt; 12** | Latch hard defense / Queen+drone ball; peel to **run-by** (L3); eco switch — do not feed the Queen+drone mineral-line fight with a small wave | Keep diving / try to kill the Queen with 6–8 Lings while drones pull | `test_queen_drone_ball_thresholds`, `test_queen_drone_ball_peels_to_runby`, `test_queen_drone_ball_with_enough_lings_keeps_diving`, `test_queen_drone_ball_switches_to_roach`, `test_update_scout_latches_queen_drone_ball` |
| L30 | Spy enemy **Roach Warren** (any time) | Latch `enemy_roach_warren`; **immediate** switch to `roach_transition` (no timing-wave wait) | Stay on ling_rush after seeing the warren | `test_enemy_roach_warren_switches_to_roach_immediately`, `test_update_scout_latches_enemy_roach_warren`, `test_parse_enemy_roach_warren_intent_chat` |
| L13 | Dive / run-by pack preservation | Abort `force_forward` when Zealot/Adept already on the pack; rest dive needs ≥4 bodies + move-out + no hard anti-ling on mineral line; worker-pressure `engage_army=False` | Keep picking probes under Adepts until 0 lings left; rest-dive into a held main | `test_force_forward_aborts_when_zealot_on_pack`, `test_rest_does_not_dive_into_adept_main_garrison`, `test_dive_clear_blocks_hard_anti_ling_in_main` |
| L4 | Zealot adjacent while dive micro still active | Kite / pick **unguarded** workers only; never hard-target Zealot | Commit melee into Zealot | `test_force_forward_avoids_zealot_does_not_hard_fight` |
| L9 | Run-by + enemy **ranged** on ramp / natural | Tip keep-out = weapon range + margin; **do not poke** into fire; stay alive at/near natural | Engage–retreat poke that bleeds the tip | `test_tip_does_not_poke_natural_into_stalker_range`, `test_tip_keep_out_grows_with_stalker_range` |
| L10 | Run-by staging geometry | Tip at **natural**; rest **near main** (28–55 from enemy start), off leave paths (≥20 natural→own / own↔enemy), off natural center | Rest mid-map; rest on leave path; tip deep with rest; tip/rest stacked on natural under continuous move | `test_rest_staging_close_to_main_off_leave_path`, `test_rest_staging_not_thin_skim_on_leave_path`, `test_rest_staging_not_on_natural`, `test_tip_at_enemy_natural` |
| L14 | Tip vision of move-out | Tip posts at natural (small dual flanks); never yank toward deep rest | Pull tip to rest park and miss move-out | `test_tip_at_enemy_natural`, `test_tip_idle_assigns_dual_leave_path_flanks` |
| L15 | Rest near main, outside HG free-shot | Rest ≥28 from enemy start (not under ramp fire) but ≤55 (still near main for the run-by) | Park under HG fire; park mid-map “for safety” | `test_rest_staging_close_to_main_off_leave_path`, `test_rest_staging_rejects_third_too_close_to_main` |
| L16 | Rest off leave path | Rest clears natural→own and own↔enemy (≥20); never homeward skim that sits on the leave route | Park on natural→own | `test_rest_staging_not_thin_skim_on_leave_path` |
| L17 | Dive after leave of **natural** | Rest dives / attack-moves main when combatants have **left the enemy natural toward us** (not only once mid-map / at our base); holding natural or main → **park**. After leave + path clear, FoW attack-move OK | Wait until enemy is already in our base; dive while army still home / on natural; suicide re-entries | `test_rest_parks_until_move_out_confirmed`, `test_rest_dives_when_army_leaves_natural`, `test_rest_dives_only_after_move_out`, `test_move_out_confirmed_past_natural_not_mid_map_only`, `test_ling_runby_rest_dives_workers_when_army_leaves` |
| L12 | Leaving army on rest→main corridor | No dive through the ball; tip shadows with keep-out | Suicide through leaving Adepts | `test_rest_does_not_dive_workers_through_leaving_adepts` |
| L11 | Zealot chases into staging | Tip flees; rest surround lone melee if outnumbering else flee off-path; no soft-lock `move` | Whole pack move-locked under a Zealot | `test_rest_surrounds_lone_chasing_zealot_not_move_locked`, `test_small_rest_flees_chasing_zealot_off_park` |
| L5 | Enemy **expanded** / FE (even with Zealot). Detect by **townhall instance count ≥2** or a townhall on the **natural**; **latch** through FoW (do not use unique type-name sets — two Nexus used to look like one) | Stay on ling **flood**: **all** Lings attack the **natural** (`ling_flood_expanded`, no tip-2); compose **Lings only** (no drone rebuild/saturate); no roach/bane switch from hard_defense alone. **Fight defenders** at the FE before chewing the townhall (**L25**) | Tip-peel 2 lings; roach_transition; drone gap while FE; a-move only the Hatch/Nexus while army free-kills the pack | `test_ling_runby_keeps_diving_when_enemy_expanded_despite_zealot`, `test_enemy_expanded_counts_two_same_type_townhalls`, `test_enemy_expanded_latches_through_fow`, `test_enemy_expanded_from_natural_townhall_alone`, `test_ling_rush_skips_drone_goals_when_enemy_expanded`, `test_fe_flood_fights_defenders_not_only_townhall` |
| L25 | `ling_flood_expanded` / `flood_expanded` at enemy natural with defending army visible | Hard-target combat units (return-fire / focus); then workers; then the expansion building. Do **not** reuse 1-base worker-dive micro that only a-moves the TH | Chew Nexus/Hatch while Zealots/Marines/Queens delete lings one-by-one; abort-flee the FE flood like a 1-base dive | `test_fe_flood_fights_defenders_not_only_townhall`, `test_fe_flood_razes_empty_natural_when_no_army` |
| L26 | FE natural townhall / buildings wiped; `enemy_expanded` still latched; main still stands | Continue flood into the **main** (`ling_flood_continue_main`) — raze main buildings / workers; do not a-move the empty natural forever | Camp the empty expo pad after killing the FE | `test_ling_flood_continues_to_main_after_fe_cleared`, `test_fe_flood_continues_to_main_buildings_after_natural_wiped` |
| L6 | Light screen (e.g. 2 Marines) | Keep worker dive | Tip-split | `test_ling_runby_keeps_diving_vs_two_marines` |
| L7 | After eco switch, leftover lings, not crushed | Still use L1–L3 (ling_runby) | Park 2+ramp tip with no dive when no hard defense | `test_kernel_roach_transition_keeps_ling_dive_until_crushed`, `test_post_expand_switch_keeps_ling_dive_not_tip_home` |
| L8 | army_crushed | Drop ling_runby worker-pressure; normal gates | Keep force_forward after crush | `test_kernel_roach_transition_keeps_ling_dive_until_crushed` (crushed half) |
| L18 | Roach ball / upgrades while ling run-by / leftover dive active | **Only Zerglings** tip/rest-forward or `force_forward` dive; **Roaches stay home** (park on own main ramp when safe) — never tip/rest run-by. If home / ramp is **raided**, home-guard Roaches **attack** (no move soft-lock) | Roaches join the ling counter-attack; Roaches move-only while Adepts kill them at home | `test_runby_keeps_roaches_on_home_ramp`, `test_force_forward_keeps_roaches_on_home_ramp`, `test_runby_home_guard_roaches_attack_when_base_raided`, `test_force_forward_home_guard_roaches_attack_when_raided` |
| L19 | Glial + Burrow + Tunneling Claws **done**, ≥20 Roaches | Drop `ling_runby`; **full-army** `PUSH_MAIN` (`engage_army=True`) — Roaches leave home with the wave | Stay in tip/rest forever; attack at 20 Roaches before upgrades; only tip lings while Roaches idle home | `test_kernel_roach_transition_push_after_upgrades`, `test_kernel_roach_transition_keeps_runby_before_upgrades` |
| L20 | Attack gate open (**≥40 Roaches** on contain, or supply-blocked ≥20 Roaches / L19 upgrades) **and** unprotected enemy expo visible | Full-army `PUSH_MAIN` (`engage_army=True`) — **beats** tip-12; combat **all-in**; **latch** `roach_push_latched` until Roaches &lt; 8 so ready-count / home-defend flicker cannot flip back to tip-12 | Tip-12 forever while maxed; **oscillate** PUSH ↔ tip-12 with no Lings left and throw the maxed win | `test_attack_gate_beats_unprotected_expo_harass`, `test_attack_gate_timing_push_beats_expo_when_weaker`, `test_kernel_contain_attack_gate_at_40_roaches`, `test_kernel_contain_attack_gate_when_supply_blocked`, `test_kernel_roach_push_latch_survives_roach_dip`, `test_kernel_roach_push_latch_clears_when_wiped`, `test_engage_army_true_starts_roach_all_in` |
| L21 | `TUNNELINGCLAWS` researched; Roach HP &lt; ~20% on ATTACK / all-in march | Burrow (`BURROWDOWN_ROACH`) + fall back ~5 behind own lines; stay burrowed until ~90% HP; unburrow and rejoin (repeat until death). Micro in `StubCombatController._handle_retreat` | Walk home on creep with Claws done; never burrow while low; leave burrowed forever after heal | `test_low_hp_roach_burrows_instead_of_walking_home`, `test_burrowed_roach_unburrows_when_healed`, `test_burrow_cycle_repeats_after_rejoin`, `test_without_tunneling_claws_still_walks_home` |
| L22 | Full-army push / all-in; enemy main townhall still up (expo also visible) | Raze **main** first (townhall / main buildings); latch `enemy_main_cleared` only with pack **in vision** of empty start; **then** mop expos | Siege natural / third first; fog-latch mop while main still stands; tip 20+ from start “clears” main | `test_all_in_prefers_main_townhall_over_closer_natural`, `test_no_latch_when_pack_outside_main_vision`, `test_no_latch_while_other_enemy_townhall_visible` |
| L23 | `enemy_main_cleared`; no enemy buildings visible | Keep mopping until win: visit **every** enemy expansion **including the enemy main** (rebuilds), tip vision clears a pad; then **midpoints between** expansions; then restart — never camp one empty expo. With enough army, split into **2–3 search wings** on distinct pads (faster cleanup) | Sit forever on the first empty natural; skip re-checking the main; keep the whole army as one ball on a single pad; require full-pack centroid before advancing; stop after one sweep | `test_mop_advances_after_tip_arrives_at_empty_expo`, `test_waypoints_skip_checked_then_gaps_then_restart`, `test_waypoints_natural_first_skip_own_include_enemy_main`, `test_tip_unit_reaches_waypoint_without_centroid`, `test_inter_expansion_midpoints_between_pads`, `test_mop_search_group_count_scales_with_army`, `test_assign_mop_search_groups_splits_across_waypoints`, `test_mop_splits_into_multiple_search_wings` |
| L24 | `enemy_main_cleared`; enemy buildings already in vision (OL / army) | **Raze known buildings first**; only resume expansion / gap search when none remain visible | Keep sweeping empty pads while a hatch/pylon is already detected elsewhere; pin siege objective to the search waypoint | `test_known_building_beats_search_waypoint_while_mopping`, `test_mop_up_prefers_known_building_over_search_waypoint`, `test_hidden_base_sighted_resumes_siege_focus` |

## Conflict priority (highest wins)

1. Home under attack — **except** latched **L3** run-by peel (keep tip/rest forward; do not recall)  
2. Enemy main cleared → mop-up (**L24** known buildings first, then **L23** expos / gaps until win)  
3. **L5 / L25 / L26** enemy expanded → flood, **fight FE defenders**, then **continue into main** when FE is empty (overrides anti-ling peel / TH-only chew / camp empty pad)  
4. **L3 / L27 / L29** 1-base hard anti-ling / ZvZ ling parity / Queen+drones with &lt;12 Lings → run-by peel (overrides “we already arrived / want more drones” **and** home recall while peel latched)  
4b. **L30** spy Roach Warren → `roach_transition` immediately (eco; does not by itself cancel an FE flood)  
5. **L11** chase into staging → flee or surround lone melee (overrides idle park `move`)  
6. **L17** no dive before move-out confirmed (overrides “path looks clear, go now”)  
7. **L12** combatants on rest→main corridor → no worker dive through them  
8. **L13** hard anti-ling in main / tiny rest / dive abort on pack → no suicide dive  
9. **L15 / L16 / L10** rest near main, off leave path (overrides mid-map park and on-path skim)  
10. **L18** Roaches home during run-by (overrides “all army follows ling run-by”) — but a **home/ramp raid** still forces home-guard to fight (overrides park `move`)  
11. **L19** upgrades done → full-army push (overrides leftover-ling tip/rest)  
12. **L20** attack gate open → full push (overrides tip-12 expo / tip-2 contain)  
13. **L22** destroy main before map mop (overrides nearest-expo sticky / fog latch)  
14. **L24** raze already-detected buildings before map search (overrides empty-pad mop target)  
15. **L23** keep mopping expos **+ enemy main** → inter-expansion gaps → restart; split into 2–3 wings when the army is large (overrides sit-on-one-pad / single-ball cohesion freeze)  
16. **L21** Claws burrow-heal on the march (overrides creep walk-home soft-retreat for Roaches) — still **not** while defending a home raid  
17. **L14** tip at natural (overrides “pull tip toward rest for safety”)  
18. **L28 / L31** clear enemy combat (Lings / Marines / …) before workers (overrides worker-harass greed mid-trade)  
19. **L1/L2** clean worker dive when not in run-by peel  

## Replay analyzer flags

| Flag | Scenario | Meaning |
|------|----------|---------|
| `chat_tip12_blocks_roach_push` | L20 | Chat shows tip ≥12 expo harass while ≥20 Roaches and/or Glial/Claws already done |
| `home_guard_move_soft_lock` | L18 | Home/ramp raid with Roaches issuing move-only orders (not attack / burrow) |
| `tunneling_claws_unused` | L21 | Claws researched, Roaches take fight damage, never see `ROACHBURROWED` |

Tool: [`tools/analyze_teacher_replay.py`](../../tools/analyze_teacher_replay.py).

## How to change behavior safely

- Prefer **new scenario row + new test** over editing a shared flag that several rows share.
- If two chat requests conflict (e.g. “kill drones even with Zealot” vs “never fight Zealot”), resolve here first; do not encode both latches in code.
- `AGENTS.md` should **link** here, not duplicate a competing paragraph.
- **Do not** “simplify” by diving whenever staging→main is geometrically clear — that re-introduced suicide into the main (owner: wait for move-out).
- New combat intent that should show in loss reports → add chat (if useful) **and** an analyzer flag/test in the same change.
