# AGENTS.md — Technical Reference for AI Assistants

This file contains internal wiring rules, contracts, and conventions for the SC2 Unit Control Agent codebase. It is intended for AI coding assistants (Cursor, Copilot, etc.) working on this project.

For a human-oriented overview, see [README.md](README.md). When talking to a human, spell out and briefly explain every reinforcement-learning term and formula; do not use unexplained acronyms. Same for Teacher short forms (**long-distance mining** not bare “LD”, **EXPAND_BANK**, scenario IDs like E3/L22 only after a plain gloss). This is a general communication rule, not a list of specific terms. Docs may keep short forms after a glossary (e.g. [`ECONOMY.md`](src/teacher/ECONOMY.md) E1–E4 terms table).

**Important:** The `original` architecture (`agent_architecture: "original"`, `config/`, `train/train_pipeline.py`, `SC2Bot`) is **deprecated** and will be removed. All new development targets the **`universal`** architecture (`agent_architecture: "universal"`, `config_universal/`, `train/async_train_universal.py`, `SC2BotUniversal`). When making changes, focus exclusively on the universal path unless explicitly asked to modify legacy code.

---

## Training device — GPU only (mandatory)

All policy **training and inference** must run on **CUDA**. This applies to the async **collector**, **learner**, CTF **opponent** models, and sync universal training.

| Rule | Detail |
|------|--------|
| **Default** | `training.device: auto` → `cuda:0` via `src/utils/training_device.resolve_training_device` |
| **Never CPU for models** | Do not set `training.device: cpu`, `SC2_TRAINING_DEVICE=cpu`, `collector_device: cpu`, or `SC2_COLLECTOR_DEVICE=cpu`. Do not add CPU fallbacks when CUDA is missing — **fail loudly** instead. |
| **Single device** | Collector and learner use the **same** GPU device. Do not split collector onto CPU “to save VRAM”. |
| **Opponent** | `resolve_opponent_device` also requires CUDA. |
| **Allowed host copies** | `.cpu().numpy()` when writing rollout buffers, IPC payloads, or loading checkpoint bytes is fine — that is storage marshalling, not running the policy on CPU. |

If VRAM is tight, tune `num_envs`, `n_steps`, `batch_size`, or model size — do not move the policy to CPU.

---

## PPO training metrics (read this before interpreting TensorBoard)

Async CTF/scenario training uses **PPO** (Proximal Policy Optimization) in `MaskableRecurrentPPO`. Two networks share a body:

| Name | What it outputs | Role |
|------|-----------------|------|
| **Policy** (actor) | A distribution over actions (command + spatial cell, plus squad pointer bits) | Chooses what to do |
| **Value function** (**VF**, critic) | A scalar \(V(s)\): expected remaining discounted return from observation \(s\) | Baseline for credit assignment; not the thing that “plays” |

**Return** \(G_t\) is the discounted sum of future rewards from time \(t\): \(G_t = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots\) with \(\gamma\) from YAML (`model.gamma`, often `0.995`). The VF is trained to predict \(G_t\). This repo uses **GAE** (Generalized Advantage Estimation) to form **advantages** \(A_t \approx G_t - V(s_t)\) (how much better/worse the step was than the VF expected). PPO then increases the probability of actions with \(A_t > 0\) and decreases the others, but only inside a **clip range** (usually \(0.2\)) so one update cannot swing the policy too far.

**How `train/explained_variance` is computed here** (`src/agent/maskable_recurrent_ppo.py`): after the PPO update, the logger compares the **rollout-time** VF predictions stored in the buffer (`values`) to the GAE **returns**, on steps where `policy_active` is true:

\[
\text{explained variance} = 1 - \frac{\mathrm{Var}(G - V)}{\mathrm{Var}(G)}
\]

| Value | Meaning |
|-------|---------|
| **1.0** | \(V\) matches returns perfectly |
| **0.0** | \(V\) is no better than predicting the mean return |
| **negative** | \(V\) is worse than the mean (anti-correlated or huge residuals) |

This metric is **not** “quality of the last gradient step.” It asks: *did yesterday’s VF predict this rollout’s returns?* A ceiling around **0.5–0.7** is normal for CTF self-play. Do not chase 0.9.

**Why CTF explained variance tops out and can fall**

- **Self-play.** The opponent is a copy of the same policy (`_sync_opponent_model`). Every hot-swap moves the return distribution; the VF is always a step behind.
- **Two MDPs in one buffer.** `env.alternate_trainee_race: true` mixes e.g. Thor-as-trainee and Void Ray-as-trainee. One VF cannot fit both return scales perfectly.
- **HP shaping dominates.** Attack-role reward credits **any** drop in enemy army HP (`calculate_squad_step_reward`): \(\Delta\mathrm{HP}_\text{enemy} \times\) `damage_reward` (often `0.2`). Win/loss (`win_reward` ~7.5, `loss_penalty` ~−5) is small next to hundreds of HP. The VF can learn “big HP swings” and still miss who won.
- **Long noisy fights.** \(\gamma = 0.995\) over ~100–160 steps: small fight-order differences explode into return variance.
- **Few PPO epochs.** Typical `n_epochs: 2` underfits each buffer on purpose (better for the policy, worse for this metric).

Typical curve: EV **rises** while outcomes are stereotyped (weak/idle opponent), then **sags** as both sides actually fight. That sag is expected, not a broken learner.

**God-mode attack targeting (P1 client, P2 army)**

All orders go out as player 1. After `debug_control_enemy`, a P2 unit that hard-targets `bot.enemy_units` is targeting **its own army**. The engine may **accept** that (P2 looks like an enemy to P1) → opponent friendly-fire. Attack-role reward still pays `damage_reward` on that HP loss, so `rollout/ep_rew_mean` is inflated (on the order of \(0.2 \times\) self-damage HP, often ~100 points) and EV looks better because self-damage is easy to predict. Hostiles for `issue_attack_at_point` must be filtered by **`owner_id != caster.owner_id`**, not by `units` vs `enemy_units` alliance buckets (`src/utils/unit_feature_helpers.py`). Empty-cell P2 still **attack-moves** (most clicks miss a unit center; `move` made P2 walk through fights and collapsed returns).

**TensorBoard tags (async universal/squad)**

| Tag | What it is | Healthy | Alarm |
|-----|------------|---------|--------|
| `rollout/ep_rew_mean` | Mean **episode** return (sum of per-step rewards until `done`), last ~100 episodes | Slow drift OK; a one-time drop after a reward/MDP fix can be the fake HP coming out | Collapse with `rollout_log_prob_abs_err` ≫ 0 |
| `train/explained_variance` | Formula above | Oscillates ~0.1–0.8; mean ~0.5–0.7 | Stuck **negative** for many rollouts, or a crash to ~−1 with a log-prob mismatch |
| `train/approx_kl` | Mean KL (Kullback–Leibler) from the **old** policy to the **new** one this update: how far the policy moved | ~0.001–0.02 after a run has settled | Persistent ≫ 0.1, or ~1–7 with `rollout_log_prob_abs_err` large (learner saw different obs than the collector) |
| `train/clip_fraction` | Fraction of PPO ratio clips (policy wanted to move more than `clip_range`) | A few percent once settled; a spike on the first update after resume/MDP change is OK | Stuck near 0.5+ |
| `train/rollout_log_prob_abs_err` | \(\lvert \log\pi_{\text{learner}}(a \mid s) - \log\pi_{\text{collector}}(a \mid s) \rvert\) | ~1e-4 | ≫ 1e-2 → shared-memory/obs disconnect (VF/policy training on zeros or a different tensor) |
| `train/rollout_policy_load_ok` | Learner loaded `rollout_policy.zip` for this buffer | 1 | 0 |
| `train/value_loss` | Mean squared error of the VF vs GAE returns (scale follows return magnitude; hundreds–thousands is normal when episode returns are ~200) | Tracks \(\mathrm{Var}(G)\), not “accuracy” | NaN / inf |
| `train/entropy_loss` | PPO logs **negative** entropy. More negative ⇒ **higher** entropy (more random actions). Squad action spaces are large, so ~−9 to −11 is typical, not a bug | Slow rise toward 0 = policy getting more peaked | Sudden jump with KL explosion |
| `time/fps` | `total_timesteps / wall_time` **of this learner process** | Ignore after resume: loading a 200k checkpoint into a new process yields a fake thousands-of-FPS spike that then decays | Not a throughput meter |
| `metrics/collector/instant_fps` | Env-steps in this rollout / rollout wall seconds (`n_steps * num_envs / sec`) | Compare like-for-like `num_envs` | — |

**Resume / two `tfevents` files.** A restart writes a **new** `events.out.tfevents.*` in the same log dir. TensorBoard overlays both: a discontinuity at the resume step is normal. `train/n_updates` resets with the new PPO object. Optimizer restore follows `resume_timesteps_from_save` (pipeline `CONTINUE_TRAINING`).

**Async IPC.** Collector and learner are separate processes. Large maps/tactical tensors live in named shared memory (`rollout_buffer: ram`, `AsyncSharedRamBuffer`). On Windows, attaching must **open** the collector’s mapping (`OpenFileMapping` + `MapViewOfFile`) with the byte size from metadata — not `mmap.mmap(-1, size, tagname=...)`, which can create a **new empty** segment (learner trains on zeros → KL/EV explode). After attach, `sample_mean` of the first timestep/env must match the collector fingerprint.

---

## Source of truth files

When making changes to observations, actions, or config wiring, always consult these files first:

| Area | File |
|------|------|
| Layer names and indices | `src/utils/layer_constants.py` |
| Cumulative config accumulation | `src/utils/config_manager.py` |
| Observation tensor construction | `src/transformers/observation_transformer.py` |
| Base environment and obs space | `train/envs/level_0_env.py` |
| Universal bot / action decoding | `src/sc2_bot_universal.py` |
| Universal action masking (flat mask, spatial policy behavior, combat command gating) | `src/sc2_bot_universal.py`, `src/level_7_bot.py` (`action_masks`), `src/agent/models/universal_recurrent_policy.py` (`_disable_spatial_mask`) |
| Combat bot actuation (`Level7Bot`, universal branch) | `src/level_7_bot.py` (`apply_action`) — must stay agent-faithful; see **Agent-faithful actuation** |
| Multi-unit beacon assignment (Level 3) | `src/level_3_bot.py`, `train/envs/level_3_env.py` |
| Network architecture | `src/agent/models/unit_control_network.py` |
| Universal curriculum | `config_universal/pipeline.yaml` |
| Teacher economy / army invariants | `src/teacher/ECONOMY.md`, `src/teacher/ARMY.md` |
| Teacher ling combat scenario matrix (regression source of truth) | `src/teacher/COMBAT_SCENARIOS.md` |
| Teacher gas mining scenario matrix (regression source of truth) | `src/teacher/GAS_SCENARIOS.md` |
| Teacher milestone pipelines | `src/teacher/milestones.py` |
| Teacher strategies (YAML) | `src/teacher/strategies/*.yaml` |
| Teacher replay combat analyzer (incl. chat intent) | `tools/analyze_teacher_replay.py` |

---

## Teacher bot — invariants vs strategy contracts

The scripted **Teacher** (`src/teacher/`, matrix under `artifacts/teacher_matrix/`) is a separate **Zerg** bot from the RL curriculum (Terran/Protoss Teacher stubs live in the economy/gas docs for later). Detail: `src/teacher/ECONOMY.md` (**layered**: all-race → race → strategy), `src/teacher/ARMY.md`, `src/teacher/COMBAT_SCENARIOS.md`, `src/teacher/GAS_SCENARIOS.md` (same layering), `src/teacher/milestones.py`, `src/teacher/strategies/*.yaml`.

**Strategy roles:** `ling_rush` = **main opening** (default matrix). `roach_transition` / `roach_contain` / `bane_transition` = **midgame transitions**. `roach_timing` = **future main** (do not treat transition phase-lock as its law until its section is filled). Never promote Roach-transition gas/expand rows into “all Zerg” or “all races” without an explicit doc move.

### Ladder matrix suite (mandatory pairing)

Orchestrator: [`tools/run_teacher_matrix.py`](tools/run_teacher_matrix.py) / `run_teacher_matrix.bat`. Regression: `tests/test_teacher_matrix.py` (`test_resolve_strategies_default_is_ling_rush_only`, `test_strategy_enemy_race_gates`, `test_resolve_ai_builds_excludes_randombuild`, `test_resolve_maps_default_is_ai_arena_season`).

**Default start = `ling_rush` only** (the sole top-level opening). `bane_transition` / `roach_transition` / `roach_contain` / `roach_timing` are **midgame transitions** switched into from `ling_rush` — never default matrix starts. **Default maps = current AI Arena season pool** (`AI_ARENA_SEASON_MAPS` in the orchestrator — not every file under `train/maps/ladder`). Shape: `ling_rush` × **all named AI builds** (Rush/Timing/Power/Macro/Air) × T/Z/P × **season maps** × 1 ≈ **105** games (7 maps × 5 builds × 3 races). Use `--strategies all` only to drill transition YAMLs as forced starts; `--ai-builds Timing` to shrink to one personality; `--maps all` only when you explicitly want the full local ladder directory.

When a midgame YAML **is** forced as a start, race gates (`_STRATEGY_ENEMY_RACES`, must stay aligned with `ling_rush.yaml` switches):

| Forced start | Enemy races | Notes |
|--------------|-------------|--------|
| `bane_transition` | **Terran only** | Never Zerg / Protoss |
| `roach_transition` | **Zerg + Protoss** | Never Terran |
| `roach_timing` | **Zerg + Protoss** | Never Terran |
| `roach_contain` | **Protoss only** | Empty-natural contain path |
| `ling_rush` | Terran + Zerg + Protoss | Default opening |

Also mandatory for matrix jobs:

| Rule | Detail |
|------|--------|
| **Default strategies** | `ling_rush` only — do **not** put transition YAMLs back in the default suite |
| **No `Random` race** | `resolve_races` drops it |
| **No `random` strategy** | Never a matrix starting BO |
| **No `RandomBuild`** | Default AI builds are **all named** personalities (Rush/Timing/Power/Macro/Air); never RandomBuild |
| **Season maps only** | Default `--maps` is the current AI Arena season pool (`AI_ARENA_SEASON_MAPS`); not all ~20 local ladder files. `--maps all` is opt-in |
| **Loss replay stem** | `{strategy}__{diff}__{race}__{ai_build}__{map}__r01.SC2Replay` — enemy AI build **must** appear in the filename |

Do **not** reintroduce “all YAMLs × T/Z/P” or “all local ladder maps” as the default. Changing default starts, race gates, or the season map list requires updating `DEFAULT_STRATEGIES` / `_STRATEGY_ENEMY_RACES` / `AI_ARENA_SEASON_MAPS`, the named tests above, and this section in the same change.

### Preserving behavior across chat sessions (mandatory)

Cross-session chat memory and long prose in this file are **not** enough. Fixes keep getting undone because a new request adds a latch that silently contradicts an older one (classic: “kill more drones” vs “never fight Zealots”).

**What sticks:** a **scenario row** (situation → must do / must not do) plus a **named pytest** that encodes it. That pair is the durable memory for future assistants.

| Rule | Detail |
|------|--------|
| **Scenario matrix owns combat intent** | Ling dive / run-by / flood / Brood Lord–air push / home Hydra AA / Siege Tank hold-dive / early drone militia branches live in [`src/teacher/COMBAT_SCENARIOS.md`](src/teacher/COMBAT_SCENARIOS.md) (**L1–L55**, incl. **L43** cloak/burrow Overseer, **L44** Hydra Den, **L49–L52** tanks, **L53** 2-base drone militia + post-raid mineral remine, **L54** post-crush defensive rebuild, **L55** ranged cooldown stutter-step vs combatants). |
| **Scenario matrix owns gas mining** | Quota / fill / trim / pull-off / cargo-return live in [`src/teacher/GAS_SCENARIOS.md`](src/teacher/GAS_SCENARIOS.md) (**layered** G-rows) + `tests/test_teacher_gas_scenarios.py`. Economy phase prose stays in `ECONOMY.md` but **must not** contradict a G-row. |
| **Late expand owns base count** | Zerg-general **E1–E8** (terms table + gas-hunger vs Hatch; **E2** = 2/field seat cap + long-distance surplus, never soft-overfill; **E6** = post-raid / crush drone+army rebuild before RESEARCH; **E7** = never float dual banks with idle spendable larva; **E8** = rebuild destroyed core tech while bases/drones remain) in [`ECONOMY.md`](src/teacher/ECONOMY.md) — not chat latches. Roach-transition phase lock is **strategy-specific**, not Zerg-general. |
| **Resolve conflicts in the matrix first** | If the user asks for something that fights an existing row, update or replace that row **and** its test, then change code. Never stack two opposing latches (`own_in_enemy_main` + anti-Zealot peel, “never 4th while inside” + “fill despite stale assigned”, etc.). |
| **Same change = docs + test + code** | Touching Teacher combat/eco/gas without updating the linked scenario/test is incomplete. |
| **Do not “optimize away” a row from chat alone** | A single play report is a hypothesis; check which scenario IDs it maps to before rewriting planner flags. |
| **AGENTS links, does not fork** | Keep strategy blurbs short here; point at `COMBAT_SCENARIOS.md` / `GAS_SCENARIOS.md` / `ARMY.md` so two docs cannot disagree. |

User-stated combat intent (keep aligned with scenario **L1–L5** / **L9–L10**): on 1-base, dive to **distract** workers; when Zealot/Adept/Roaches appear, **leave** and run-by — do not stay and win army fights; tip scouts + off-path pack; no ramp poke into ranged. Expanded enemy → **full-pack** ling flood + lings-only eco is the exception (**L5**).

### In-game chat is an analysis signal (extend it on purpose)

[`tools/analyze_teacher_replay.py`](tools/analyze_teacher_replay.py) reads **in-game chat** from Teacher replays and builds an intent timeline (`chat` in the JSON/MD report). Combat status and strategy switches already go through `TeacherBot.chat_send` (`format_combat_status_chat`, `switch → …`).

| Rule | Detail |
|------|--------|
| **Prefer chat over console for durable game intent** | Anything useful to diagnose a loss later (army mode, peel, dive, strategy switch, hard defense / crush / wall / timing wave / main cleared, nest/warren `no placement` / `no builder`, BO phase blocks like `block HATCHERY 3rd — …`, Baneling morph stalls) goes through `TeacherBot._intent_chat` / `TeacherExecutor._intent_warn` → `chat_send(..., team_only=True)`, **not** `logger.info` / `logger.warning` every frame. Console keeps smoke/startup/debug only. |
| **Keep lines parseable** | Follow the existing templates (`STRATEGY COMMAND at (x,y) … — reason`, `switch → name`, `no placement → BANELINGNEST`, `block HATCHERY 3rd — …`). If you add a new message kind, extend `parse_teacher_chat` / `diagnose_chat` **in the same change** and add a unit test. |
| **Debounce, do not spam** | Status lines should change when intent changes (combat ~2s; `_intent_warn` ~20s per identical message). Flooding chat or console hurts readability and analysis — a planner/executor mismatch that re-requests a blocked action must not log every frame. |
| **Analyzer flags are first-class** | Chat-derived flags (`chat_redive_after_runby`, `chat_missing_during_fights`, `chat_nest_placement_fail`, `chat_third_hatch_blocked`, `chat_baneling_morph_issued_zero`, `chat_roach_push_recalled_vs_air`, …) belong next to engagement flags; update `diagnose_chat` when adding new intent patterns. Economy/tech stalls too: `missing_gas_tech` (no nest/warren), `baneling_morph_stall` (nest + gas bank + army but **zero Banelings** ≥45s — morph ability path, not “eco fine”). Combat soft-locks: `force_forward_staging_soft_lock` (L32 Torches — early lings move-only under bio fire on the approach); `chat_roach_push_recalled_vs_air` (L34 Ultralove — Roach PUSH → home DEFEND vs Mutas). Add MD `_FLAG_HINTS` when introducing a new stall flag. |

Future assistants: when fixing Teacher combat/eco bugs, ask “would a short chat line make this visible in the replay report?” — if yes, add it.

### Cross-strategy invariants (careful: not every row is all-race)

Prefer the **layer map** in [`ECONOMY.md`](src/teacher/ECONOMY.md) / [`GAS_SCENARIOS.md`](src/teacher/GAS_SCENARIOS.md). This table is a short index only.

| Invariant | Scope | Detail |
|-----------|--------|--------|
| **Never stall the BO on “ready”** | Zerg general | **Started** buildings count as progress. **Upgrades:** RESEARCH stays primary until **finished**; while `PENDING`, larva → army. |
| **No army on the mineral line** | Zerg combat parking | Idle / home combat on **natural front** (2-base) or **main ramp** (1-base), never Hatch↔minerals. |
| **Cloak/burrow → Overseer + OL speed** | Zerg detection (**L43**) | Latch `enemy_cloak` (DT / Dark Shrine, Lurkers / Lurker Den, Ghost Academy, any cloaked/burrowed combat) → morph Overseers at **1 per 5** cloaked (floor 1) and keep them with the army; research Overlord speed once Lair is finished. |
| **Siege Tanks → OL speed + hold/dive** | Zerg vs Terran tanks (**L49–L52**) | Latch `enemy_siege_tanks`; research Overlord speed; park OLs on a vision ring; hold Lings/Banelings outside sieged range (surround); dive on unsiege with **no retreat**. |
| **Enemy air → home Hydra Den** | Zerg AA (**L44**) | Latch `enemy_air` (units or Starport / Stargate / Spire) → after Lair + minerals ≥ 500, build **Hydralisk Den** and train Hydras on `ling_rush` **and** midgame `roach_*` / `bane_transition`. Planner must not let army / Glial steal that macro. **L34** = do not stall the *push* mid-map waiting for AA — not “never tech Hydra at home.” See [`ARMY.md`](src/teacher/ARMY.md) + `tests/test_midgame_hydra_anti_air.py`. |
| **Local minerals = 2/field; surplus → long-distance** | Zerg mining (**E2**) | Seat cap = **patches × 2**. **Two-phase assign:** fill every local patch to 2 before distant enters the pool (never because minerals &lt; 300 alone). Prefer distant line **closest to any Hatch**; LD = plain gather. Never park under-saturated drones on the Hatch. **Unfinished Hatch ≠ local seats** — keep mining the ready main while an expo morphs. Isolated debug (no SC2): `python tools/debug_mining_assign.py`. [`ECONOMY.md`](src/teacher/ECONOMY.md) E2 + `tests/test_speed_mining_controller.py`. |
| **Spend the bank** | Zerg eco | Never float **both** minerals and gas (analyzer `floating_bank`). Post-Lair ``MINERAL_SATURATE`` soft-completes on stranded dual banks so Glial/Roaches unlock. **E7:** larva + supply that can buy army beats ordinary ``EXPAND_BANK`` / research-only / Queen frames — including **``ling_rush``** (no economy pipeline; compose boost + executor dump). [`ECONOMY.md`](src/teacher/ECONOMY.md) Layer 1/2. |
| **Rebuild destroyed tech** | Zerg eco (**E8**) | Pool / warren / nest / Lair / Hydra Den / evo **HAVE** reopen when wiped; missing core tech beats army + RESEARCH macros. Once-build locks must not invent pending after destroy. [`ECONOMY.md`](src/teacher/ECONOMY.md) E8. |
| **Depleted field → expand (E4)** | Zerg mining | Local field &lt; ~100 / empty → replacement Hatch beats drone-cap and contain 3rd-pre-ARMY_TECH (analyzer `depleted_no_expand`). |
| **Spend bank / larva (E5)** | Zerg eco | Floating minerals with larva → army (leave Lair/upgrade mineral reserve). Larva empty + bank → Hatch for more larva. ``expand_map`` must not starve TRAIN while larva sits. |
| **No buildings on mineral/gas paths** | Zerg general | Pool / nest / warren / evo / Hydra Den off Hatch↔minerals and Hatch↔geyser. Regression: `tests/test_teacher_pool_placement.py`, `tests/test_build_placement_retries.py`. |
| **Milestone lookahead does not jump** | Planner general | Immediate next milestone only. |
| **Gas quota 0 must clear workers** | Shared occupancy (**G5/G6**) | Pull off gas; carriers return cargo first. |
| **Critical drones → minerals only** | Shared / Zerg (**G19** / **E6**) | Ready drones &lt; 10 → gas=0 (beats post-warren fill); remine survivors; rebuild drones then army before upgrades. |
| **Gas hunger vs new Hatch** | All-race / Zerg general (ECONOMY Layer 1 + E3/E4) | Income crisis → Hatch over next geyser; else gas-hungry BO → geyser; else bank expand. **Not** “never Hatch until 2 extractors” as global law. |
| **Expand→saturate→warren phase lock** | **`roach_transition` / `roach_contain` only** | [`bo_phase.py`](src/teacher/bo_phase.py): `PRE_EXPAND`/`SATURATE` gas=0; warren then Roach ball; no 3rd until `ARMY_TECH` (contain). Executor 3rd-Hatch gate must match planner (**pending Lair** + burrowed Roaches count) — mismatch used to flood `block HATCHERY 3rd` every frame. See ECONOMY strategy section + gas **G7–G9 / G14–G15**. |
| **`max_extractors` is per strategy** | Per pipeline | Do not assume dual gas always. |
| **Mineral-bank dual gas** | Roach transitions (+ where a strategy opts in) | Minerals **> 500** unlocks another extractor; PRE_EXPAND/SATURATE still gas=0 (**G7**). |
| **Army planner owns modes** | Combat | YAML gates; planner chooses mode/target/`engage_army`. See `ARMY.md`. |

When changing Teacher behavior: update `ECONOMY.md` / `ARMY.md` / `COMBAT_SCENARIOS.md` / `GAS_SCENARIOS.md` in the same change, add or adjust the **named** regression test for every scenario row you touch, prefer planner/milestone contracts over more YAML `when:` luck. Chat instructions that conflict with an existing scenario row must be resolved in the matching matrix first (`COMBAT_SCENARIOS.md` or `GAS_SCENARIOS.md`) — do not stack opposing latches in code. Gas edits: run `pytest tests/test_teacher_gas_scenarios.py -q` before considering the change done.

### Strategy contract: `ling_rush` → `roach_transition`

Specific to the mid-game switch after the ling timing (not global Teacher law). Pipeline in `milestones.py` / `roach_transition.yaml`:

1. Pause at **~12 drones**, bank **300 minerals**, take the **natural** (0 gas while expanding).
2. Saturate to **`EXPAND_SATURATE_DRONES` (20)** total (gas stays **0** for the whole saturate) — not full 16/base.
3. **Roach Warren** (**150/0** on AI Arena / current LoTV), then open gas and mass **20 Roaches** (no Lair yet).
4. **Lair + full mineral saturation** (16 minerals / base, gas seats kept) — `MINERAL_SATURATE` before upgrades. **Second gas** is not a fixed BO step: whenever minerals **> 500** after warren, take the 2nd extractor and **+3** drones.
5. Research **Glial / Burrow / Tunneling Claws** while still training Roaches (upgrades win when affordable; Roaches spend slack).

| Contract | Detail |
|----------|--------|
| **Early ling scout** | Pool **≥6** Lings (more vs visible combat — **L32**), **gather in front of the enemy base**, then `force_forward` — never trickle 1–2 from home; Banelings join. Below **12** divers: **short worker poke** only (pull mining / kill lone bio) then fall back and wait for more (**L48**); **full SCV/drone commit only at ≥12** (**L1**). Mid-dive: **kill combat before workers** (Marines/bio before SCVs — **L31**; enemy Lings before drones — **L28**). If the **enemy expanded** (FE): **all** Lings flood the **natural** (no tip-2); **fight defenders first** then the expo (**L25**); when the FE is wiped **continue into main** (**L26**); **lings-only** compose (no drone rebuild); no roach/bane switch — scout counts townhall **instances** + latches (**L5**). On **1-base** Zealot/Adept/Roach ball **or ZvZ enemy Lings roughly as many as ours** (**L27**) **or Queen + nearby drones with &lt;12 own Lings** (**L29**): peel to run-by immediately (even mid mineral-line) — never stay to fight a defended main / equal ling army / under-manned Queen+drone ball. Spy enemy **Roach Warren** → **immediate** `roach_transition` (**L30**). Run-by: **2 tip** on **leave-path flanks** (ling sight of move-out, ≥30 from enemy main — never blend tip toward deep rest); **2 tip at enemy natural** (stay alive, scout); **rest** near main (≈28–55 out) **off leave path** (**L15/L16**); dive workers **only after they leave the enemy natural toward us** (**L17** — dive beats flee when the leaving ball brushes the pack); **Roaches never join run-by** — park in front of own natural when 2-base (main ramp on 1-base), **attack** if home/natural is raided (**L18**); after **Glial+Burrow+Claws** drop run-by and **full-army push** (**L19**). Source of truth: [`COMBAT_SCENARIOS.md`](src/teacher/COMBAT_SCENARIOS.md). Latched peel **overrides** `home_under_attack` recall (L3). No dive through mid-corridor balls (L12). No per-frame `move` soft-lock at the natural (L11). Tip must not poke ranged ramp (L9). Tip vision of leave: **L14**. Switch eco (`roach_contain` / `roach_transition` / bane). Kernel keeps `ling_runby` until crushed or upgrades done. **Source of truth:** [`src/teacher/COMBAT_SCENARIOS.md`](src/teacher/COMBAT_SCENARIOS.md) + named tests. |
| **Pre-expand drone pause** | Do not keep making drones past ~12 until the natural is started — bank for the Hatch. |
| **Expand before warren** | No Roach Warren until the natural is *started* **and** drones hit **`EXPAND_SATURATE_DRONES` (20)**. Lookahead must not jump to warren off a 1-base or mid-saturate drone count. |
| **Expand → minerals only** | Expand primary: **0 gas workers**. |
| **Minerals before gas / warren** | `SATURATE` is minerals-only (gas=0) to **20** drones. Warren is **150/0**; opening gas drones start in `WARREN` for upcoming Roaches — never bank gas mid-saturate. Once warren is *started*, `SATURATE` is DONE and phase stays `ROACH_BALL` even if the morphing drone dips below 20 — fill **3** visible gas-cycle drones. Cap stays at 20 through the Roach ball. Occupancy: [`GAS_SCENARIOS.md`](src/teacher/GAS_SCENARIOS.md) shared **G1–G6**; transition fill: **G7–G9 / G14–G15**. |
| **Full mineral sat after Lair** | After the 20-Roach ball and Lair: `MINERAL_SATURATE` fills **16 minerals / base** (+ gas seats) before Glial/Burrow/Claws. Dual gas stays filled. |
| **Second gas on mineral bank** | Minerals **> 500** → next extractor (+3 drones on rush eco). Sticky once latched / started; keep gas filled after warren (**G14**); after Lair scale toward **2 extractors / base** and fill all ready seats (**G15**); no gas-bleed while minerals stranded. Expand/saturate still gas=0. |
| **Bank expand / long-distance mining** | Zerg-general **E1–E4** + Layer 1 gas-hunger vs Hatch ([`ECONOMY.md`](src/teacher/ECONOMY.md)). Transition army-tech unlocks bank expand for this path; do not invent a global “2 extractors before every Hatch” gate. |
| **Stop ling production** | After the switch: no Zergling compose; larva waits for Roaches. |
| **20 Roaches before Lair** | Lair waits for the 20-Roach ball; dual gas is mineral-banked, not Roach-count gated. |
| **Attack after upgrades (L19/L20)** | Full-army push after **Glial + Burrow + Tunneling Claws** + ≥20 Roaches (contain **or** transition), or contain **≥40**, or **supply-blocked ≥20** on contain **and** transition (so a maxed ball does not HOLD at home through Claws). Gate beats tip-12 (**L20**); ≥20 Roaches also **bans** tip-12 while waiting (contain tip / HOLD). **Latch** until Roaches &lt;8 so push↔tip-12 cannot flicker; combat all-ins the ball. **L56:** ling-heavy packs (≤7 Roaches) **full-flood** unprotected expos — never tip-12 during a ZvT ling attack. Until the ball: leftover lings may run-by; **Roaches stay home** (L18). Claws burrow-heal micro is **L21**. Single-ball siege prefers **known expos over main** (**L22**); Brood Lord multiprong hits **all known bases at once** (**L36**, overrides L22); **known buildings before search** (**L24**); **lifted last buildings** are finished by Queens / AA (**L57**); keep mopping every expo **including enemy main** (rebuilds), then inter-expansion gaps, restart until win — split into **2–3 search wings** when the army is large (**L23**). Vs **Brood Lords / Mutas / enemy air** on the push: ignore Broodlings mid-map (**L33**), keep the army marching into bases — no mid-map AA stall and **no Roach-ball home recall** for Mutas the ground army cannot shoot (**L34**), flank or burrow-move without detectors (**L35/L38**), multi-base packs vs Brood Lords **or** Mutas (**L36**) with **Spore focus only in that mode** (**L37**). **Home Hydra Den** still opens when `enemy_air` is latched (**L44**) on roach/bane as well as `ling_rush`. — [`COMBAT_SCENARIOS.md`](src/teacher/COMBAT_SCENARIOS.md). |
| **Upgrades over army slack** | After Lair + full mineral sat: Glial → Burrow → Claws as primary when affordable **and the warren is free**; while an upgrade is researching, make Roaches; only after it **finishes** bank/start the next. |
| **Planner vs YAML** | While primary is `EXPAND`/`SATURATE`/`ROACH_BALL`, do not fall through to YAML lair. |

`roach_contain` shares the same early expand → mineral saturate → warren phase lock (`uses_expand_saturate_warren`); the **3rd** waits until after warren + 20 Roaches + Lair/`ARMY_TECH`, then masses toward 60 Roaches. Other strategies (`ling_rush` opening, `bane_transition`, …) keep their own contracts. **`bane_transition`:** gas trio + **natural first** → Baneling Nest → **Lair ASAP** (parallel Lings) → Hooks → second gas; attack when Hooks + ≥60 army (**L39**); tip-home until then (**L41**); rebuild when Ling+Baneling bodies &lt;10 unless superior (**L42**); emergency Banelings only pre-Hooks (**L40**); attack-gate Banelings all-in with Lings (**L45**); morph home Lings only (**L46**); Banelings focus Marine/Hellion/SCV (**L47**). See [`ECONOMY.md`](src/teacher/ECONOMY.md) bane section + [`GAS_SCENARIOS.md`](src/teacher/GAS_SCENARIOS.md) **G16–G18** + [`COMBAT_SCENARIOS.md`](src/teacher/COMBAT_SCENARIOS.md).

---

## Class hierarchy

### Environments

```
Level0Env (gym.Env)        — base: single unit, single target, obs space, config wiring
  └─ Level3Env             — multi-unit, multi-target (beacon collection)
       └─ Level7Env        — combat (attack actions)
```

### Bots

```
SC2Bot (BotAI)             — original architecture, base game logic
  └─ Level0Bot             — single-unit beacon collection
  └─ Level3Bot             — multi-unit beacon assignment and cycling
       └─ Level7Bot        — combat reward/observation extensions

SC2BotUniversal (BotAI)    — universal architecture, MultiDiscrete action decoding
```

### Key components

```
ObservationTransformer     — raw SC2 state → (C, H, W) tensor stacks
HierarchicalAgentSystem    — shared transformer + per-unit agent management
UnitControlNetwork         — CNN feature extractor (global + tactical streams → fused features)
```

---

## Shared code, inheritance, and refactoring discipline

Training environments and bots **inherit from each other** (see hierarchy above). The same methods are often **reused across levels** and **called from distant code** (vectorized env wrappers, async collectors, universal vs original policy paths, tests). A change that looks correct in one file can **silently break** another level or subsystem.

**Before changing a method on a base or shared class** (`Level0Env`, `Level3Bot`, `SC2Bot`, `reset_game_state`, reward helpers, observation builders, `ConfigManager` getters, rollout collection, etc.):

1. **Find every caller** — use search (e.g. ripgrep) for the method name, class name, and related hooks (`env_method`, `super()` overrides). Do not assume only one level uses it.
2. **Reason about subclasses** — overrides may depend on base behavior; changing the base can bypass or invert intent in `Level3Env` / `Level7Env` / `Level3Bot` / `Level7Bot` without a compile error.
3. **Run tests for all affected areas** — movement, multi-unit, combat, config accumulation, and any recurrent / vec-env tests tied to the change.

**When a fix would force awkward branching or risks breaking unrelated callers, prefer isolation over mutation:**

- **Override in the specific subclass** (`Level3Env` only, `Level7Bot` only) instead of widening `Level0Env` behavior.
- **Add a new helper or small module** with a clear name instead of overloading an existing function with new parameters or hidden global state.
- **Add a dedicated code path** (e.g. env flag, `agent_architecture` branch) rather than changing semantics for all architectures at once.

Default stance: **minimize blast radius**. Shared bases are contracts for the whole curriculum; treat edits there like API changes.

---

## ConfigManager — cumulative config accumulation

**Module:** `src/utils/config_manager.py`

The ConfigManager walks `pipeline.yaml`'s `levels` list in order and accumulates four additive properties. For a target level `L`:

1. Start from the **pipeline root** list (if present).
2. Walk levels in order, loading each `<level>.yaml`'s `env` section.
3. **Append** new items in order, **skip duplicates** (case-insensitive).
4. Stop when the walk reaches `L`.
5. If `L` is not in `pipeline.levels`, load `L.yaml` and merge on top.

| Getter | YAML key (under `env`) |
|--------|----------------------|
| `get_cumulative_active_layers(level)` | `active_layers` |
| `get_cumulative_active_tactical_layers(level)` | `active_tactical_layers` |
| `get_cumulative_action_heads(level)` | `action_heads` |
| `get_cumulative_categorical_heads(level)` | `categorical_heads` |

Lists are **union-in-order**, not per-level replacement. Adding a layer or head in a later level **never removes** earlier ones.

**Consumed by:** `Level0Env.__init__()` — calls all four getters, stores results in `training_conf` so bots and the `ObservationTransformer` see a single flat config dict.

---

## Observation layer ordering — CRITICAL CONTRACT

`active_layers` (global map) and `active_tactical_layers` (tactical map) are **independent** cumulative configs. They may contain different layer sets and different numbers of layers.

| Stream | Config key | Getter | Index mapping used for slicing |
|--------|-----------|--------|-------------------------------|
| Global 128×128 | `active_layers` | `get_cumulative_active_layers` | `LayerConstants.LAYERS` |
| Tactical 32×32 | `active_tactical_layers` | `get_cumulative_active_tactical_layers` | `LayerConstants.TACTICAL_LAYERS` |

### Ordering rules

1. **Config order IS channel order.** The `ObservationTransformer` slices channels in the exact order they appear in the accumulated list. No sorting or reordering is applied. Channel 0 = first entry, channel 1 = second, etc.
2. **Accumulation is append-only.** Each level can add new layer names; they are appended to the end. Duplicates are skipped. Layers are never removed.
3. **Existing channels never shift.** A channel at position N in an earlier level stays at position N in all subsequent levels. The network's learned weights for that channel remain valid across the curriculum.
4. **Levels that define no layers inherit everything.** If a level's YAML omits `active_layers` / `active_tactical_layers` (or the list is empty), it uses the accumulated list from prior levels, unchanged.

### Example pipeline accumulation

```
level_move_single_0:
  active_layers: [allied_density, enemy_density, terrain, objective, assignment]
  active_tactical_layers: [allied_density, enemy_density, objective, assignment, terrain]

level_move_multi_0 through level_move_multi_4:
  (no new layers → inherits same lists)

level_attack_0:
  active_layers: [allied_g_dps_base, enemy_g_dps_base, allied_health, enemy_health]
  active_tactical_layers: [allied_g_dps_base, enemy_g_dps_base, allied_health, enemy_health]

→ At level_attack_0, cumulative active_layers =
  [allied_density, enemy_density, terrain, objective, assignment,
   allied_g_dps_base, enemy_g_dps_base, allied_health, enemy_health]
  (channels 0-4 unchanged, channels 5-8 appended)
```

### When adding new layers

Only list **new** layer names in a level YAML. They get appended after all previously accumulated layers. Never redefine the full list.

If you add a new layer name, you must:
1. Add a string constant in `LayerConstants` (`src/utils/layer_constants.py`).
2. Add it to `LayerConstants.LAYERS` (and `TACTICAL_LAYERS` if applicable) with the next available index.
3. Implement the rendering logic in `ObservationTransformer._process_single_unit` or the relevant method.
4. Add the name to the appropriate level YAML under `active_layers` / `active_tactical_layers`.

---

## Observation construction flow

### Global map (128×128)

```
Bot._get_observation() → raw_obs dict
  → ObservationTransformer.transform(raw_obs)
    → allocates (NUM_LAYERS, 128, 128) buffer
    → renders all units/beacons/terrain into full buffer
    → slices to active_layers channels (config order)
    → returns {"map": (N, 128, 128), "command": (10,)}
```

### Tactical map (32×32, universal only)

```
Bot._get_observation() → raw_obs dict
  → ObservationTransformer.transform_tactical(raw_obs, active_unit)
    → allocates (NUM_TACTICAL_LAYERS, 32, 32) buffer
    → renders units/beacons within local crop around active_unit
    → slices to active_tactical_layers channels (config order)
    → returns (N_tactical, 32, 32)
```

### Key details

- `transform_tactical` temporarily overrides internal state (scale, offsets, crop, layer map) to render at tactical resolution, then restores.
- Both `transform` and `transform_tactical` use their respective config lists for slicing — they are independent.
- The `raw_obs` dict must include `high_level_command` for the command vector to be set correctly. Level-specific bots are responsible for including this field.

---

## UnitControlNetwork — spatial fusion architecture

The network processes three inputs:

- **`map`** (global, 128×128) → Global CNN trunk → AdaptiveAvgPool2d to 16×16
- **`tactical`** (32×32) → Tactical CNN → downsample to 16×16
- **`command`** (10,) → one-hot/embedding

The 16×16 outputs from both CNNs are:
1. **Concatenated** channel-wise → `_spatial_fused` (stashed for the SpatialDecoder)
2. **Global Average Pooled** separately, then concatenated with `command` → fed through Linear + ReasoningCore → `thought` features

The policy head uses `thought` for the command head and `_spatial_fused` + latent for the SpatialDecoder.

---

## Action space

### Universal architecture (`agent_architecture == "universal"`)

- **Space:** `MultiDiscrete([n_heads, spatial_res²])` where `spatial_res = 32`.
- `action[0]` = command/head index, `action[1]` = spatial cell on 32×32 grid.
- If `head_idx >= len(action_heads)`, it indexes into `categorical_heads` (no spatial target).
- `SC2BotUniversal` decodes head index → head name, spatial index → game coordinate.
- `UniversalRecurrentPolicy` disables masking on the spatial slice (shared spatial head assumption).

### Original architecture

- **Space:** `Discrete(len(action_heads) * grid_size² + len(categorical_heads))`.
- Flattened `(head, y, x)` with categoricals appended. Decoded by `SC2Bot`.

### action_heads vs categorical_heads

- **`action_heads`** — spatial heads needing a grid target (e.g. `move`, `attack`, `load`). Cumulative.
- **`categorical_heads`** — discrete toggles with no spatial target. Cumulative.

---

## Universal action masking

**Mask vector shape:** `action_masks()` returns a **single flat** `bool` array of length `FIXED_UNIVERSAL_COMMAND_DIM + 32*32` (64 + 1024), concatenated as `[command_slice | spatial_slice]`. This must match `MultiDiscrete.nvec` (`[64, 1024]`) for stacking in vectorized envs and for `MaskableRecurrentPPO`.

| Piece | Location | Behavior |
|--------|----------|----------|
| Base mask builder | `SC2BotUniversal.action_masks` | **Command slice:** `True` for the first `len(action_heads) + len(categorical_heads)` indices (pipeline-configured heads), `False` for padded `_unused` slots only. **Spatial slice:** all `True` (no pathing or guidance masking in the env mask). |
| Policy forward | `UniversalRecurrentPolicy._disable_spatial_mask` | When masks are passed into the policy, the **spatial tail is forced to all `True`** before sampling. Only **command** logits respect the env mask. **Reason:** one shared `SpatialDecoder` serves every head; per-head spatial masks would contradict that architecture. |
| Combat (Level 7, universal) | `Level7Bot.action_masks` | Same as `SC2BotUniversal.action_masks` (no extra attack / tactical-fovea command masking). |
| `action_heads` on bots | `SC2Bot.__init__` / `SC2BotUniversal.__init__` | **`training_conf['action_heads']` (flattened, cumulative) must win** over nested `env['action_heads']`. Per-level YAML only lists **new** heads to append; nested `env.action_heads` is not the full command list. If the bot used only the nested list, **policy `MultiDiscrete` indices and `apply_action` decoding would disagree** (silent combat bugs). |

**Tests:** `tests/test_sc2bot_action_heads_flattened_priority.py`, `tests/test_level_7_tactical_attack_mask.py`.

---

## CTF squad pointer architecture (`agent_architecture: "squad"`)

CTF levels override the pipeline default (`universal`) with **`agent_architecture: squad`** in each `ctf_level_*.yaml` / scenario / AoE YAML. Attack curriculum levels remain universal.

### Autoregressive action (AlphaStar-style)

Sampling order is **command → actors → terminal target / spatial**, not the older who→command→where layout:

| Piece | Shape / index | Role |
|-------|---------------|------|
| **Command** | index into cumulative `action_heads` (+ categoricals) | Chosen first; selects a **command mode** |
| **Actors** | `MultiDiscrete([2]*N_max)` Bernoulli pointer bits | Which allied units execute the order |
| **Terminal target** | one of `SQUAD_TARGET_SLOTS` = `N_max` allies + `MAX_SQUAD_ENEMIES` hostiles + **NULL** | Used by `heal_unit` / `load_unit` / `attack_unit` |
| **Spatial cell** | `32²` world cell | Used by move / `attack_local` / AoE / unload |

Command modes (`src/agent/squad_constants.py`): `CMD_MODE_SPATIAL`, `CMD_MODE_ALLY_TARGET` (`heal_unit`), `CMD_MODE_LOAD_TARGET` (`load_unit`), `CMD_MODE_ENEMY_TARGET` (`attack_unit`). Legality masks (`src/agent/squad_target_masks.py`) gate actors and target slots from the chosen command. PPO log-probs sum the autoregressive factors (`SquadRecurrentPolicy`).

Unit-pointer heads are **agent-faithful**: the order goes to the exact SC2 tag the policy selected (`_issue_heal_on_unit` / `_issue_load_on_unit` / `_issue_attack_on_unit`). There is no click-square heal or load (`heal_click_cells` / spatial `load_local` removed). At the universal→squad graft, `attack_unit` / `heal_unit` / `load_unit` command rows are seeded from spatial templates (`POINTER_COMMAND_ROW_TEMPLATES` / `seed_pointer_command_rows`).

### Observation / stepping contracts

| Topic | Contract |
|-------|----------|
| **WHO observation** | Per-unit `unit_scalars[N_max,F]` + `unit_mask[N_max]` (pointer keys; no per-unit tactical stack). Full scalar catalog declared once at **`ctf_level_01`** (includes `is_neuraled`, `is_structure`, `economic_value_norm`, and `hitpoints_total_norm`). Optional `enemy_scalars` / `enemy_mask` for terminal targets. `attack_unit` reserves one enemy slot for the visible objective pylon, then mobiles, then other structures. |
| **WHERE observation** | Global `map[C_g,128,128]` + `command[10]` + single hard-anchor `anchor_tactical[C_t,32,32]` (previous-step selection, or provisional first-alive) |
| **Action space** | `MultiDiscrete([2]*N_max + [64, SQUAD_TARGET_SLOTS, 1024])` — actor bits + command + target slot + spatial |
| **Selection** | Env resolves sigmoid/Bernoulli pointer via threshold + min/max clamp (`env.squad_selection`); stores hard `anchor_tag` for the next obs crop. `aoe_local` / `snipe` are hard-capped to **one** actor (highest pointer score) even if many bits are on. |
| **Local actions** | Spatial targets decode in **anchor unit frame** to one shared world `Point2`; unit-target commands bypass spatial decode |
| **Physics stepping** | **One trainee squad decision per env step**, paired with **one opponent squad** (same `region`) → one `client.step()` → one rollout row |
| **Recurrent** | LSTM/GRU resets on **episode done only** (`get_obs_focus_unit_tag` returns `-1`) |
| **Checkpoint graft** | CTF starts from the **last attack level** checkpoint (e.g. `models_universal/level_attack_5/final_model.zip`), **not** legacy CTF zips. Use `load_squad_checkpoint` / `graft_squad_policy_from_universal`. Fresh Adam on architecture switch. Squad `query_linear` must be **64+64+10** (global GAP + tactical GAP + command) so universal fusion weights remap. Only **`ctf_level_01`** sets `env.include_race: false` so that graft stays 138-wide; from the next CTF level onward race is on by default (`query_linear` in = **144**, with a trailing 6-dim race one-hot). |
| **Race obs (`include_race`)** | Optional Dict key `race` shape `(6,)` = `[own_T, own_Z, own_P, enemy_T, enemy_Z, enemy_P]` (perspective-relative). Not part of `command`. Defaults to **true** in `include_race_enabled` when omitted; only `ctf_level_01` opts out. Per-level YAML boolean (not ConfigManager-accumulated). |
| **Opponent** | Same `SquadRecurrentPolicy`; synced via `_sync_opponent_model` with squad graft path; opponent `predict` is stochastic |
| **Trainee vs spawn owners** | With `alternate_trainee_race`, SC2 spawn owners are **static** (first-seen race → player 1, every other race → player 2). The policy controls the pool whose `race` matches `get_trainee_race` for the episode — that pool may be player 2. Do **not** swap `debug_create_unit` owners across episodes (DirectX VRAM leak). `is_pool_trainee` is independent of `pool_player_id`. |
| **P2 observation frame** | Spawn owners stay frozen, so the trainee may be SC2 player 2. Allied vs enemy is still ownership (`perspective_unit_groups`). Maps, `x_norm`/`y_norm`, and spatial actions stay in **world coordinates** — the same frame as pre-leak-fix P1 of that race. CTF spawn is **region + attack/defend side**, not ladder home corners; a 180° rotate would move a P2 trainee off the cells the old P1 policy trained on. **Do not** rotate `anchor_tactical` (local crop is already world-egocentric). `PerspectiveTransformer.decode_world_spatial_idx` is a pass-through. |
| **Soft-reset cleanup** | Before `debug_kill`, uncloak/unburrow leftovers and **STOP** Mothership/Oracle cloaking fields (`train/envs/ctf/map_cleanup.py`). Extra `client.step` frames during reset are **not** training steps (`steps_count` unchanged). Prevents cloaked/burrowed units leaking into the next episode (wrong-race obs + DirectX VRAM). |

### Curriculum shape (two phases)

See `config_universal/pipeline.yaml`. **Phase 1** introduces every squad command (`attack_unit`, `heal_unit`, cloak, `aoe_local`, `load_unit`/`unload_local`) while the map stack stays close to the attack-5 graft, plus only the channels each action needs (HPS/creep, cloak, energy, cargo). Allied/enemy detection discs land with cloak at **`ctf_level_21`**. **Phase 2** adds detailed overlays (bio/mech, light/armored/massive, air DPS modifiers, splash, upgrades) and harder compositions. Actions accumulate and are never removed; unused commands are masked.

### Economic role rewards

Flat per-hit-point / flat kill bonuses are gone. Combat credit is **resource-weighted** (`src/agent/ctf_economic_rewards.py`):

\[
\mathrm{value} = (\mathrm{minerals} + w_{\mathrm{vespene}}\cdot\mathrm{vespene}) / \mathrm{norm}
\]

Damage pays the fraction of that value removed; a death pays only the value still standing (no double-count with prior damage). Attackers get a strong enemy-value reward and a smaller own-loss penalty; defenders get a heavier own-value penalty, scaled pylon penalty, and a **terminal** `defender_retained_value_bonus` (not a farmable per-step survival payout). Enemy-value credit for **both** roles is scaled by distance to the role objective (full inside the inner radius, linear falloff to `objective_credit_min_scale`). Own-loss penalties are never scaled. Temporary summons (Interceptors, Locusts, Broodlings, …) are excluded; transformed bodies (sieged tank, burrowed units) alias to the purchased type (`train/envs/ctf/game_data.py`).

**Key files:** `src/agent/squad_constants.py`, `src/agent/squad_selection.py`, `src/agent/squad_target_masks.py`, `src/transformers/squad_observation_builder.py`, `src/agent/models/squad_network.py`, `src/agent/models/squad_policy.py`, `src/agent/ctf_economic_rewards.py`, `train/envs/capture_the_flag_single_env.py` (`_async_step_squad_pointer`), `train/squad_pointer_rollout.py`.

**Tests:** `tests/test_squad_selection.py`, `tests/test_squad_observation_builder.py`, `tests/test_graft_squad_policy.py`, `tests/test_squad_action_masks.py`, `tests/test_squad_target_masks.py`, `tests/test_squad_autoregressive_policy.py`, `tests/test_ctf_unit_target_actuation.py`, `tests/test_ctf_economic_death_reward.py`, `tests/test_squad_pool_pairing.py`, `tests/test_ctf_squad_step.py`, `tests/test_ctf_map_cleanup.py`, `tests/test_ctf_opponent_spatial_flip.py`, `tests/test_squad_command_objective_roles.py`, `tests/test_ctf_perspective_obs_identity.py`.

---

## Agent-faithful actuation (universal) — no hidden “help”

**Principle:** What the policy outputs for a spatial head (command index + cell → world position) must become the **actual** StarCraft order target. The agent is supposed to **learn** targeting and motion from observations and rewards, not inherit a second, hidden decision layer that overrides or substitutes its chosen point or command semantics.

**Do not** (for `agent_architecture: "universal"`, in `apply_action` / actuation paths):

- Remap `attack` to a **different** target than the decoded world point (e.g. pick “nearest enemy to click,” or override with Hungarian / sticky combat assignment). Cell-local hard-target is allowed: if an enemy unit/building **center** lies in the clicked spatial cell, issue `unit.attack(that_unit)`; otherwise keep `unit.attack(Point2)` (same cell rule as heal/load).
- Similarly override `move` (or other spatial heads) to a manager-chosen position while still consuming the policy’s action as if it were honored.
- Add new “convenience” actuation that **replaces** the policy’s spatial choice with heuristics (assignment, closest unit, centroid, etc.) **without** the same choice being explicit in the observation and action space.

**Fine (not actuation overrides):**

- **Observations and rewards** may use assignments, distances to preferred objectives, or other structure—as long as that structure is either fixed by an explicit curriculum contract (see Level 3 beacon assignment) or clearly exposed so learning can account for it.
- **Pathability / legality** masking (invalid cells) may be enforced outside the universal env mask if you add an explicit curriculum mechanism; the default universal env mask does not gate spatial cells.
- **Command-head masking** in the default universal path only hides **unconfigured** padded command indices (`_unused`); configured heads from the pipeline are not masked by observation-derived heuristics.

**Regression intent:** Combat and micro levels must not quietly teach a different MDP than the one implied by `action_heads` and the spatial decoder. If you add actuation “help,” you are changing the effective action space without updating the policy or metrics.

---

## Level YAML structure

Each level file (e.g. `level_move_single_0.yaml`) has three top-level sections:

```yaml
training:
  training_steps: 2_000_000
  num_envs: 4
  n_steps: 4096
  batch_size: 1024
  learning_rate: 0.0003
  # ...

env:
  env_class: "Level3Env"       # which Gym env class to instantiate
  targets: 2
  max_steps: 200
  maps_dir: "train/maps/128x128"
  high_level_command: "scout"
  active_layers: [...]         # NEW layers to add (appended to accumulated)
  active_tactical_layers: [...] # NEW tactical layers to add
  action_heads: [...]          # NEW action heads to add
  rewards:
    success: 40.0
    step_penalty: -0.1
    distance_multiplier: 1.0

model:
  algorithm: "MaskableRecurrentPPO"
  policy: "CnnLstmPolicy"
  policy_kwargs:
    features_extractor_class: "src.agent.models.unit_control_network.UnitControlNetwork"
    features_extractor_kwargs:
      features_dim: 512
      thinking_steps: 3
    lstm_hidden_size: 512
```

`Level0Env` flattens `training` and `env` into a single `training_conf` dict consumed by bots and the transformer.

---

## Environment ↔ Bot ↔ Transformer wiring

| Level type | Env class | Bot class | Targets |
|-----------|-----------|-----------|---------|
| Single-unit move | `Level0Env` | `Level0Bot` / `SC2BotUniversal` | `Point2` beacons |
| Multi-unit move | `Level3Env` | `Level3Bot` | `Unit` beacons (player_id=1) |
| Combat | `Level7Env` | `Level7Bot` | `Unit` enemies |

### Level3Env / Level3Bot — unit-to-beacon assignment (CRITICAL CONTRACT)

This behavior is intentional for curriculum stability and credit assignment. **Do not “optimize” it away** by re-running global matching when beacons disappear.

| Rule | Details |
|------|---------|
| **When assignments are created** | Exactly **once per episode**, after spawn, in `Level3Bot.reset_game_state`: `self.current_assignments = self.get_optimal_assignments()`. |
| **Algorithm** | `get_optimal_assignments()` uses `scipy.optimize.linear_sum_assignment` (Hungarian) on unit–beacon distances. With `targets` units and `targets` beacons (verified at reset), the matching is **one-to-one**: each beacon tag appears at most once as a value in `current_assignments`. |
| **Frozen for the episode** | **Never** call `get_optimal_assignments()` mid-episode to **re-match remaining** units and beacons. Survivors **keep** their initial beacon tag until that beacon is collected or the pairing is cleaned up. |
| **When a beacon is collected** | `Level3Env._async_step` removes **only** the collecting unit’s entry from `current_assignments` after kill. Other units’ `unit_tag → beacon_tag` entries are **unchanged**. |
| **Stale pairing (beacon gone, unit still in dict)** | In `Level3Bot._get_observation`, if this unit’s assigned beacon no longer exists in the game, **only** `pop` that unit’s key from `current_assignments` (and reset its distance baseline). **Do not** run Hungarian on all remaining units to assign “leftover” beacons. |
| **Empty `current_assignments`** | Helpers such as `get_assigned_distances`, `check_collections`, and original-arch `action_masks` must **not** lazily refill via `get_optimal_assignments()` when the dict is empty mid-episode. Empty means “no pairing”; refilling would violate the frozen contract. |
| **Surplus units (`num_units > num_beacons`)** | `get_optimal_assignments()` still assigns extra units to **closest** beacon (many-to-one). Normal Level 3 episodes assert equal counts at spawn; do not rely on surplus behavior for standard multi-beacon levels. |

**Why this matters:** Re-running Hungarian after each collection changes every survivor’s designated beacon, observation `command_target`, and distance-shaping baseline. That contradicts the training assumption that each unit’s objective stays the **same beacon for the whole episode** (aside from completion/removal of that pair).

**Regression coverage:** `tests/test_level_3_assignment_logic.py::test_frozen_assignments_no_rehungarian_when_peer_beacon_missing` asserts that a missing peer beacon does not trigger a global re-match and that surviving units keep their original beacon in `command_target`.

### Level3Env — per-step reward attribution (and recurrent training)

| Piece | Behavior |
|-------|----------|
| **Who acts** | `Level3Env._async_step` uses `current_tag = active_unit_tags[current_unit_index]`, applies the action only to that unit, then one `client.step()`. |
| **Distance shaping** | `calculate_distance_reward(current_tag)` updates `previous_distances[current_tag]` only. No other unit’s baseline is touched on that env step. |
| **Collection / success** | `check_collections` buffers `pending_success_rewards[u_tag]` per collecting unit. The env pops **`pending_success_rewards.pop(current_tag, 0.0)`** so the success bonus is attributed on the **step where that unit is the actor** (may be a later step if another unit’s physics completed a pickup first — still the correct unit tag, not the wrong actor). |
| **RNN / GRU reset when cycling units** | One env step = one **different** unit’s egocentric observation. The shared policy must **not** carry LSTM hidden state from unit A into the forward pass for unit B. Envs expose `get_obs_focus_unit_tag()`; async collectors (`train/async_train_universal.py`) and `MaskableRecurrentPPO.collect_rollouts` OR **true episode starts** with **focal-unit change** so `episode_starts` resets the RNN whenever `obs_focus_unit_tag` changes. Level0 single-unit: stable tag → same behavior as before. |

### Important: `command_target` type differences

- **Single-unit levels (Level0Bot):** `command_target` is a `Point2` object. In `ObservationTransformer._draw_command_info`, this triggers the default branch which draws `COMMAND_OBJECTIVE` with radius `r=3`.
- **Multi-unit levels (Level3Bot):** `command_target` is a beacon `Unit` object. This triggers the `is_beacon` branch. The radius for `COMMAND_OBJECTIVE` must be explicitly set to `max(3, int(1.5 * scale))` to match the effective size from single-unit levels.
- **Combat levels (Level7Bot):** `command_target` is a `Point2` (enemy position). Same default branch as single-unit.

If beacon markers appear too small for the CNN to detect (especially after Global Average Pooling), check the radius logic in `_draw_command_info`.

---

## Common pitfalls

1. **Layer ordering:** Never apply `sorted()` to channel indices during slicing. Config list order = channel order. Sorting scrambles the semantic alignment.
2. **Beacon marker size:** Beacon `Unit` objects and `Point2` targets follow different code paths in `_draw_command_info`. Verify both produce appropriately sized markers on the `COMMAND_OBJECTIVE` layer.
3. **Missing `high_level_command`:** Level-specific bots must include `high_level_command` in `raw_obs`. Without it, the command vector defaults to index 0 regardless of config.
4. **`debug_show_map()` is a toggle:** Calling it twice re-enables fog of war. Guard with a flag if used in `reset_game_state`.
5. **Observation space changes:** When a new level adds layers/heads, `Level0Env.reset()` rebuilds the observation space. The model's feature extractor input channels must match.
6. **Level 3 assignment:** Do not add mid-episode `get_optimal_assignments()` calls (e.g. in `_get_observation` when a beacon disappears) to “rebalance” targets. See **Level3Env / Level3Bot — unit-to-beacon assignment (CRITICAL CONTRACT)** above.
7. **Level 3 + recurrent PPO:** If you change rollout collection, keep **LSTM/GRU resets on focal-unit change** in sync with `get_obs_focus_unit_tag()`. Dropping that OR turns multi-unit cycling into cross-contaminated hidden state and breaks learning.
8. **Inherited / shared methods:** Editing base env or bot methods without checking **all callers and subclasses** often breaks other levels. See **Shared code, inheritance, and refactoring discipline** above; when in doubt, **override locally** or **add isolated code** instead of changing shared behavior.
9. **Universal actuation overrides:** Do not reintroduce hidden retargeting of move/attack orders. See **Agent-faithful actuation (universal) — no hidden “help”** above.
10. **Nested `env.action_heads` vs cumulative list:** `Level0Env` writes the **full cumulative** `action_heads` onto `training_conf` at the root. Bots must **not** prefer `training_conf['env']['action_heads']` over that flattened list, or command indices from the policy will not match `apply_action`. See **Universal action masking** table row `action_heads` on bots.

---

## Testing

```bash
pytest
```

Key test files:
- `tests/test_additive_config.py` — ConfigManager accumulation correctness
- `tests/test_level_3_universal_architecture.py` — Level3 obs/action wiring
- `tests/test_level_3_assignment_logic.py` — Hungarian pairing, collection rules, **episode-frozen assignment** (no mid-episode global re-match)
- `tests/test_vec_env_focus.py` — `get_obs_focus_unit_tag` / `vec_env_obs_focus_tags` for recurrent resets when cycling units
- `tests/test_level_7_env.py` — Level7 combat env
- `tests/test_level_7_mask_mismatch.py` — action mask shape validation
- `tests/test_sc2bot_action_heads_flattened_priority.py` — cumulative `action_heads` on `SC2Bot` must beat nested `env` lists
- `tests/test_level_7_tactical_attack_mask.py` — Level 7 universal: attack heads not masked by tactical fovea; spatial tail all-`True`

---

## TDD best practices

**Every code change must include corresponding test updates.** When adding a feature, add tests that cover it. When fixing a bug, add a regression test that reproduces the bug and verifies the fix. When refactoring, ensure existing tests still pass and update any that relied on the old structure. Do not submit changes without tests — if existing tests break due to your change, fix them as part of the same change.

**Always run and validate tests before considering a feature complete.** After implementing a change, execute the relevant tests with `pytest` and confirm they pass. A feature is not done until its tests run green. If tests fail, diagnose and fix before moving on.

### 1. Always mock ConfigManager — never read real YAML in unit tests

Configs change frequently. Tests that open `config/level_2.yaml` or `config_universal/level_move_multi_0.yaml` and assert specific values (reward scalars, step counts, layer counts) **will break** every time the config is tuned.

**Do this:** Patch `ConfigManager` at the import site and return controlled values.

```python
from unittest.mock import patch, MagicMock

def test_env_obs_space():
    mock_cm = MagicMock()
    mock_cm.get_cumulative_active_layers.return_value = ["layer_a", "layer_b", "layer_c"]
    mock_cm.get_cumulative_active_tactical_layers.return_value = ["layer_a", "layer_b"]
    mock_cm.get_cumulative_action_heads.return_value = ["move"]
    mock_cm.get_cumulative_categorical_heads.return_value = []
    mock_cm.get_agent_architecture.return_value = "universal"
    mock_cm.get_level_config.return_value = {"env": {"rewards": {}}}

    with patch("train.envs.level_0_env.ConfigManager", return_value=mock_cm), \
         patch("train.envs.level_0_env.Level0Env._discover_maps", return_value=["map.SC2Map"]):
        env = Level0Env(training_conf={...})
        assert env.observation_space["map"].shape[0] == 3  # matches mock, not YAML
```

**Don't do this:**

```python
def test_config_values():
    cm = ConfigManager("config")
    cfg = cm.get_level_config("level_2")
    assert cfg["training"]["n_steps"] == 2048      # breaks when tuned
    assert cfg["env"]["rewards"]["success"] == 50.0  # breaks when tuned
```

### 2. Use `tmp_path` for ConfigManager accumulation tests

When testing `ConfigManager` itself (accumulation order, dedup, off-pipeline levels), create synthetic YAML files under pytest's `tmp_path`. This isolates the test from any real pipeline changes.

```python
def test_cumulative_layers(tmp_path):
    (tmp_path / "pipeline.yaml").write_text("levels: [lvl0, lvl1]")
    (tmp_path / "lvl0.yaml").write_text("env:\n  active_layers: [A, B]")
    (tmp_path / "lvl1.yaml").write_text("env:\n  active_layers: [C]")

    cm = ConfigManager(str(tmp_path))
    assert cm.get_cumulative_active_layers("lvl1") == ["a", "b", "c"]
```

### 3. Assert structural properties, not magic numbers

Tests should verify that components **agree with each other**, not that they match a hard-coded constant that mirrors the current config.

**Good — assert consistency:**

```python
assert env.observation_space["map"].shape[0] == len(env.active_layers)
assert env.action_space.n == len(env.action_heads) * grid_size ** 2 + len(env.categorical_heads)
assert mask.shape[0] == env.action_space.n
```

**Bad — assert a snapshot of today's config:**

```python
assert env.observation_space.shape[0] == 23      # why 23? breaks when layers change
assert env.action_space.n == 32768               # breaks when grid or heads change
assert np.array_equal(env.action_space.nvec, [2, 1024])  # breaks when heads change
```

If a test needs a specific number, derive it from the mock config that the test itself defines, not from the real pipeline.

### 4. Keep fixtures self-contained

Every test fixture should define its own complete `training_conf` with all values the code under test needs. Don't rely on defaults that come from real YAML files.

```python
@pytest.fixture
def mock_training_conf():
    return {
        "grid_size": 128,
        "max_steps": 100,
        "config_dir": "config_universal",
        "level_name": "test_level",
        "active_layers": ["allied_unit_density", "enemy_unit_density"],
        "active_tactical_layers": ["allied_unit_density", "enemy_unit_density"],
        "action_heads": ["move"],
        "categorical_heads": [],
        "agent_architecture": "universal",
        "high_level_command": 0,
        "rewards": {"success": 10.0, "step_penalty": -0.1},
        "env": {"targets": 1, "maps_dir": "train/maps/128x128"},
    }
```

### 5. Common mock stack for environment tests

Most env tests need the same set of patches. Use this pattern:

```python
with patch("train.envs.level_0_env.ConfigManager", return_value=mock_cm), \
     patch("train.envs.level_0_env.SC2Process"), \
     patch("train.envs.level_0_env.Client"), \
     patch("train.envs.level_0_env.Level0Env._discover_maps", return_value=["test.SC2Map"]):
    env = SomeEnv(training_conf=mock_training_conf)
```

Consider extracting this into a shared fixture if many test files need it.

### 6. Test behavior, not config values

Tests should answer questions like:
- "Does the reward function compute correctly given these inputs?" (mock the inputs)
- "Does the observation space shape match the configured layers?" (mock the layer list)
- "Does the action mask have the right length for this action space?" (mock the heads)

Tests should NOT answer:
- "Does level_2.yaml have gamma=0.995?" (config validation, not behavior)
- "Does the CTF pipeline produce exactly 23 layers?" (snapshot, not invariant)

### 7. Existing tests that need refactoring

These tests currently depend on real config files and are known to be brittle:

| Test file | Issue |
|-----------|-------|
| `test_config_reward.py` | Reads `config/level_2.yaml`, asserts exact reward values and hyperparams |
| `test_level_7_config.py` | Reads `config/level_7.yaml`, asserts exact env_class, unit types |
| `test_capture_the_flag_single_env.py` | Asserts `observation_space.shape[0] == 23` from real pipeline |
| `test_fix_ctf_space_mismatch.py` | Asserts `action_space.n == 32768` from real pipeline |
| `test_multi_client_config_integration.py` | Asserts `config_dir == "config"` |
| `test_action_mask_shape.py` | Constructs env with real `config_universal` pipeline, prints instead of asserts |

When touching these files, refactor them to use mocked configs.
