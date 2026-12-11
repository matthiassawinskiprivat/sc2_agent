# Teacher replay analyzer

`tools/analyze_teacher_replay.py` watches a Teacher loss replay and writes a combat report. Use the normal pass first. Use combat mode only for the fights that need unit-level detail.

## Normal pass

```bat
analyze_teacher_replay.bat replays\teacher_matrix\GAME.SC2Replay
```

or:

```bat
python tools/analyze_teacher_replay.py replays/teacher_matrix/GAME.SC2Replay
```

This writes `artifacts/teacher_matrix/combat/<stem>.json` and `<stem>.md`.

The normal report includes engagements with start and end times, army counts, hit-point losses, chat intent, supply, composition, and upgrades. `--detailed` also stores positions and orders about once per in-game second, plus map landmarks once.

## Static map crops

Each ladder map is stored once under `data/static_maps`. Reports name the map and give a crop command. They do not include the full map or the coarse overview.

Extract the current AI Arena season maps:

```bat
python tools/extract_static_map.py
```

Extract every local ladder map with `--maps all`.

Fetch a crop when terrain, height, ramps, cliffs, resources, rocks, or blockers matter for a position:

```bat
python tools/map_crop.py --map TorchesAIE_v4 --center 113,141 --radius 16
python tools/map_crop.py --map TorchesAIE_v4 --box 100,130,130,160
```

Overlay units from a detailed report or a combat recording at one time:

```bat
python tools/map_crop.py --map TorchesAIE_v4 --center 113,141 --radius 16 --overlay artifacts/teacher_matrix/combat/GAME.json --at 02:15
```

Point queries:

```bat
python tools/map_crop.py --map TorchesAIE_v4 --query point --at-point 113,141
python tools/map_crop.py --map TorchesAIE_v4 --query height-diff --from-point 113,141 --to-point 124.5,121.5
python tools/map_crop.py --map TorchesAIE_v4 --path-check --from-point 113,141 --to-point 124.5,121.5
```

`--query` also accepts `height`, `pathable`, `nearest-ramp`, and `height-level`. `--overview` prints the stored coarse sheet. Keep that sheet out of reports.

The catalog records pathing, height, placement, starts, expansions, ramps, cliff edges, Reaper and Colossus jump cliffs, chokes, minerals, geysers, destructible rocks, vision blockers, watchtowers, and other neutral objects. A mineral or geyser belongs to an expansion only when it is part of that base's mining group. Isolated minerals used as blockers stay unassigned. Remaining minerals, standing rocks, watchtower ownership, vision, and creep stay in the replay.

## When to use economy mode

Use economy mode after the normal report shows an economy problem: idle workers, unproductive workers, a floating bank, stalled mineral or gas income, a depleted field without an expand, surplus workers, or gas workers bouncing between extractors.

`--economy` with no window records the whole game. Limit the recording with `--economy-start` and `--economy-end`, or repeat `--economy-window START-END`. Times are seconds or `mm:ss`.

```bat
python tools/analyze_teacher_replay.py replays/teacher_matrix/GAME.SC2Replay --economy
python tools/analyze_teacher_replay.py replays/teacher_matrix/GAME.SC2Replay --economy --economy-start 04:00 --economy-end 06:30
python tools/analyze_teacher_replay.py replays/teacher_matrix/GAME.SC2Replay --economy-window 04:00-06:30 --economy-window 08:00-09:00
```

Economy mode samples about every 8 game loops and writes `{stem}.economy.json`. The markdown report adds income, saturation by base, gas workers per extractor, remaining minerals and gas at the start and end, and stuck-worker periods. It does not print every worker row.

Each sample stores the mineral and gas banks, supply, mineral and gas income per minute, worker counts, per-base saturation, remaining amount in each mineral patch and extractor, and each worker's activity, cargo, carried amount, and harvest target. A speed-mining move keeps the last harvest target, so that worker still counts as mining. Carried amount is 5 for normal minerals, 7 for high-yield minerals, and 4 for gas.

A worker is marked stuck when one of these lasts several seconds: carrying without returning, returning with nothing carried, gathering with no cargo and no change in the target amount, waiting outside a full extractor, or standing idle beside a mineral patch or extractor.

## When to use combat mode

Use combat mode after the normal report shows a heavy army loss. Those fights are listed under **Heavy army losses**, with a suggested command.

A fight counts as a heavy army loss when any of these is true:

- own hit points lost are at least 200
- the army shrinks by at least 6 and own hit points lost are at least 80
- at least 6 units started the fight, at most half remain, and own hit points lost are at least 80

Combat mode records about every 4 game loops, only inside the selected windows, so the report stays limited to the fights being diagnosed.

## Combat mode

Record every heavy-loss fight from the normal report:

```bat
python tools/analyze_teacher_replay.py replays/teacher_matrix/GAME.SC2Replay --combat --from-report artifacts/teacher_matrix/combat/GAME.json
```

Record one engagement by its number in the normal report:

```bat
python tools/analyze_teacher_replay.py replays/teacher_matrix/GAME.SC2Replay --combat --from-report artifacts/teacher_matrix/combat/GAME.json --combat-engagement 3
```

Record explicit windows. Times are in-game seconds or `mm:ss`. Repeat `--combat-window` for several fights:

```bat
python tools/analyze_teacher_replay.py replays/teacher_matrix/GAME.SC2Replay --combat-start 02:05 --combat-end 02:40
python tools/analyze_teacher_replay.py replays/teacher_matrix/GAME.SC2Replay --combat-window 02:05-02:40 --combat-window 05:10-05:40
```

`--combat` with no window records every contact window plus a 4 second tail. Prefer explicit windows or `--from-report` when the replay is long.

Combat mode writes the normal report again, plus `<stem>.combat.json` with the dense frames. The markdown report adds a per-second summary and the units that disappeared.

## What combat mode records

For our army, our workers, our static defense, visible enemy units, and visible enemy buildings:

- tag, type, side, position, facing, and orders
- health, maximum health, shields, and maximum shields
- energy and maximum energy
- weapon cooldown and whether the weapon is ready
- cloak state, cloaked, revealed, and burrowed
- flying, visible, hallucination, and detector
- attacking, moving, idle, and engaged target tag
- armor and attack range
- active buffs
- detection range, radar range, and whether the unit is powered
- cargo used and passenger tags
- siege state for a sieged tank, a defender-mode Liberator, or a burrowed Widow Mine

Each combat frame also stores map effects with name, owner, alliance, radius, and positions. That includes Corrosive Bile, Scanner Sweep, Psi Storm, Guardian Shield, Temporal Field, Thermal Lance, nuclear strike, Blinding Cloud, Lurker spines, Liberator siege zones, and the unit effects Force Field, KD8 Charge, and Parasitic Bomb.

Defender-mode Liberators are stored with their own position and the nearest siege-zone positions and radius.

Observed power sources are stored with position, radius, and the powering unit tag.

Enemy attack, armor, and shield upgrade levels are not stored on each unit. Combat mode records the first time each enemy upgrade level is seen on a visible unit, including Combat Shield when a Marine has 55 maximum health. Those detection times are listed in the report and in `enemy_upgrade_detections` in the combat recording.

A unit missing from the next frame is listed as disappeared, with its last health and position. It may have died or left vision.

## Suggested workflow

1. Run the normal analysis on the loss replay.
2. Read **Engagements** and **Heavy army losses**.
3. If a heavy loss needs a cause, run combat mode on those windows.
4. Use health, cooldown, cloak, burrow, energy, orders, effects, Liberator siege zones, and disappearances to see why the army died.
