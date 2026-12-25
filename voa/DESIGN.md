# VOA Search-and-Rescue: Design Decisions

Last updated 2026-12-10. For the research question and the schedule see `Project_Plan.md`.

> **Where experiments run (changed 2026-12-03):** policies are compared in the **offline benchmark** (`voa/benchmark/`). It plays whole episodes in plain Python with the **real planners**, on the same generated worlds as Gazebo, and its truth (`truth_sim.py`) is separate from the planners' imagination. **Gazebo** (later the lab) is the final check. This reverses the 2026-11-19 decision of "no 2D testbench": Gazebo runs about in real time, which is far too slow for the number of episodes the experiments need. How to run tests: `voa/benchmark/Run_Tests&Visualize.md`.

> **Rebuilt 2026-12-22.** The VM with the project was deleted. Sections 1-8 are the recovered text of 2026-12-10; section 9 says what the rebuilt code does differently, and wins where they disagree.

---

## 1. Reality vs. imagination

| | Reality | Imagination |
|---|---|---|
| Where | Gazebo + ROS 2 (Nav2, SLAM); or the offline benchmark's truth (`voa/benchmark/truth_sim.py`) | Pure Python inside the planners (no ROS) |
| Contents | Real robot motion, discs at known positions, the referee | Sampled victims, a grid model of motion and sensing |
| Purpose | Run episodes and measure J | Let POMCP and VOA play out "what if" futures |

The imagination may be simpler than reality, e.g. no drift for the car or straight-line travel.

## 2. Components

### Planners (pure Python, in `voa/`)
- Plain classes, **not ROS nodes**: `decide(view) -> macro-action`.
- **Per-robot imagination simulators.** The car's simulator never contains the drone. Rollout VOA will later combine the two.
- Everything marked *pluggable* is an interface with swappable implementations. All numbers live in one config.

### ROS nodes (in `src/articubot_one/`)
- **Car executor node:** replaces `explore_lite`. It keeps the car's belief map, calls the car planner on events, turns `GOTO(cell)` into a Nav2 goal at the cell center and `EXPLORE(region)` into a sequence of goals, and adds the drift (see 5).
- **Drone executor node:** the same for the drone. It replaces `drone_explorer.py` after the bootstrap.
- **Referee node:** the only node that reads the truth (disc positions, true poses from Gazebo). It has three swappable parts:
  1. **Sensing:** simulates detections with the probabilistic sensor model, from the true poses and disc positions. Real signal sensing or CV can replace it later.
  2. **Radio:** forwards drone help to the car **only if the true distance ≤ R_comm**.
  3. **Rescue + score:** declares rescues, logs everything, and computes J.

### Episodes
- Disc positions are placed **by hand**: a layout file per episode, read by the referee (and matched in the Gazebo world).
- For now, **restart everything** (`run_fleet.py`) per episode. A fast in-place reset comes later, only if the number of episodes becomes the bottleneck.

## 3. Grid and world model

- **Cells of 0.5 m. Search area 10 × 10 m = 20 × 20 cells.** `obstacles.world` has no walls; its ~15 barrels and cones lie in x ∈ [−5.3, 2.4], y ∈ [−4.5, 1.4] m.
- N static victims (discs), N known, one per cell at most.
- **Obstacles in the imagination:** for now, obstacle cells (from the SLAM map / costmap) get prior 0 and travel is straight-line. *Planned upgrade:* grid shortest-path distances on the downsampled Nav2 costmap. Nav2 itself is not called inside the imagination, because it's too slow.
- **Blinking:** independent each tick, so it's folded into the detection probability.
- **J** = Σ rescue times. Unrescued victims count as **T_max**.
- The drone **always knows which victims are rescued** (follows from "car belief known"; becomes meetings-only in Ext 1).
- The car's belief is known to the drone and only VOA reads it, through **one entry point**, so Ext 1 only changes that.

## 4. Sensors (pluggable)

- Interface: `sense()` (what is seen) and `likelihood()` (how much to trust it, for the Bayes update).
- Model: P(detect | victim) = p_max · exp(−d² / 2s²) within range R; P(detect | empty) = ε.
- **Both robots carry a signal sensor** (the signal received from the discs; it passes through walls) **and a camera** (since 2026-12-25 with a field of view, and walls block it).
- What a camera can't see (outside its view, behind a wall) gives no evidence. The robot knows what it saw, as from a depth image.
- Beliefs: per-cell grid with Bayes updates (histogram filter), cells assumed independent.
- Planners always keep the probabilistic model for imagined futures, even when real detection replaces the referee's sensing part.

## 5. Car drift

- **For now, the car executor adds the drift:** it reports to the planner "estimated pose = true pose + error", with the error growing by σ_odo · √(distance), and shifts planner goals by the same error before sending them to Nav2. Fully controlled, and σ_odo can be swept.
- **Later (optional):** real drift from noisy odometry, with the car's SLAM correction turned off.
- The car's **imagination trusts its estimate** (no drift modeled). Drift option B, where the car models its own drift, stays pluggable.

## 6. Car planner: POMCP

| Part | Decision |
|---|---|
| Imagination state | sampled victims, rescued flags, car position (= its estimate), car belief, time |
| Sampling worlds | exactly N − rescued victims, cells chosen ∝ belief, without replacement |
| Actions | `GOTO(cell)` for the top-k belief cells (fixed per decision) + `EXPLORE(region)` |
| Tree branches on | (rescued: yes/no) × (new candidates: 0 / 1+) |
| Reward | −1 per tick per unrescued victim (exactly −J) |
| Rollout policy | greedy: highest belief ÷ distance |
| Rollout length | to the end of the episode (no cut-off heuristic). Fallback: cut + travel-time estimate |
| Re-decide | event-based (macro done, rescue, new candidate, help arrived) + a maximum interval |

All pluggable. Still to set: k, region size, thinking budget, maximum interval.
**Runtime risk:** the car's POMCP also runs inside VOA rollouts. Fallback: a greedy car inside the rollouts only.

## 7. Drone planner

- **Actions:** `EXPLORE(region k)`, `SHARE_DATA` (POI), `HELP_LOC`, `HELP_BOTH`. The help actions fly to the car's broadcast pose and send.
- Re-decides every **M ticks**, with optional hysteresis δ and tree reuse.
- Drift estimate for the drone ≈ σ_odo · √(car distance since its last LOC). No discretized levels.

### Base planner (A): search-only POMCP + help rule
- **Framing:** the question is how much VOA improves a planner that is **not** a multi-agent POMDP, so the drone's POMCP **does not model the car**.
- **Library: pomdp_py** (installed, v1.3.5.1). Before each decision the belief is reset to particles sampled from our grid belief. It stays behind the planner interface, so it can be swapped for our own POMCP.
- Regions: pluggable `RegionMap`, default 4 × 4.
- Tree branches on the **count of new POIs** (0 / 1 / 2+).
- **Search reward:** +1 (discounted) when a cell's drone belief first crosses θ. Optional penalty for false POIs.
- **Leaf evaluator:** pluggable, `NoHeuristic` / `FoundIsGood`.
- **Help rule (undecided):** placeholder "meet if new POIs ≥ n₀ or drift estimate > d₀". No time trigger. VOA replaces this rule.
- **TODO:** POMCP-driven exploration may be replaced by a hard-coded, more robust explorer.

### VOA planner
- `DroneTaskPlannerVOA` **holds** a base planner (composition, not inheritance), to avoid recursion in rollouts.
- Single-step vs. rollout = a `continuation` parameter.
- Only VOA models the car. Rollout VOA needs both robots' simulators combined.

### Optional B
A joint POMCP with help as actions and the car in the model: a competitor to VOA(A), not wrapped by it.

## 8. Parameters (config defaults, provisional)

Grid units: 1 cell = 0.5 m.

| Parameter | Default |
|---|---|
| Grid | 20 × 20 cells |
| N | 5 |
| T_max | 200 ticks |
| Speed ratio drone : car | 3 : 1 |
| R_comm | 4 cells (2 m), swept |
| σ_odo | 0.1 per cell driven, swept |
| M (drone re-decide) | 5 ticks |
| θ | 0.7, swept for H3 |
| n₀ / d₀ | 2 POIs / 1 cell (help rule undecided) |
| δ | 5% |
| K (VOA samples) | 20 |
| Drone POMCP budget | 0.5 s per decision |

**Sensors** (placeholders until calibrated or replaced):

| Sensor | R (cells) | p_max | s (cells) | ε |
|---|---|---|---|---|
| Drone signal | 6 | 0.5 | 3 | 0.03 |
| Drone camera | 6, all around, looks down from 2 m | 0.8 | 3 | 0.01 |
| Drone look, under a roof (INSPECT) | 8, along the corridor | 0.8 | 4 | 0.01 |
| Car signal | 4 | 0.5 | 2 | 0.03 |
| Car camera | 8, 62° forward | 0.95 | 5 | 0.001 |

`realistic_cameras: false` gives the first version back: drone camera 3 / 0.8 / 1.5, car camera 1 / 0.95 / 1, all around and through walls. The new ranges are reasonable guesses, not measurements of a certain camera.

---

## Status (2026-12-10)

Since the list below (2026-11-19):
- **Drone:** search-only POMCP (`drone_task_planner.py`) with help rules (never / threshold), and single-step VOA as a decorator around it (`single_step_voa_drone.py`, `voa_core.py`). Cautious VOA decision (mean − z·SE) with a cooldown.
- **Worlds:** generated maps of levels 1-3, or one big world of 10k × 10k m with its own random floor plan (rooms of different sizes, doors and wide openings; until 2026-12-22 it was k × k copies of the single-map structure), drone near or far (`make_world.py`). The car drives around obstacles (`grid_paths.py`); the drone flies over them.
- **Offline benchmark** (`voa/benchmark/`): experiment files, saved results with every episode's paths, pictures, and a desktop GUI (`python3 -m voa.gui`).
- **Referee node** in Gazebo: holds the truth, fake detections, the radio range, rescues and J.

Status as of 2026-11-19: implemented and running in Gazebo: the car searches for the discs with POMCP.

- `src/articubot_one/worlds/sar.world`: `obstacles.world` + 4 walls (10 × 10 m) + 5 hand-placed discs (visual only).
- `voa/layouts/sar_layout.json`: the grid and disc positions (must match the world file).
- `voa/config.py`, `belief.py`, `sensors.py`: parameters, belief map, sensor model.
- `voa/car_planner.py`: the car's POMCP (pomdp_py, blackbox model; depth counted in ticks = rollouts to the episode end).
- `src/articubot_one/scripts/car_executor.py`: ROS node replacing `explore_lite`. Simulated sensing + rescue check (temporary, from the layout + `/odom`), event-based decisions, Nav2 goals, belief on `/car/belief`, prints J. Drift hook in place (σ_odo = 0).
- `run_fleet.py`: loads `sar.world` and starts the car executor.

## TODO

- [ ] **The car gets stuck around cones.** Likely causes: straight-line travel in the imagination (no obstacles), and goals near obstacles. Related: obstacle cells from the SLAM map (`CarView.blocked`), grid-path travel times.
- [ ] **Observability of the car's model.** Make it visible what the planner thinks and why: the belief (already on `/car/belief`), the chosen action and its waypoints in RViz, per-action values/visit counts, the number of simulations, and an episode log.
- [ ] Obstacle cells from the SLAM map / costmap → `CarView.blocked`.

## Open items

1. The drone's help rule (n₀ / d₀).
2. Car planner numbers: k, region size, thinking budget, maximum interval.
3. Tick ↔ seconds in Gazebo (≈ time for the car to cross one cell).
4. ~~Number of episodes in Gazebo~~ Solved by the offline benchmark (2026-12-03); Gazebo is the final check only.
5. Message types between the nodes (help, detections, rescues).
6. ~~`Project_Plan.md` still describes the 2D testbench~~ Updated 2026-12-03.

## 9. The rebuild (2026-12-22): what is original, what changed

**Original text, recovered:** `voa_core.py`, `help_effect.py`, `homing.py`, `samplers.py`, most of `single_step_voa_drone.py`, `car_planner.py`, `benchmark/episode.py`, and this document.
**Rewritten from notes, signatures and results:** `belief.py`, `sensors.py`, `grid_paths.py`, `drone_task_planner.py`, `make_world.py`, the rest of `benchmark/`, the GUI, the ROS nodes, `run_fleet.py`, the tests.
**Consequence:** the world generator makes *different maps* for the same seed, so J of a single world can't be compared with results from before. `experiments/validate_table1.yaml` compares the averages.

**Gaps to the proposal that were closed:**

| Gap | Now | Old behavior |
|---|---|---|
| The loss L_H (eq. 6) was free until the first POI was valued (μ = 0) | μ is measured from the start: the J saved by revealing one victim (`SingleStepVoa.mu`), then the running average of VOA(POI) per POI, never negative | `voa_mu_default: 0.0` |
| First-Action applied the help now, in the car's own worlds, with other dice | The help arrives at the meeting tick inside the search tree, in the drone's sampled worlds, with the same dice with / without; repeats give a standard error | - |
| Full-Information didn't exist | `voa_value_method: full_information` (below) | - |
| `drone_far` on a single map was the near start | The far corner of the map | - |
| The drone saw through roofs | It sees nothing there and knows it | `roofs_hide_from_drone: false` |
| With 144 regions and 30 simulations most regions could never be tried | The tree chooses among the 16 best by the greedy score | `drone_k_regions: 0` |
| ROS: no obstacles in the planners, POI help overwrote the car's belief, no VOA | The nodes run the benchmark's `CarLite` / `DroneLite`, so all of it is the same code | - |

**Full-Information is adapted, on purpose.** In Goshen & Keren the agent plans as if it saw the sampled state. Here all help *is information*, so that agent gains nothing from it and VOA would always be exactly 0. Our version keeps the deterministic, optimal, per-world plan, but the car may only drive directly to victims **marked in its map**, lands off by its error, and must sweep for the others. This deserves a sentence in the thesis.

**Gazebo:** the drone flies at 0.9 m, above the walls, as in the planners' world and the proposal, so it needs no SLAM or Nav2 of its own (the lost version flew at 0.3 m with both). The car's wheel size in `gazebo_control.xacro` now matches the model (it drove at 2/3 of the commanded speed), and the pushable box of level 3 slides easily (friction 0.05). With normal friction the wheels slipped while pushing it (0.02 m/s when told 0.26), which cost a third of an episode, while the planners assume the box costs nothing. Nav2 uses Regulated Pure Pursuit, which turns towards the path and then drives at a constant speed.

**Validation against the proposal's Table 1** (`experiments/validate_table1.yaml`, level 3, 40 worlds; the maps differ, so only averages and gaps compare):

| | Table 1: J, rescued | Rebuilt: J, rescued | Table 1: ΔJ vs rule 0.5 | Rebuilt: ΔJ vs rule 0.5 |
|---|---|---|---|---|
| never | 806.5, 2.02 | 785.9, 2.10 | +189.2 | +236.8 ± 23.6 |
| rule 0.5 | 617.3, 3.85 | 549.1, 4.22 | - | - |
| rule 1 | 703.1 | 651.8, 3.50 | +85.8 | +102.7 ± 25.4 |
| rule 2 | 739.5 | 686.6, 2.75 | +122.2 | +137.4 ± 25.9 |
| rule 1, n=1 | 675.6 | 610.4, 3.70 | +58.3 | +61.2 ± 25.4 |
| VOA (settings of then) | 542.5, 4.33 | 529.6, 4.50 | **-74.8 ± 18.2** | **-19.5 ± 23.9** |

The order of all six models is the same. VOA's advantage over the best rule is **not** reproduced as significant: it has the right sign but is within one standard error of 0.


## 10. Looking under roofs and realistic cameras (2026-12-25)

**INSPECT** (`voa/roofs.py`). From above the drone sees nothing under a roof. Now its search tree can also choose a roof opening: fly there, 1 tick down, 3 ticks looking along the corridor, 1 tick up. Nothing forces it: it is worth it when the victims it may find there are worth the time. VOA includes it by itself, because L_H is the value of this search. It doesn't fly in, and once it goes down it finishes the look.
**Cameras** (`Config.realistic_cameras`, section 4). The car's camera sees 4 m, 62° around the direction it last drove, and walls block it. The drone's sees 3 m around from 2 m high, except right behind walls. The same rule is used by the truth, both planners and VOA's imagined car.

40 worlds each, level 3, 1x1, `fast` budget, ± = standard error:

| | Rule 0.5: J, rescued | VOA: J, rescued | VOA - rule |
|---|---|---|---|
| Before (worlds 0-39) | 691.5, 3.15 | 651.8, 3.52 | -39.8 ± 20.2 |
| + INSPECT (0-39) | 601.8, 3.98 | 570.2, 4.17 | -31.5 ± 23.0 |
| + INSPECT + cameras (0-39) | 543.6, 4.33 | 452.5, 4.78 | -91.2 ± 16.0 |
| + INSPECT + cameras, **new worlds (300-339)** | 526.7, 4.40 | 462.5, 4.72 | **-64.2 ± 18.5** |

Experiments: `look_under_roofs`, `realistic_cameras`, `voa_vs_rule_real`. The older experiments are pinned to the old sensors and give their saved results exactly.

**Limits:** the camera ranges are guesses. The signal sensor passes through walls, but the drone still gets no signal from under a roof. The car knows its direction exactly (only its position drifts). With 30 simulations the drone doesn't always choose the best roof or region.
