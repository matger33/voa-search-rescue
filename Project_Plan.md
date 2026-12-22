# VOA Search-and-Rescue: Plan

> **2026-12-22:** the VM was deleted; the project was rebuilt on the new one (`voa/DESIGN.md`, section 9). The plan below is the recovered text of 2026-12-03 and hasn't been re-dated.

Created 2026-11-16. **Revised 2026-12-03 (week 3):** the focus moves to **big worlds**, and the plan grows by one week.
Target finish: **around 2026-12-27** (2027-01-03 if the experiments take two weeks).

| Weeks | Dates | Focus |
|---|---|---|
| 1-2 | Nov 16 - Nov 29 | done: the system (Gazebo, planners, single-step VOA, offline benchmark) |
| **3-4** | **Nov 30 - Dec 13** | **a basic VOA that works on big maps + base results + visualization** |
| 5 | Dec 14 - Dec 20 | many experiments: new VOA ideas, including RL VOA |
| (5b) | (Dec 21 - Dec 27) | optional: pick one method and push it further |
| 6 | Dec 21 - Dec 27 (or Dec 28 - Jan 3) | polish and a short conclusion |

**Where the work happens:**
- **Gazebo/ROS is the real system** (car + drone with Nav2 and SLAM, a referee holding the truth, fake detectors).
- The **2D grid model** is only the planners' imagination (POMCP, VOA).
- The **offline benchmark** (`voa/benchmark/`) plays whole episodes in plain Python with the real planners, on the same generated worlds as Gazebo. Policies are compared there; Gazebo is the final check.

**Roles:** **A** = drone, help actions, VOA. **B** = world, sensing, car, experiments.

---

## Research question

> In **big worlds**, where the scout drone is often far from the rescue car and flying to it is a real cost, how should the drone decide **when, where and what** to share (localization + points of interest), given that help only gets through within communication range?
> Which way of valuing information (fixed rules, single-step VOA, First-Action VOA, multi-step VOA, learned (RL) VOA) gives the lowest total waiting time of the victims, and how does that depend on **world size / distance**, **communication range**, the car's **localization drift** and the drone's **detection noise**?

### Setup in one paragraph

A grid world (10 × 10 m maps of 20 × 20 cells, joined into k × k maps for big worlds) with walls, clutter and N static victims. The **drone** flies over obstacles with a known pose: wide range, noisy detections. The **car** drives around obstacles, sees a small area, rescues victims by reaching them, plans with POMCP on its own belief, and accumulates pose drift. The car broadcasts its *estimated* position. Each robot keeps its own belief. Help happens only at a **meeting** (distance ≤ R_comm), where the drone can send **LOC** (resets the car's pose error) and/or **POI** (its probabilities for cells above θ, combined into the car's belief). Score: J = Σ (rescue time of each victim; t_max if never rescued).

### Hypotheses

- **H1:** VOA-based helping beats fixed rules (never / threshold), and the gap grows with world size and distance between the robots.
- **H2:** methods that account for future help (multi-step or learned VOA) beat single-step VOA in big worlds, where timing matters (LOC + POI complementarity, when to fly).
- **H3:** choosing θ matters: sending every POI hurts when the drone's false-alarm rate is high.

### Assumptions (core)

The car's belief is known to the drone · static victims, N known · the car never asks for help (until the "VOA requests" experiment) · cells are treated as independent in the belief · the drone flies over obstacles · **roofs are ignored for now** (the drone still sees under them; TODO).

---

## Weeks 1-2 (Nov 16-29): done

- Car and drone POMCP planners, the referee, fake detectors, car/drone executors, injected drift, a world generator (levels 1-3, tiled big worlds) — all running in Gazebo.
- Single-step VOA as a **decorator** around any drone planner, with pluggable evaluators: played futures, and First-Action (Goshen & Keren).
- VOA decision: cautious VOA (mean − z·SE) vs. the drone's measured loss (resume-from-car), with a cooldown.
- The offline benchmark: experiment files, saved results, paired comparisons, serial/parallel runs. 120 tests.
- First results (older VOA, open 20 × 20 worlds): helping beats never helping; VOA beat the threshold rule when the car drifts.

---

## Weeks 3-4 (Nov 30 - Dec 13): a basic VOA that works on big maps

**Goal:** big worlds (2 × 2 and 3 × 3 maps, drone near and far) run reliably and fast enough, a basic VOA works there, and every experiment can be looked at, not just read as a table.

### The system fits big maps
| Who | Tasks |
|---|---|
| **A** | **Runtime.** Profile one 60 × 60 episode (today ~10 min for never/threshold, more for VOA) and cut the biggest costs: a horizon cut for VOA's imagined car futures, coarser ticks inside VOA, K and budgets per world size. **Target:** a big-world experiment (8 worlds × 4 models) in ≤ 30 min on 8 cores. |
| **B** | **Big-world behavior.** Why the car rescued 0 of 12 victims in one 60 × 60 world (stuck? regions too large?). Scale the EXPLORE regions and t_max with the world size. The car keeps its plan when a help changed nothing. |
| **Both** | One Gazebo run of a big world (`run_fleet.py --tiles 2 --drone-far`, threshold policy): check the drone spawn and the map frames. |

### A basic VOA
| Who | Tasks |
|---|---|
| **A** | Noise checks: VOA(POI) should be ≈ 0 when the car already knows the cell (today +17 ± 15); the help spam is gone with z·SE + cooldown. |
| **A** | The basic VOA types, all on the same footing: **single-step (played futures)** and **First-Action** (fix its open TODOs: help at the meeting tick, same dice for with/without). |

### Seeing what happened
| Who | Tasks |
|---|---|
| **B** | **An episode log:** every decision, help, rescue and the car's error, saved per episode next to the results. |
| **B** | **An episode picture** (and optionally an animation): the map, the victims (with rescue times), the car's true and estimated paths, the drone's path, and where helps happened. One per episode in the results folder. |
| **B** | **An experiment picture:** J per model per world group, paired differences vs. the baseline. |

**Milestone (end of week 4):** base results — never / threshold / single-step / First-Action on 1 × 1, 2 × 2 and 3 × 3 maps, drone near and far — with pictures and logs for every episode.

---

## Week 5 (Dec 14-20): many experiments

Each idea is a new decorator or knob on the same benchmark, compared against the week-4 base results. The ideas (from `voa/voa_core.py` and our discussions):

- **Multi-step (rollout) VOA:** the continuation is the base drone policy, so future help is accounted for.
- **RL VOA:** learn when/where/what to share from many offline episodes (the benchmark is the training environment). Possibly a replacement for the VOA computation.
- **State abstraction:** reduce the problem to one solved offline, use the solution online.
- **VOA requests:** the car decides when it wants help.
- **Intercept meeting point:** fly to where the car *will* be, not where it is.
- **Reward shaping** of the drone's search so its numbers line up with J.
- **Tuning knobs:** cooldown, coarser ticks inside VOA, z, δ (possibly tuned automatically).

**Milestone:** a table of every idea vs. the base results, and a choice of the most promising one.

## (Week 5b, optional: Dec 21-27): one method, deeper

Take the most promising method from week 5 and push it: more worlds, the sweeps (world size, R_comm, σ_odo, drone noise), LOC alone / POI alone / both, and its failure cases. If this week is taken, polishing moves to Dec 28 - Jan 3.

## Week 6 (Dec 21-27, or Dec 28 - Jan 3): polish and conclude

- Freeze the code at the start of the week.
- Final runs of the main tables with more worlds.
- **Gazebo check:** a few of the same worlds (same level, size, seed) in Gazebo, to check the offline ordering holds.
- A short written conclusion: the question, the setup, the main results (with the pictures), what didn't work, and future work.

---

## If behind, cut in this order

1. Week 5b (go straight to polishing)
2. The weaker week-5 ideas (keep multi-step and RL)
3. The animation (keep the still pictures)
4. VOA in Gazebo (keep the offline results; Gazebo runs threshold / never only)
5. 3 × 3 worlds (keep 2 × 2)

**Never cut:** big worlds, the base results, paired comparisons on the same worlds, and the pictures + logs.

## Open technical TODOs

- [ ] **Roofs:** the drone shouldn't see victims under a roof, and its belief update and imagination must skip those cells (`truth_sim.py`, `fake_detector.py`).
- [ ] **Imagined car = greedy** in VOA's futures. Fast, but simpler than the real car (POMCP).
- [ ] Double counting in the combined sampling belief after POI help.
- [ ] VOA isn't wired into ROS yet: the car's belief in its broadcast, `make_drone_planner` in the drone executor, `--help-policy voa` in `run_fleet.py`, POI help combined (not overwritten) in the car executor.
- [ ] The drone executor's log line uses `planner.regions` (not part of the interface; crashes with the VOA wrapper).
- [ ] The ROS executors pass `blocked=None` (no obstacle map from SLAM yet).
- [ ] Config leftovers: `voa_sampler` has no type annotation, the `multiplayer` typo.
- [ ] Update `voa/DESIGN.md` to match the code.

## Open questions

- [ ] What has to be handed in (report / presentation / demo), and on what date? Does the extra week fit?
- [ ] Confirm the A/B split.
- [ ] Which real drone and car are available in the lab?

---

## Future work (after the project)

- **Ext 1:** the drone estimates the car's belief instead of knowing it.
- **Ext 2:** PATH and SCAN help actions.
- **More help types:** CLEAR (movable obstacles), help in caves, help in low visibility (night, noisy car camera).
- **Downward camera** on the drone (to see into trenches; check if possible in the lab).
- **Real robots** in the lab.

---

## ROS/Gazebo system: current state

**Works now:** car and drone in Gazebo with separate SLAM maps and Nav2; the referee (truth, radio, rescues, J log); fake detectors (camera + signal per robot); the car and drone executors calling the POMCP planners; injected car drift; generated worlds (`run_fleet.py --level L --seed S --n-victims N [--tiles k] [--drone-far]`); help policies `threshold` and `never`.

**Known shortcuts and issues to remember:**

- [ ] Big worlds (`--tiles`) and `--drone-far` are untested in Gazebo. The far drone spawn assumes the drone's odometry is in world coordinates (the static TF `map -> drone_map` is the identity).
- [ ] Gazebo episodes of big worlds are long in real time (t_max = 200 ticks per map side, 2 s per tick).
- [ ] Drone gravity is off and altitude is fixed at 0.3 m (spawn `-z` in `run_fleet.py` and `current_altitude` in `drone_explorer.py`). Later maybe a PID-controlled altitude.
- [ ] Inertia hack in `drone.xacro` (`ixx = iyy = 100`) so the drone can't tip over.
- [ ] The planar plugin keeps the last `cmd_vel` forever. Always end with a zero `Twist`.
- [ ] The BOOTSTRAP arc is a workaround: SLAM needs translation to add scans, and Nav2 needs a map before it can plan.
- [ ] No colon + space in xacro comments (the URDF is passed as a YAML parameter).
- [ ] Car: gets stuck around cones; TF timing warnings and scan drops.
