"""The car's planner: POMCP over macro-actions (GOTO a cell / EXPLORE a region).

One decision:
  1. Build the actions: GOTO the top-k belief cells + EXPLORE every region.
  2. Sample root particles: imagined worlds with exactly N - rescued victims, cells chosen ∝ belief.
  3. POMCP imagines futures with the blackbox model (simulate_macro) and the greedy rollout policy,
     to the end of the episode.
  4. The best root action is executed (waypoints: macro_waypoints) until the next event.

Reward: -1 per tick per waiting victim, so the value is exactly -J from now on.

True position vs. estimate: an imagined car has a TRUE position and a POSE ERROR (estimate = true + error).
  - it plans from its ESTIMATE (waypoints, greedy rollout)
  - it senses and rescues at its TRUE position, and writes what it sees around its ESTIMATE
The car itself imagines error 0 (it trusts its estimate) unless Config.car_models_own_drift; VOA passes errors.

(Rebuilt 2026-12-22 after the VM was lost: most of this file is the original text, the rest was rewritten.)
"""

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pomdp_py

from .belief import P_MIN, bayes_update, combine
from .config import Config
from .grid_paths import ObstacleMap, follow
from .homing import homing_offset
from .samplers import sample_pose_error, sample_victims
from .sensors import SensorSuite

Cell = Tuple[int, int]
GOTO, EXPLORE = "GOTO", "EXPLORE"


# ----------------------------------------------------------------------
# POMDP pieces
# ----------------------------------------------------------------------
class CarAction(pomdp_py.Action):
    """GOTO: target = cell (i, j). EXPLORE: target = region index."""

    def __init__(self, kind: str, target):
        self.kind = kind
        self.target = target

    def __hash__(self):
        return hash((self.kind, self.target))

    def __eq__(self, other):
        return isinstance(other, CarAction) and (self.kind, self.target) == (other.kind, other.target)

    def __repr__(self):
        return f"{self.kind}({self.target})"


class CarObservation(pomdp_py.Observation):
    """What the tree branches on: rescued someone? saw a new candidate?"""

    def __init__(self, rescued: bool, new_candidate: bool):
        self.rescued = bool(rescued)
        self.new_candidate = bool(new_candidate)

    def __hash__(self):
        return hash((self.rescued, self.new_candidate))

    def __eq__(self, other):
        return isinstance(other, CarObservation) and (
            (self.rescued, self.new_candidate) == (other.rescued, other.new_candidate))

    def __repr__(self):
        return f"obs(rescued={self.rescued}, candidate={self.new_candidate})"


class CarState(pomdp_py.State):
    """One imagined world."""

    def __init__(self, victims: np.ndarray, rescued: np.ndarray, true_pos: np.ndarray, pose_error: np.ndarray,
                 belief: np.ndarray, t: int, pending_help=None, heading: float = 0.0):
        self.victims = victims        # (n, 2) int cells of the imagined (still unrescued at the root) victims
        self.rescued = rescued        # (n,) bool
        self.true_pos = true_pos      # (2,) continuous cell coordinates
        # (2,) cells: the car's real position error in this imagined world (estimate = true + error).
        self.pose_error = pose_error
        self.belief = belief          # (grid_w, grid_h) the car's imagined belief (built at its estimated position)
        self.t = t
        # (tick, loc, pois): a help on its way, delivered at that tick (First-Action VOA). None = nothing coming.
        self.pending_help = pending_help
        self.heading = heading        # radians: where the camera looks = the direction it last drove

    @property
    def est_pos(self) -> np.ndarray:
        return self.true_pos + self.pose_error

    # Every imagined state is unique; identity is enough for pomdp_py
    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other


@dataclass
class CarView:
    """What the car knows when it decides (built by the executor)."""
    t: int                                # ticks since the episode start
    pos: np.ndarray                       # (2,) estimated position, continuous cell coordinates
    belief: np.ndarray                    # (grid_w, grid_h)
    n_remaining: int                      # N - rescued so far
    blocked: Optional[np.ndarray] = None  # (grid_w, grid_h) bool: obstacle cells (prior 0, no victims)
    obstacle_map: Optional[ObstacleMap] = None   # how to drive around obstacles; None = straight lines
    heading: float = 0.0                  # radians


# ----------------------------------------------------------------------
# Regions for EXPLORE (pluggable: any object with __len__ and waypoints(k))
# ----------------------------------------------------------------------
class GridRegions:
    """rows x cols rectangles, each swept in back-and-forth lanes. Region k = row * cols + col."""

    def __init__(self, grid_w: int, grid_h: int, rows: int, cols: int, lane_spacing: int):
        self.rows, self.cols = rows, cols
        self._waypoints: List[List[Tuple[float, float]]] = []
        self.bounds = []                                     # (x0, x1, y0, y1) of each region, in cells
        for r in range(rows):
            for c in range(cols):
                x0, x1 = grid_w * c / cols, grid_w * (c + 1) / cols
                y0, y1 = grid_h * r / rows, grid_h * (r + 1) / rows
                self.bounds.append((x0, x1, y0, y1))
                lanes = max(1, math.ceil((y1 - y0) / lane_spacing))
                inset = min(1.0, (x1 - x0) / 4)
                wps = []
                for m in range(lanes):
                    y = y0 + (m + 0.5) * (y1 - y0) / lanes
                    ends = [(x0 + inset, y), (x1 - inset, y)]
                    wps += ends if m % 2 == 0 else ends[::-1]
                self._waypoints.append(wps)

    def __len__(self):
        return len(self._waypoints)

    def waypoints(self, k: int) -> List[Tuple[float, float]]:
        return self._waypoints[k]


# ----------------------------------------------------------------------
# Motion models: how an imagined car really moves when it aims at a waypoint
# (pluggable: any object with move(...) as below)
# ----------------------------------------------------------------------
class NoDrift:
    """The car arrives exactly where it aims; the pose error never changes. Used by the car's own planner."""

    def move(self, true_pos, pose_error, target_est, step, rng, obstacles: Optional[ObstacleMap] = None):
        """Move at most `step` cells toward target_est (a waypoint in the car's ESTIMATED frame).

        The car steers by its estimate, so it really aims at target_est - pose_error, and drives there along the
        shortest path around obstacles (straight if obstacles is None). An unreachable aim is given up (arrived).
        Returns (new true_pos, new pose_error, cells moved, arrived)."""
        aim = target_est - pose_error
        new_pos, moved, arrived = follow(true_pos, aim, step, obstacles)
        return new_pos, pose_error, moved, arrived


class DriftForVOA(NoDrift):
    """Like NoDrift, but the pose error grows as the car drives (per-axis std sigma_odo * sqrt(cells driven)).

    Why: VOA imagines the real car, which drifts, to see what LOC help would fix.
    Same drift model as the car executor's injected drift."""

    def __init__(self, sigma_odo: float):
        self.sigma_odo = sigma_odo

    def move(self, true_pos, pose_error, target_est, step, rng, obstacles: Optional[ObstacleMap] = None):
        true_pos, pose_error, moved, arrived = super().move(true_pos, pose_error, target_est, step, rng, obstacles)
        if moved > 0 and self.sigma_odo > 0:
            pose_error = pose_error + sample_pose_error(0.0, self.sigma_odo * np.sqrt(moved), rng)
        return true_pos, pose_error, moved, arrived


def heading_after(before, after, heading: float) -> float:
    """The direction of a tick's drive (radians); the old heading if it (almost) didn't move."""
    dx, dy = after[0] - before[0], after[1] - before[1]
    return heading if dx * dx + dy * dy < 0.01 else math.atan2(dy, dx)


def own_pose_std(cfg: Config, dist_since_loc: float) -> float:
    """The car's own estimate of its pose error (per-axis std, cells): sigma * sqrt(cells driven since the last LOC).
    0 unless cfg.car_models_own_drift (then the car trusts its estimate, as before). Same rule in the benchmark car
    (voa/benchmark/episode.py) and the real car (car_executor.py); the drone gets it in the car's broadcast."""
    if not cfg.car_models_own_drift:
        return 0.0
    sigma = cfg.sigma_odo if cfg.car_assumed_odometry_noise is None else cfg.car_assumed_odometry_noise
    return float(sigma * np.sqrt(max(dist_since_loc, 0.0)))


def own_motion(cfg: Config):
    """How the car imagines ITSELF moving: drifting if cfg.car_models_own_drift, else exactly where it aims."""
    if not cfg.car_models_own_drift:
        return NoDrift()
    return DriftForVOA(cfg.sigma_odo if cfg.car_assumed_odometry_noise is None else cfg.car_assumed_odometry_noise)


# ----------------------------------------------------------------------
# The planner
# ----------------------------------------------------------------------
class CarPlanner:
    def __init__(self, cfg: Config, seed: Optional[int] = None, regions=None, sensors: Optional[SensorSuite] = None,
                 motion=None, obstacles: Optional[ObstacleMap] = None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.motion = motion or own_motion(cfg)   # the car itself: NoDrift (or DriftForVOA if car_models_own_drift); VOA passes its own
        self.sensors = sensors or SensorSuite(cfg.car_sensors, cfg.grid_w, cfg.grid_h)
        names = [c.name for c in self.sensors.cfgs]
        self._camera = names.index("camera") if "camera" in names else None   # for car_homing
        self.regions = regions or GridRegions(cfg.grid_w, cfg.grid_h, cfg.region_rows, cfg.region_cols,
                                              cfg.explore_lane_spacing)
        gi, gj = np.meshgrid(np.arange(cfg.grid_w), np.arange(cfg.grid_h), indexing="ij")
        self._cx, self._cy = gi + 0.5, gj + 0.5          # cell centers, for distances
        self.blocked: Optional[np.ndarray] = None
        self.obstacles: Optional[ObstacleMap] = None
        self.set_obstacles(obstacles)
        self.last_info = {}

    def set_obstacles(self, obstacles: Optional[ObstacleMap]):
        """The obstacle map the imagined car drives around (None = open ground, straight lines).
        Its blocked cells also can't hold victims."""
        self.obstacles = obstacles
        self.blocked = None if obstacles is None or obstacles.open else obstacles.blocked
        self.sensors.set_walls(self.blocked)

    # ---------------- the decision ----------------
    def decide(self, view: CarView, planning_time_s: Optional[float] = None, pose_error_std: float = 0.0,
               num_sims: int = 0, particles: Optional[List[CarState]] = None, help_cells=()) -> CarAction:
        """One POMCP decision. last_info["root_value"] = the tree's value of the chosen action (= -expected J).

        Used by VOA only (defaults = the car's own behavior):
          planning_time_s  thinking budget for this call (None = cfg.planning_time_s)
          num_sims         > 0: think for exactly this many simulations instead
          particles        the imagined worlds to plan in, instead of sampling them from the car's own belief
          help_cells       cells a pending help will tell the car about: it can GOTO them once the help arrived
          pose_error_std   imagined worlds start with a pose error ~ N(0, std) per axis (cells), so the
                           value reflects being off. 0 = the car trusts its estimate. The car itself passes
                           own_pose_std(cfg, dist_since_loc): 0 unless cfg.car_models_own_drift.
          Limitation: victims are drawn from the car's map as true cells. Right for the drone's POIs (true frame);
          pessimistic for the car's own sightings, which it recorded from its drifted pose."""
        if view.obstacle_map is not None:
            self.set_obstacles(view.obstacle_map)
        if view.blocked is not None:
            self.blocked = view.blocked
        if view.n_remaining <= 0:
            self.last_info = {"num_sims": 0, "planning_time": 0.0, "root_value": 0.0}
            return CarAction(GOTO, self._cell_of(view.pos))   # nothing left: stay

        actions = self.build_actions(view)
        if particles is None:
            particles = [self.sample_state(view, pose_error=sample_pose_error(0.0, pose_error_std, self.rng)
                                           if pose_error_std > 0 else None)
                         for _ in range(self.cfg.n_particles)]
        told = [a for a in (CarAction(GOTO, (int(i), int(j))) for i, j in help_cells) if a not in actions]
        policy = _CarPolicy(self, actions, told)
        agent = pomdp_py.Agent(pomdp_py.Particles(particles), policy_model=policy, blackbox_model=_CarBlackbox(self))
        # pomdp_py counts depth in ticks (the `steps` our blackbox returns), so this depth
        # lets every imagined future run to the end of the episode
        ticks_left = max(1, self.cfg.t_max - view.t)
        budget = self.cfg.planning_time_s if planning_time_s is None else planning_time_s
        n_sims = -1
        if num_sims > 0:
            budget, n_sims = -1, num_sims
        elif planning_time_s is None and self.cfg.car_num_sims > 0:   # fixed sim count: same result under any CPU load
            budget, n_sims = -1, self.cfg.car_num_sims
        pomcp = pomdp_py.POMCP(max_depth=ticks_left, planning_time=budget, num_sims=n_sims,
                               discount_factor=1.0, exploration_const=self.cfg.ucb_c,
                               rollout_policy=policy, show_progress=False)
        action = pomcp.plan(agent)
        self.last_info = {"num_sims": pomcp.last_num_sims, "planning_time": pomcp.last_planning_time,
                          "actions": actions, "root_value": float(agent.tree.value)}
        return action

    def build_actions(self, view: CarView) -> List[CarAction]:
        """GOTO the top-k belief cells + EXPLORE every region. Fixed for this decision."""
        b = self._masked(view.belief)
        top = np.argsort(b, axis=None)[::-1][: self.cfg.k_goto]
        gotos = [CarAction(GOTO, tuple(int(v) for v in np.unravel_index(f, b.shape))) for f in top]
        return gotos + [CarAction(EXPLORE, k) for k in range(len(self.regions))]

    def sample_state(self, view: CarView, pose_error=None) -> CarState:
        """One imagined world: exactly n_remaining victims, cells drawn ∝ belief, no repeats.

        view.pos is the car's ESTIMATED position.
        pose_error=None: the car's own planning (error 0, so true = estimate).
        VOA passes a sampled error (cells), so the imagined car starts already off: true = estimate - error."""
        victims = sample_victims(self._masked(view.belief), view.n_remaining, self.rng)
        err = np.zeros(2) if pose_error is None else np.asarray(pose_error, dtype=float).copy()
        est = np.asarray(view.pos, dtype=float)
        return CarState(victims, np.zeros(len(victims), dtype=bool), est - err, err, view.belief.copy(), view.t,
                        heading=view.heading)

    def apply_help(self, s: CarState, loc: bool = False, pois=()) -> CarState:
        """Help arriving in an imagined world. Why: VOA plays 'help arrives at the meeting' into the future.

        Same effect as the car executor's help_cb:
        LOC -> pose_error = 0 (the true position stays; the estimate snaps to it).
        POI -> each (i, j, p): the car's belief in that cell is COMBINED with the drone's p (belief.combine),
               so the car keeps its own evidence. The drone's cells are true cells written as-is, so with a
               pose error they land shifted in the car's map (as in reality)."""
        belief = s.belief.copy()
        prior = self.cfg.n_victims / (self.cfg.grid_w * self.cfg.grid_h)
        for i, j, p in pois:
            if self.cfg.in_grid(int(i), int(j)):
                belief[int(i), int(j)] = combine(belief[int(i), int(j)], float(p), prior)
        err = np.zeros(2) if loc else s.pose_error.copy()
        return CarState(s.victims, s.rescued.copy(), s.true_pos.copy(), err, belief, s.t, heading=s.heading)

    def deliver_pending(self, s: CarState) -> CarState:
        """Apply the state's pending help if its tick has come (First-Action VOA: the help arrives at the MEETING,
        inside the car's search tree)."""
        if s.pending_help is None or s.t < s.pending_help[0]:
            return s
        _, loc, pois = s.pending_help
        return self.apply_help(s, loc=loc, pois=pois)

    # ---------------- shared by imagination and the executor ----------------
    def macro_waypoints(self, action: CarAction, pos) -> List[Tuple[float, float]]:
        """Where an action drives, in cell coordinates. EXPLORE starts at the nearest lane waypoint."""
        if action.kind == GOTO:
            i, j = action.target
            return [(i + 0.5, j + 0.5)]
        wps = self.regions.waypoints(action.target)
        if self.blocked is not None:                     # skip sweep points inside obstacles
            wps = [(x, y) for x, y in wps if not self.blocked[int(x), int(y)]] or wps
        d = [np.hypot(x - pos[0], y - pos[1]) for x, y in wps]
        return wps[int(np.argmin(d)):]

    # ---------------- the imagination ----------------
    def done(self, s: CarState) -> bool:
        return s.t >= self.cfg.t_max or bool(s.rescued.all())

    def simulate_macro(self, s: CarState, action: CarAction, max_ticks: Optional[int] = None,
                       stop_on_candidate: bool = True):
        """Play one macro-action tick by tick. Returns (next_state, observation, reward, ticks).

        Stops when the waypoints are done, on a rescue, on a new candidate, or at the episode end.
        Always takes at least one tick (a GOTO to the current cell = wait and look).
        Used by VOA only (defaults = the car's own behavior):
          max_ticks         stop after this many ticks (so help can be applied exactly at the meeting tick)
          stop_on_candidate False = keep going on a new candidate (fewer decisions, faster)"""
        if self.done(s):
            return s, CarObservation(False, False), 0.0, 1
        s = self.deliver_pending(s)
        if s.pending_help is not None:                         # stop when the help arrives: the car re-decides then
            left = s.pending_help[0] - s.t
            max_ticks = left if max_ticks is None else min(max_ticks, left)

        cfg = self.cfg
        victims, rescued = s.victims, s.rescued.copy()
        belief, true_pos, err, t = s.belief.copy(), s.true_pos.copy(), s.pose_error.copy(), s.t
        victim_grid = np.zeros((cfg.grid_w, cfg.grid_h), dtype=bool)
        alive = victims[~rescued]
        victim_grid[alive[:, 0], alive[:, 1]] = True

        wps = self.macro_waypoints(action, true_pos + err)     # the car plans from its estimate
        wi, reward, ticks, heading = 0, 0.0, 0, s.heading
        got_rescue = got_candidate = False
        home = None                                            # car_homing: a camera sighting to drive to (est frame)

        while True:
            # Move 1 cell along the waypoints. The motion model moves the TRUE position (and may grow the error)
            step, before_move = 1.0, true_pos
            while step > 1e-9 and home is not None:            # homing comes first; the plan waits
                true_pos, err, moved, arrived = self.motion.move(true_pos, err, home, step, self.rng, self.obstacles)
                step -= moved
                if arrived:
                    home = None
            while step > 1e-9 and wi < len(wps):
                true_pos, err, moved, arrived = self.motion.move(true_pos, err, np.asarray(wps[wi], dtype=float),
                                                                 step, self.rng, self.obstacles)
                step -= moved
                if arrived:
                    wi += 1
            heading = heading_after(before_move, true_pos, heading)
            t += 1
            ticks += 1
            reward -= float((~rescued).sum())             # every waiting victim waits this tick

            # Sense at the TRUE cell; record it around the ESTIMATED cell (a pose error shifts the car's map)
            cell = self._cell_of(true_pos)
            reading = self.sensors.sense(cell, victim_grid, self.rng, heading)
            lv, le = self.sensors.likelihoods(reading)
            si, sj = np.subtract(self._raw_cell(true_pos + err), self._raw_cell(true_pos))
            xs, ys = reading.xs + si, reading.ys + sj
            inside = (xs >= 0) & (xs < cfg.grid_w) & (ys >= 0) & (ys < cfg.grid_h)
            xs, ys, lv, le = xs[inside], ys[inside], lv[inside], le[inside]
            before = belief[xs, ys]
            bayes_update(belief, xs, ys, lv, le)
            after = belief[xs, ys]
            if np.any((before <= cfg.candidate_theta) & (after > cfg.candidate_theta)):
                got_candidate = True
            if cfg.car_homing and home is None and self._camera is not None:
                hits = reading.z[self._camera]
                off = homing_offset(zip(reading.xs[hits] - cell[0], reading.ys[hits] - cell[1]))
                if off is not None:
                    home = true_pos + err + off                # the sighting, from where the car thinks it is

            # Rescue: the TRUE cell is an unrescued victim's cell. The car marks the cell it THINKS it is on
            hit = (~rescued) & (victims[:, 0] == cell[0]) & (victims[:, 1] == cell[1])
            if hit.any():
                rescued |= hit
                victim_grid[cell] = False
                ei, ej = self._raw_cell(true_pos + err)
                if cfg.in_grid(ei, ej):
                    belief[ei, ej] = P_MIN
                got_rescue = True

            if got_rescue:
                home = None
            if (got_rescue or (got_candidate and stop_on_candidate and home is None)
                    or (wi >= len(wps) and home is None) or t >= cfg.t_max
                    or rescued.all() or (max_ticks is not None and ticks >= max_ticks)):
                break

        nxt = self.deliver_pending(CarState(victims, rescued, true_pos, err, belief, t, s.pending_help, heading))
        return nxt, CarObservation(got_rescue, got_candidate), reward, ticks

    def greedy_action(self, s: CarState) -> CarAction:
        """Rollout policy: GOTO the cell with the best belief / (1 + distance), from the car's ESTIMATE.
        Distance = path distance around obstacles (straight if none); unreachable cells score 0."""
        est = s.est_pos
        if self.obstacles is None or self.obstacles.open:
            dist = np.hypot(self._cx - est[0], self._cy - est[1])
        else:
            dist = self.obstacles.distance_from(self.obstacles.nearest_free(self._cell_of(est)))
        score = self._masked(s.belief) / (1.0 + dist)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape)
        return CarAction(GOTO, (int(i), int(j)))

    # ---------------- helpers ----------------
    def _masked(self, belief: np.ndarray) -> np.ndarray:
        """Belief with obstacle cells set to 0 (they can't hold victims)."""
        if self.blocked is None:
            return belief
        b = belief.copy()
        b[self.blocked] = 0.0
        return b

    def _cell_of(self, pos) -> Cell:
        i = min(max(int(pos[0]), 0), self.cfg.grid_w - 1)
        j = min(max(int(pos[1]), 0), self.cfg.grid_h - 1)
        return i, j

    @staticmethod
    def _raw_cell(pos) -> Cell:
        """Integer cell of a position, NOT clamped to the grid (an estimate with an error may lie outside)."""
        return int(np.floor(pos[0])), int(np.floor(pos[1]))


# ----------------------------------------------------------------------
# pomdp_py glue
# ----------------------------------------------------------------------
class _CarBlackbox(pomdp_py.BlackboxModel):
    """pomdp_py calls sample(state, action) -> (next_state, observation, reward, steps)."""

    def __init__(self, planner: CarPlanner):
        self.planner = planner

    def sample(self, state, action):
        return self.planner.simulate_macro(state, action)


class _CarPolicy(pomdp_py.RolloutPolicy):
    """Action list for the tree + greedy rollout for imagined futures below the tree."""

    def __init__(self, planner: CarPlanner, actions: List[CarAction], told: List[CarAction] = ()):
        self.planner = planner
        self.actions = actions
        self.after_help = actions + list(told)      # + GOTO the cells the help told it about

    def get_all_actions(self, state=None, history=None):
        waiting = state is not None and state.pending_help is not None and state.t < state.pending_help[0]
        return self.actions if waiting else self.after_help

    def rollout(self, state, history=None):
        return self.planner.greedy_action(state)
