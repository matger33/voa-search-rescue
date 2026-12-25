"""The drone's base planner: a search-only POMCP + a pluggable help rule.

The POMCP does NOT model the car: the question is how much VOA improves a planner that isn't a multi-agent POMDP.

One decision:
  1. The help rule may answer first (meet the car). VOA replaces the rule (single_step_voa_drone.py).
  2. Otherwise POMCP picks a region to EXPLORE, or a roof to look under (INSPECT, voa/roofs.py).
     Root particles = imagined worlds with exactly N - rescued victims, cells chosen ∝ drone belief.
     POMCP imagines futures with the blackbox model (simulate_macro) and a greedy rollout policy.

A macro flies up to M ticks (drone_macro_ticks), then the drone decides again.
Tree branches on the number of new POIs (0 / 1 / 2+).
Reward: +1, discounted per tick, when a cell's belief first crosses θ (a new POI),
         minus false_poi_penalty if that imagined cell holds no victim.
Leaf evaluator (pluggable) is added when an imagined future hits the horizon cut (drone_horizon_ticks > 0).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pomdp_py

from .belief import P_MIN, bayes_update
from .car_planner import GridRegions
from .config import Config
from .drone_planner import DronePlanner
from .roofs import roof_sites
from .samplers import sample_victims
from .sensors import SensorSuite

Cell = Tuple[int, int]
EXPLORE, INSPECT, SHARE_DATA, HELP_LOC, HELP_BOTH = "EXPLORE", "INSPECT", "SHARE_DATA", "HELP_LOC", "HELP_BOTH"
HELP_KINDS = (SHARE_DATA, HELP_LOC, HELP_BOTH)


# ----------------------------------------------------------------------
# POMDP pieces
# ----------------------------------------------------------------------
class DroneAction(pomdp_py.Action):
    """EXPLORE(region), INSPECT(roof site), or a help: fly to the car's broadcast position and send
    SHARE_DATA = POIs, HELP_LOC = its true position, HELP_BOTH = both."""

    def __init__(self, kind: str, target=None, pois: Sequence[Cell] = ()):
        self.kind = kind
        self.target = target
        self.pois = tuple(tuple(p) for p in pois)

    @property
    def is_help(self) -> bool:
        return self.kind in HELP_KINDS

    def __hash__(self):
        return hash((self.kind, self.target, self.pois))

    def __eq__(self, other):
        return isinstance(other, DroneAction) and (
            (self.kind, self.target, self.pois) == (other.kind, other.target, other.pois))

    def __repr__(self):
        return f"{self.kind}({self.target})" if not self.is_help else f"{self.kind}({len(self.pois)} POIs)"


class DroneObservation(pomdp_py.Observation):
    """How many new POIs the macro found: 0 / 1 / 2+."""

    def __init__(self, n_new_pois: int):
        self.n = min(int(n_new_pois), 2)

    def __hash__(self):
        return hash(self.n)

    def __eq__(self, other):
        return isinstance(other, DroneObservation) and self.n == other.n

    def __repr__(self):
        return f"obs(new POIs={self.n}{'+' if self.n == 2 else ''})"


class DroneState(pomdp_py.State):
    """One imagined world."""

    def __init__(self, victims: np.ndarray, pos: np.ndarray, belief: np.ndarray, found: np.ndarray, t: int):
        self.victims = victims        # (n, 2) int cells of the imagined unrescued victims (static)
        self.pos = pos                # (2,) continuous cell coordinates
        self.belief = belief          # (grid_w, grid_h) the drone's imagined belief
        self.found = found            # (grid_w, grid_h) bool: cells that already crossed θ
        self.t = t

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other


@dataclass
class DroneView:
    """What the drone knows when it decides (built by the executor)."""
    t: int                                        # ticks since the episode start
    pos: np.ndarray                               # (2,) drone position, continuous cell coordinates (exact)
    belief: np.ndarray                            # (grid_w, grid_h) drone belief
    rescued_cells: List[Cell] = field(default_factory=list)   # known to the drone (car belief known)
    sent_pois: List[Cell] = field(default_factory=list)       # POIs already sent to the car
    # The p sent with each POI (last send wins). VOA's sampler divides these back out of car_belief, so the
    # drone's own evidence isn't counted twice (it's already in the drone's belief).
    sent_poi_p: Dict[Cell, float] = field(default_factory=dict)
    car_pos: Optional[np.ndarray] = None          # (2,) car's broadcast (estimated) position; None = unknown
    car_dist_since_loc: float = 0.0               # cells the car drove since its last LOC
    car_pose_std: Optional[float] = None          # the car's OWN reported pose uncertainty (per-axis std, cells), if it
                                                  # broadcasts one (Config.car_models_own_drift); None = the drone computes it
    car_heading: float = 0.0                      # radians, from its broadcast
    blocked: Optional[np.ndarray] = None          # (grid_w, grid_h) bool: obstacle cells (prior 0)
    # (grid_w, grid_h) the car's belief, for VOA; None = unknown. To be filled by ONE entry point in the
    # drone executor (from the car's broadcast), so Ext 1 (estimating it instead) only changes that function.
    car_belief: Optional[np.ndarray] = None
    # How the CAR drives around obstacles (grid_paths.ObstacleMap; the drone flies over them). For VOA's
    # imagined car. None = open ground (straight lines).
    obstacle_map: Optional[object] = None
    # (grid_w, grid_h) bool: cells under a roof. The drone can't see into them, and knows it. None = no roofs.
    covered: Optional[np.ndarray] = None


def car_error_std(view: DroneView, sigma: float) -> float:
    """The spread of the car's pose error (per-axis std, cells) as the drone uses it: the car's own report
    (view.car_pose_std) when it broadcasts one, else sigma * sqrt(cells driven since the last LOC)."""
    if view.car_pose_std is not None:
        return float(view.car_pose_std)
    return float(sigma * np.sqrt(max(view.car_dist_since_loc, 0.0)))


# ----------------------------------------------------------------------
# Leaf evaluators (pluggable: any object with value(planner, state) -> float)
# ----------------------------------------------------------------------
class NoHeuristic:
    def value(self, planner, s: DroneState) -> float:
        return 0.0


class FoundIsGood:
    """weight < 0: a price per victim whose cell isn't a POI yet at the horizon cut."""

    def __init__(self, weight: float = -0.5):
        self.weight = weight

    def value(self, planner, s: DroneState) -> float:
        return self.weight * float((~s.found[s.victims[:, 0], s.victims[:, 1]]).sum())


# ----------------------------------------------------------------------
# The planner
# ----------------------------------------------------------------------
class DroneTaskPlanner(DronePlanner):
    """Search-only POMCP + help rule."""

    def __init__(self, cfg: Config, seed: Optional[int] = None, regions=None, sensors: Optional[SensorSuite] = None,
                 help_rule=None, leaf=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        k = cfg.map_tiles() if cfg.drone_regions_per_map else 1
        self.regions = regions or GridRegions(cfg.grid_w, cfg.grid_h, cfg.drone_region_rows * k,
                                              cfg.drone_region_cols * k, cfg.drone_lane_spacing)
        self.sensors = sensors or SensorSuite(cfg.drone_sensors, cfg.grid_w, cfg.grid_h)
        self.help_rule = help_rule or make_help_rule(cfg.drone_help_policy)
        self.leaf = leaf or NoHeuristic()
        self.blocked: Optional[np.ndarray] = None
        self.covered: Optional[np.ndarray] = None
        self.sites = None                                 # the roofs it can look under (RoofSites)
        self._sites_of = None
        low = [c for c in self.sensors.cfgs if c.name != "camera"]     # what works while it is low
        self.low_sensors = SensorSuite(low, cfg.grid_w, cfg.grid_h) if low else None
        self.last_info = {}
        # Region centers and which region each cell is in, for the greedy rollout
        b = np.array(self.regions.bounds)
        self._rx, self._ry = (b[:, 0] + b[:, 1]) / 2, (b[:, 2] + b[:, 3]) / 2
        gi, gj = np.meshgrid(np.arange(cfg.grid_w) + 0.5, np.arange(cfg.grid_h) + 0.5, indexing="ij")
        self._region_of_cell = ((gj * self.regions.rows / cfg.grid_h).astype(int) * self.regions.cols
                                + (gi * self.regions.cols / cfg.grid_w).astype(int))
        self._flat_region = self._region_of_cell.ravel()

    # ---------------- the decision ----------------
    def decide(self, view: DroneView) -> DroneAction:
        """The help rule first, then one POMCP decision. last_info["action_value"] = the search value (POIs)."""
        self.blocked, self.covered = view.blocked, view.covered
        self.sensors.set_walls(view.blocked)
        if view.covered is not self._sites_of:
            self.sites, self._sites_of = roof_sites(self.cfg, view.covered, view.obstacle_map), view.covered
        help_action = self.help_rule.decide(self, view)
        if help_action is not None:
            self.last_info = {"help": True, "drift_estimate": self.drift_estimate(view)}
            return help_action
        n_remaining = self.cfg.n_victims - len(view.rescued_cells)
        if n_remaining <= 0 or view.t >= self.cfg.t_max:
            self.last_info = {"help": False, "action_value": 0.0, "num_sims": 0, "planning_time": 0.0}
            return DroneAction(EXPLORE, self.region_of(view.pos))

        root = self.sample_state(view, n_remaining)
        policy = _DronePolicy(self, self.root_actions(root))
        particles = [root] + [self.sample_state(view, n_remaining) for _ in range(self.cfg.drone_n_particles - 1)]
        agent = pomdp_py.Agent(pomdp_py.Particles(particles), policy_model=policy, blackbox_model=_DroneBlackbox(self))
        ticks = self.cfg.t_max - view.t                      # pomdp_py counts depth in ticks (our `steps`)
        if self.cfg.drone_horizon_ticks > 0:
            ticks = min(ticks, self.cfg.drone_horizon_ticks)
        self._t_cut = view.t + ticks
        budget, n_sims = self.cfg.drone_planning_time_s, -1
        if self.cfg.drone_num_sims > 0:                      # fixed sim count: same result under any CPU load
            budget, n_sims = -1, self.cfg.drone_num_sims
        pomcp = pomdp_py.POMCP(max_depth=max(1, ticks), planning_time=budget, num_sims=n_sims,
                               discount_factor=self.cfg.drone_discount, exploration_const=self.cfg.drone_ucb_c,
                               rollout_policy=policy, show_progress=False)
        action = pomcp.plan(agent)
        self.last_info = {"help": False, "action_value": float(agent.tree[action].value),
                          "num_sims": pomcp.last_num_sims, "planning_time": pomcp.last_planning_time,
                          "drift_estimate": self.drift_estimate(view), "n_actions": len(policy.actions)}
        return action

    def root_actions(self, s: DroneState) -> List[DroneAction]:
        """What the tree chooses from: the drone_k_regions regions best by the greedy score (0 = all of them) and the
        drone_k_inspect best roof sites."""
        n, k = len(self.regions), self.cfg.drone_k_regions
        looks = []
        if self.sites is not None:
            order = np.argsort(-self.sites.scores(self._unfound(s), s.pos), kind="stable")
            looks = [DroneAction(INSPECT, int(v)) for v in order[:self.cfg.drone_k_inspect]]
        if k <= 0 or n <= k:
            return [DroneAction(EXPLORE, r) for r in range(n)] + looks
        best = np.argsort(-self.region_scores(s), kind="stable")[:k]
        return [DroneAction(EXPLORE, int(r)) for r in best] + looks

    def sample_state(self, view: DroneView, n_remaining: int) -> DroneState:
        """One imagined world: exactly n_remaining victims, cells drawn ∝ belief (rescued cells excluded)."""
        b = self._root_belief(view)
        return DroneState(sample_victims(b, n_remaining, self.rng), np.asarray(view.pos, dtype=float).copy(),
                          view.belief.copy(), view.belief > self.cfg.poi_theta, view.t)

    # ---------------- help: what the car hasn't been told, how lost it is ----------------
    def unsent_pois(self, view: DroneView) -> List[Cell]:
        """Cells above θ that weren't sent yet (and aren't rescued)."""
        if view.blocked is not None:
            self.blocked = view.blocked
        skip = set(map(tuple, view.sent_pois)) | set(map(tuple, view.rescued_cells))
        xs, ys = np.nonzero(self._masked(view.belief) > self.cfg.poi_theta)
        return [(int(i), int(j)) for i, j in zip(xs, ys) if (int(i), int(j)) not in skip]

    def drift_estimate(self, view: DroneView) -> float:
        """Expected car pose error, in cells: what the car reports if it broadcasts it, else σ_odo · √(distance since LOC)."""
        return car_error_std(view, self.cfg.sigma_odo)

    # ---------------- shared by imagination and the executor ----------------
    def macro_waypoints(self, action: DroneAction, pos, car_pos=None) -> List[Tuple[float, float]]:
        """Where an action flies, in cell coordinates. EXPLORE starts at the nearest lane waypoint."""
        if action.is_help:
            return [] if car_pos is None else [(float(car_pos[0]), float(car_pos[1]))]
        if action.kind == INSPECT:
            return [self.sites.center(action.target)]
        wps = self.regions.waypoints(action.target)
        d = [(x - pos[0]) ** 2 + (y - pos[1]) ** 2 for x, y in wps]
        return wps[d.index(min(d)):]

    def region_of(self, pos) -> int:
        return int(self._region_of_cell[self._cell_of(pos)])

    # ---------------- the imagination ----------------
    def done(self, s: DroneState) -> bool:
        return s.t >= self.cfg.t_max or len(s.victims) == 0

    def simulate_macro(self, s: DroneState, action: DroneAction):
        """Fly one macro (at most M ticks), sensing every tick. Returns (next_state, observation, reward, ticks)."""
        if self.done(s):
            return s, DroneObservation(0), 0.0, 1
        cfg = self.cfg
        belief, found = s.belief.copy(), s.found.copy()
        x, y = float(s.pos[0]), float(s.pos[1])
        victim_grid = np.zeros((cfg.grid_w, cfg.grid_h), dtype=bool)
        victim_grid[s.victims[:, 0], s.victims[:, 1]] = True
        wps = self.macro_waypoints(action, (x, y))
        wi, ticks, n_new, reward, discount = 0, 0, 0, 0.0, 1.0
        site = action.target if action.kind == INSPECT else None
        low = 0                                                # INSPECT: ticks since it started going down
        if site is not None and np.hypot(wps[0][0] - x, wps[0][1] - y) < 1e-6:
            wi = 1                                             # already there
        while True:
            step = cfg.drone_speed
            if site is not None and wi >= len(wps):
                low += 1
            while step > 1e-9 and wi < len(wps):
                dx, dy = wps[wi][0] - x, wps[wi][1] - y
                n = (dx * dx + dy * dy) ** 0.5
                if n <= step:
                    x, y = wps[wi]
                    step -= n
                    wi += 1
                else:
                    x, y, step = x + dx / n * step, y + dy / n * step, 0.0
            ticks += 1

            # Sense and update the imagined belief
            readings = []                                      # (xs, ys, P(reading | victim), P(reading | empty))
            suite = self.low_sensors if low else self.sensors
            if suite is not None:
                r = suite.sense(self._cell_of((x, y)), victim_grid, self.rng)
                lv, le = suite.likelihoods(r)
                if self.covered is not None:                   # nothing is seen under a roof
                    hidden = self.covered[r.xs, r.ys]
                    lv, le = np.where(hidden, 1.0, lv), np.where(hidden, 1.0, le)
                readings.append((r.xs, r.ys, lv, le))
            if 1 < low < self.sites_ticks:                     # looking in
                s_ = self.sites.sites[site]
                readings.append((s_.xs, s_.ys, *self.sites.likelihoods(site, self.sites.sense(site, victim_grid, self.rng))))
            for xs, ys, lv, le in readings:
                bayes_update(belief, xs, ys, lv, le)
                new = (belief[xs, ys] > cfg.poi_theta) & ~found[xs, ys]
                if new.any():
                    nx, ny = xs[new], ys[new]
                    found[nx, ny] = True
                    n_new += len(nx)
                    reward += discount * (len(nx) - cfg.false_poi_penalty * float((~victim_grid[nx, ny]).sum()))
            discount *= cfg.drone_discount
            if s.t + ticks >= cfg.t_max:
                break
            if low:                                            # once it goes down it finishes the look
                if low >= self.sites_ticks:
                    break
                continue
            if (wi >= len(wps) and site is None) or ticks >= cfg.drone_macro_ticks:
                break
        nxt = DroneState(s.victims, np.array([x, y]), belief, found, s.t + ticks)
        if cfg.drone_horizon_ticks > 0 and s.t < self._t_cut <= nxt.t < cfg.t_max:
            reward += discount * self.leaf.value(self, nxt)
        return nxt, DroneObservation(n_new), reward, ticks

    def region_scores(self, s: DroneState) -> np.ndarray:
        """Per region: unfound belief mass / (1 + distance)."""
        b = self._unfound(s)
        if self.covered is not None:                         # it can't find them there from above
            b[self.covered] = 0.0
        mass = np.bincount(self._flat_region, weights=b.ravel(), minlength=len(self.regions))
        return mass / (1.0 + np.hypot(self._rx - s.pos[0], self._ry - s.pos[1]))

    def greedy_action(self, s: DroneState) -> DroneAction:
        """Rollout policy: EXPLORE the region (or INSPECT the roof) with the most unfound belief mass / (1 + distance)."""
        regions = self.region_scores(s)
        if self.sites is not None:
            looks = self.sites.scores(self._unfound(s), s.pos)
            if looks.max() > regions.max():
                return DroneAction(INSPECT, int(np.argmax(looks)))
        return DroneAction(EXPLORE, int(np.argmax(regions)))

    # ---------------- helpers ----------------
    def _unfound(self, s: DroneState) -> np.ndarray:
        """Belief mass that isn't a POI yet, 0 where no victim can be."""
        b = np.where(s.found, 0.0, s.belief)
        if self.blocked is not None:
            b[self.blocked] = 0.0
        return b

    @property
    def sites_ticks(self) -> int:
        return self.sites.ticks if self.sites is not None else 0

    def _root_belief(self, view: DroneView) -> np.ndarray:
        b = self._masked(view.belief).copy()
        for i, j in view.rescued_cells:
            b[i, j] = 0.0
        return b

    def _masked(self, belief: np.ndarray) -> np.ndarray:
        """Belief with obstacle cells set to 0 (they can't hold victims)."""
        if self.blocked is None:
            return belief
        b = belief.copy()
        b[self.blocked] = 0.0
        return b

    def _cell_of(self, pos) -> Cell:
        return (min(max(int(pos[0]), 0), self.cfg.grid_w - 1), min(max(int(pos[1]), 0), self.cfg.grid_h - 1))


# ----------------------------------------------------------------------
# pomdp_py glue
# ----------------------------------------------------------------------
class _DroneBlackbox(pomdp_py.BlackboxModel):
    def __init__(self, planner: DroneTaskPlanner):
        self.planner = planner

    def sample(self, state, action):
        return self.planner.simulate_macro(state, action)


class _DronePolicy(pomdp_py.RolloutPolicy):
    """EXPLORE actions for the tree + greedy rollout for imagined futures below the tree."""

    def __init__(self, planner: DroneTaskPlanner, actions: List[DroneAction]):
        self.planner = planner
        self.actions = actions

    def get_all_actions(self, state=None, history=None):
        return self.actions

    def rollout(self, state, history=None):
        return self.planner.greedy_action(state)


# ----------------------------------------------------------------------
# Help rules (pluggable: any object with decide(planner, view) -> DroneAction or None)
# ----------------------------------------------------------------------
class ThresholdHelpRule:
    """Meet the car if it is probably lost (drift estimate > d0) or there are >= n0 POIs it doesn't know."""

    def decide(self, planner: "DroneTaskPlanner", view: DroneView) -> Optional[DroneAction]:
        if view.car_pos is None:
            return None
        cfg = planner.cfg
        pois = planner.unsent_pois(view)
        drift = planner.drift_estimate(view)
        enough_pois, lost = len(pois) >= cfg.help_n0, drift > cfg.help_d0
        if enough_pois and lost:
            return DroneAction(HELP_BOTH, pois=pois)
        if lost:
            return DroneAction(HELP_LOC)
        if enough_pois:
            return DroneAction(SHARE_DATA, pois=pois)
        return None


class NeverHelp:
    """Search only. Also the base's rule under VOA, which decides about help itself."""

    def decide(self, planner, view):
        return None


def make_help_rule(name: str):
    rules = {"threshold": ThresholdHelpRule, "never": NeverHelp, "voa": NeverHelp}
    if name not in rules:
        raise ValueError(f"Unknown help rule '{name}' (choose from {sorted(rules)})")
    return rules[name]()
