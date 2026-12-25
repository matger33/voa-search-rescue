"""Single-step VOA: is it worth interrupting the search to help the car now? (DESIGN.md)

Three interchangeable single-step estimators (Goshen & Keren), chosen by Config.voa_value_method:
  FuturesEvaluator (Rollout-Policy), FirstActionEvaluator, FullInformationEvaluator."""

import dataclasses
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .car_planner import CarPlanner, CarState, CarView, DriftForVOA
from .drone_planner import DronePlanner
from .drone_task_planner import HELP_BOTH, HELP_LOC, SHARE_DATA, DroneAction, car_error_std
from .grid_paths import cell_of
from .help_effect import help_is_no_op
from .voa_core import HelpOption, VOA_Core, World


MU_POI_P = 0.9              # the belief a revealed victim is sent with when μ is measured
MU_REFRESH_TICKS = 20


# ----------------------------------------------------------------------
# Shared helpers
# ----------------------------------------------------------------------
def meeting_tick(view, cfg) -> Optional[int]:
    """The tick at which the help reaches the car (simple meeting model): the drone flies straight to the
    car's current ESTIMATED position and the help gets through within R_comm. None if the car is unknown.
    Flight ticks = meeting_tick - view.t."""
    if view.car_pos is None:
        return None
    d = float(np.hypot(*(np.asarray(view.car_pos) - np.asarray(view.pos))))
    return view.t + math.ceil(max(0.0, d - cfg.r_comm) / cfg.drone_speed)


def assumed_sigma(cfg) -> float:
    """The car's odometry noise as the DRONE assumes it (None in the config = the true sigma_odo)."""
    return cfg.sigma_odo if cfg.voa_assumed_odometry_noise is None else cfg.voa_assumed_odometry_noise


@dataclass
class VoaValue:
    """VOA of one help option, in ticks of J saved (> 0 = the help is worth something)."""
    mean: float
    se: float        # standard error of the mean (how noisy; 0 if unknown)
    n: int           # number of samples behind it (worlds; 1 for first_action)


# ----------------------------------------------------------------------
# How the imagined car decides inside a played future ("futures" method). Pluggable (cfg.voa_car_policy).
# Each is called once per imagined car decision: policy(state, first) -> CarAction
# ----------------------------------------------------------------------
def car_view_of(state: CarState) -> CarView:
    """What the imagined car knows: its ESTIMATED position, its belief, how many victims are left.
    Never the true victims (the imagined car must not cheat)."""
    return CarView(t=state.t, pos=state.est_pos, belief=state.belief, n_remaining=int((~state.rescued).sum()),
                   heading=state.heading)


class GreedyCarPolicy:
    """The car's greedy rule (fastest)."""

    def __init__(self, mind: CarPlanner):
        self.mind = mind

    def __call__(self, state: CarState, first: bool):
        return self.mind.greedy_action(state)


class PomcpCarPolicy:
    """Option 1: the car's POMCP at every imagined decision, with a small budget."""

    def __init__(self, mind: CarPlanner, num_sims: int):
        self.mind = mind
        self.num_sims = num_sims

    def __call__(self, state: CarState, first: bool):
        return self.mind.decide(car_view_of(state), num_sims=self.num_sims)


class PomcpFirstCarPolicy(PomcpCarPolicy):
    """Option 2: POMCP for the imagined car's first decision, greedy afterwards."""

    def __call__(self, state: CarState, first: bool):
        if first:
            return super().__call__(state, first)
        return self.mind.greedy_action(state)


def make_car_policy(cfg, mind: CarPlanner):
    if cfg.voa_car_policy == "greedy":
        return GreedyCarPolicy(mind)
    if cfg.voa_car_policy == "pomcp":
        return PomcpCarPolicy(mind, cfg.voa_car_num_sims)
    if cfg.voa_car_policy == "pomcp_first":
        return PomcpFirstCarPolicy(mind, cfg.voa_car_num_sims)
    raise ValueError(f"Unknown voa_car_policy '{cfg.voa_car_policy}' (greedy / pomcp / pomcp_first)")


# ----------------------------------------------------------------------
# VOA evaluators: pluggable (cfg.voa_value_method). evaluate(view, options) -> one VoaValue per option.
# All options of one decision go in together, so they share the same worlds and the same no-help futures.
# ----------------------------------------------------------------------
class VoaEvaluator(ABC):

    def __init__(self, cfg, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng

    @abstractmethod
    def evaluate(self, view, options: List[HelpOption]) -> List[VoaValue]:
        ...


def help_change(before, after, option: HelpOption):
    """(how far the imagined car's estimate jumped, how much each sent cell's belief rose) for help_is_no_op."""
    jump = float(np.hypot(*before.pose_error)) if option.loc else 0.0
    rises = [float(after.belief[int(c[0]), int(c[1])] - before.belief[int(c[0]), int(c[1])]) for c in option.pois]
    return jump, rises


class FuturesEvaluator(VoaEvaluator):
    """Play whole imagined car futures in K sampled worlds, with and without each help.
    VOA = mean over worlds of (J without - J with). Same world + dice for every option; split at the meeting tick."""

    def __init__(self, cfg, rng):
        super().__init__(cfg, rng)
        self.car_body = CarPlanner(cfg, motion=DriftForVOA(assumed_sigma(cfg)))  # moves: true pos + drifting error
        self.car_mind = CarPlanner(cfg)                    # decides: like the real car, trusting its estimate
        self.car_policy = make_car_policy(cfg, self.car_mind)

    def evaluate(self, view, options):
        help_tick = meeting_tick(view, self.cfg)
        if help_tick is None:                              # car unknown: no help possible
            return [VoaValue(0.0, 0.0, 0) for _ in options]
        self.car_body.set_obstacles(view.obstacle_map)       # the imagined car drives around the same obstacles
        self.car_mind.set_obstacles(view.obstacle_map)
        worlds = VOA_Core.voa_sampler(view, self.cfg, self.rng)
        j_without = [self.play_car_future(w, view, None, help_tick) for w in worlds]
        values = []
        for option in options:
            diffs = np.array([j0 - j if (j := self.play_car_future(w, view, option, help_tick)) is not None else 0.0
                              for w, j0 in zip(worlds, j_without)])
            se = float(diffs.std(ddof=1) / math.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
            values.append(VoaValue(float(diffs.mean()), se, len(diffs)))
        return values

    def poi_worth(self, view) -> float:
        """μ from scratch: J saved, on average, by telling the car (at the meeting tick) about ONE of the victims.
        Used until VOA has valued a real POI help."""
        help_tick = meeting_tick(view, self.cfg)
        if help_tick is None or self.cfg.n_victims <= len(view.rescued_cells):
            return 0.0
        self.car_body.set_obstacles(view.obstacle_map)
        self.car_mind.set_obstacles(view.obstacle_map)
        diffs = []
        for w in VOA_Core.voa_sampler(view, self.cfg, self.rng):       # victims are in random order: take the first
            option = HelpOption(SHARE_DATA, ((int(w.victims[0][0]), int(w.victims[0][1]), MU_POI_P),))
            j = self.play_car_future(w, view, option, help_tick)
            diffs.append(0.0 if j is None else self.play_car_future(w, view, None, help_tick) - j)
        return max(0.0, float(np.mean(diffs)))

    def play_car_future(self, world: World, view, option: HelpOption = None, help_tick: int = None) -> float:
        """J (ticks of victim waiting, from now on) of the car's future in this world.

        option=None: no help. The future is still cut at help_tick (the car re-decides there), so the futures
        with and without help are identical up to the help. help_tick=None: no cut at all.
        Returns None (= VOA 0 in this world, the future isn't played) if voa_skip_no_op_help and the help changes
        nothing for the car in this world (voa/help_effect.py)."""
        body, cfg = self.car_body, self.cfg
        body.rng = np.random.default_rng(world.seed)            # same dice for every option in this world
        self.car_mind.rng = np.random.default_rng(world.seed + 1)
        car = VOA_Core.to_car_state(world, view, cfg)

        before_help = help_tick is not None
        first, J = True, 0.0
        while not body.done(car):
            if before_help and car.t >= help_tick:              # the help arrives (applied before the car moves)
                if option is not None:
                    before = car
                    car = body.apply_help(car, loc=option.loc, pois=option.pois)
                    if cfg.voa_skip_no_op_help and help_is_no_op(cfg, *help_change(before, car, option)):
                        return None
                before_help = False
            action = self.car_policy(car, first)
            first = False
            limit = help_tick - car.t if before_help else None  # stop the macro at the help tick
            car, _, reward, _ = body.simulate_macro(car, action, max_ticks=limit,
                                                    stop_on_candidate=cfg.voa_car_redecide_on_candidate)
            J -= reward
        return J


class FirstActionEvaluator(VoaEvaluator):
    """First-Action (Goshen & Keren): the car's POMCP root value with the help - without, from one planning step.

    The car plans in the DRONE's sampled worlds (victims from the drone's sampler, pose error included, drifting on).
    The help is pending in the imagined state and arrives at the meeting tick, inside the search tree; without help
    the future is cut at the same tick. With and without use the same worlds and the same dice.
    cfg.voa_first_action_repeats independent repeats give the standard error."""

    def __init__(self, cfg, rng):
        super().__init__(cfg, rng)
        self.car_planner = CarPlanner(cfg, motion=DriftForVOA(assumed_sigma(cfg)))

    def evaluate(self, view, options):
        help_tick = meeting_tick(view, self.cfg)
        if help_tick is None:
            return [VoaValue(0.0, 0.0, 0) for _ in options]
        python_random = random.getstate()                    # pomdp_py draws particles with it: leave it as it was
        repeats = max(1, self.cfg.voa_first_action_repeats)
        diffs = np.zeros((repeats, len(options)))
        for r in range(repeats):
            worlds = VOA_Core.voa_sampler(view, self.cfg, self.rng)
            seed = int(self.rng.integers(2 ** 31))
            without = self.root_value(view, worlds, HelpOption("NONE"), help_tick, seed)
            diffs[r] = [self.root_value(view, worlds, o, help_tick, seed) - without for o in options]
        random.setstate(python_random)
        se = diffs.std(axis=0, ddof=1) / math.sqrt(repeats) if repeats > 1 else np.zeros(len(options))
        return [VoaValue(float(m), float(e), repeats) for m, e in zip(diffs.mean(axis=0), se)]

    def root_value(self, view, worlds, option: HelpOption, help_tick: int, seed: int) -> float:
        """The car's POMCP root value (= minus the expected J from now) if `option` arrives at help_tick."""
        cfg = self.cfg
        states = [VOA_Core.to_car_state(w, view, cfg) for w in worlds]
        for s in states:
            s.pending_help = (help_tick, option.loc, option.pois)
        car_view = CarView(t=view.t, pos=np.asarray(view.car_pos, dtype=float), belief=states[0].belief,
                           n_remaining=cfg.n_victims - len(view.rescued_cells), blocked=view.blocked,
                           obstacle_map=view.obstacle_map, heading=view.car_heading)
        self.car_planner.rng = np.random.default_rng(seed)
        random.seed(seed)
        self.car_planner.decide(car_view, num_sims=cfg.voa_first_action_num_sims, particles=states,
                                help_cells=[(i, j) for i, j, _ in option.pois])
        return self.car_planner.last_info["root_value"]


class FullInformationEvaluator(VoaEvaluator):
    """Full-Information (Goshen & Keren), adapted to help that is information.

    The original: per sampled state, the value U(s) of the best DETERMINISTIC plan for an agent that sees the whole
    state; VOA = mean of U with help - U without. Taken literally, that is always 0 here: an agent that sees where
    the victims and itself are gains nothing from being told. So the plan is still deterministic and optimal, and is
    made knowing the sampled state, but it can only use what the car's MAP lets it do:
      GOTO    a victim that is marked in the car's map, if the car really ends up in its cell (its pose error e shifts
              where it goes). Marks: a sent POI is in the true frame (lands at v - e); the car's own sighting was
              recorded with its error (lands at v). Takes the driving distance, 1 cell per tick.
      SWEEP   the victim's EXPLORE region until the sweep passes it. Always possible, usually slower.
    The help changes the map (POI: new marks) and the error (LOC: e = 0, which also spoils the car's own old marks)
    from the meeting tick on. The plan = the order of victims with the least total waiting (beam search; exact up to
    5 victims). No drift growth and no sensing noise: the most likely outcome."""

    BEAM = 30

    def __init__(self, cfg, rng):
        super().__init__(cfg, rng)
        self.car = CarPlanner(cfg)            # for its regions
        self.b = np.array(self.car.regions.bounds)
        self.paths = [self._path(self.car.regions.waypoints(k)) for k in range(len(self.car.regions))]

    @staticmethod
    def _path(wps):
        """(points every half cell along a sweep, length up to each point, length up to each waypoint, waypoints)."""
        w = np.array(wps, dtype=float)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(w, axis=0).T))])
        s = np.arange(0.0, cum[-1] + 0.25, 0.5)
        return np.stack([np.interp(s, cum, w[:, 0]), np.interp(s, cum, w[:, 1])], axis=1), s, cum, w

    def evaluate(self, view, options):
        help_tick = meeting_tick(view, self.cfg)
        if help_tick is None:
            return [VoaValue(0.0, 0.0, 0) for _ in options]
        worlds = VOA_Core.voa_sampler(view, self.cfg, self.rng)
        diffs = np.zeros((len(worlds), len(options)))
        for k, w in enumerate(worlds):
            car = VOA_Core.to_car_state(w, view, self.cfg)
            drive, sweep = self.travel_times(car, view)
            before = self.landable(car.belief, view.sent_pois, w.victims, w.pose_error, w.pose_error)
            without = self.plan_cost(view.t, drive, sweep, before, before, help_tick)
            for m, o in enumerate(options):
                helped = self.car.apply_help(car, loc=o.loc, pois=o.pois)
                sent = list(view.sent_pois) + [(i, j) for i, j, _ in o.pois]
                after = self.landable(helped.belief, sent, w.victims, helped.pose_error, w.pose_error)
                diffs[k, m] = without - self.plan_cost(view.t, drive, sweep, before, after, help_tick)
        se = diffs.std(axis=0, ddof=1) / math.sqrt(len(worlds)) if len(worlds) > 1 else np.zeros(len(options))
        return [VoaValue(float(m), float(e), len(worlds)) for m, e in zip(diffs.mean(axis=0), se)]

    def landable(self, belief, sent, victims, error, sighting_error):
        """(n,) bool: a GOTO really gets the car to this victim (see the class docstring)."""
        sent, theta = set(map(tuple, sent)), self.cfg.candidate_theta
        out = []
        for i, j in victims:
            i, j = int(i), int(j)
            ok = (i, j) in sent and belief[i, j] > theta and np.abs(error).max() < 0.5      # still inside the cell
            si, sj = int(np.floor(i + 0.5 + sighting_error[0])), int(np.floor(j + 0.5 + sighting_error[1]))
            if not ok and self.cfg.in_grid(si, sj) and (si, sj) not in sent and belief[si, sj] > theta:
                ok = np.abs(sighting_error - error).max() < 0.5
            out.append(bool(ok))
        return np.array(out, dtype=bool)

    def travel_times(self, car: CarState, view):
        """drive[a, v], sweep[a, v]: ticks from place a (0 = the car now, 1.. = the victims) to victim v."""
        cfg, omap = self.cfg, view.obstacle_map
        places = np.vstack([car.true_pos, car.victims + 0.5])
        n = len(car.victims)
        if omap is None or omap.open:
            dist_to = lambda p: np.hypot(places[:, 0] - p[0], places[:, 1] - p[1])
        else:
            cells = [omap.nearest_free(cell_of(p, cfg.grid_w, cfg.grid_h)) for p in places]
            idx = tuple(np.array(cells).T)
            dist_to = lambda p: omap.distance_from(omap.nearest_free(cell_of(p, cfg.grid_w, cfg.grid_h)))[idx]
        drive, sweep = np.zeros((n + 1, n)), np.zeros((n + 1, n))
        for v in range(n):
            p = places[v + 1]
            drive[:, v] = dist_to(p)
            region = int(np.nonzero((self.b[:, 0] <= p[0]) & (p[0] < self.b[:, 1]) & (self.b[:, 2] <= p[1]) & (p[1] < self.b[:, 3]))[0][0])
            pts, s, cum, wps = self.paths[region]
            gap = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])
            at, off = s[int(np.argmin(gap))], float(gap.min())       # where on the sweep the car passes the victim
            to_wp = np.stack([dist_to(w) for w in wps])                  # (waypoints, places)
            first = np.argmin(np.hypot(wps[:, 0][:, None] - places[:, 0], wps[:, 1][:, None] - places[:, 1]), axis=0)
            along = at - cum[first]
            along = np.where(along < 0, cum[-1] + along, along)        # started past it: once around
            sweep[:, v] = to_wp[first, np.arange(n + 1)] + along + off
        return drive, sweep

    def plan_cost(self, t0, drive, sweep, goto_before, goto_after, help_tick) -> float:
        """The least total waiting (victim-ticks from now) over the orders of rescuing the victims."""
        t_max, n = self.cfg.t_max, drive.shape[1]
        beam = {(0, 0): (0.0, float(t0))}                              # (rescued set, place) -> (waiting so far, time)
        for _ in range(n):
            nxt = {}
            for (done, at), (cost, t) in beam.items():
                for v in range(n):
                    if done >> v & 1:
                        continue
                    arrive = t + sweep[at, v]
                    if goto_before[v] and t < help_tick:
                        arrive = min(arrive, t + drive[at, v])
                    if goto_after[v]:
                        arrive = min(arrive, max(t, help_tick) + drive[at, v])
                    arrive = min(arrive, t_max)
                    key, c = (done | 1 << v, v + 1), cost + arrive - t0
                    if key not in nxt or c < nxt[key][0]:
                        nxt[key] = (c, arrive)
            beam = dict(sorted(nxt.items(), key=lambda kv: kv[1])[:self.BEAM])
        return min(c for c, _ in beam.values())


def make_voa_evaluator(cfg, rng) -> VoaEvaluator:
    if cfg.voa_value_method == "futures":
        return FuturesEvaluator(cfg, rng)
    if cfg.voa_value_method == "first_action":
        return FirstActionEvaluator(cfg, rng)
    if cfg.voa_value_method == "full_information":
        return FullInformationEvaluator(cfg, rng)
    raise ValueError(f"Unknown voa_value_method '{cfg.voa_value_method}' (futures / first_action / full_information)")


# ----------------------------------------------------------------------
# The single-step VOA drone: a decorator around any base drone planner
# ----------------------------------------------------------------------
class SingleStepVoa(DronePlanner):
    """A drone planner wrapping another drone planner.

    Each decision: ask the base what it would do, value each help option with self.evaluator, and help instead
    only if it pays off. Everything else (waypoints, unsent POIs) is the base's.
    The base's own help rule must be "never" (VOA decides about help)."""

    def __init__(self, base_drone_planner: DronePlanner, cfg, seed=None):
        self.base = base_drone_planner        #a DroneTaskPlanner made with help_rule=NeverHelp(), given from outside
        self.cfg = cfg
        self.rng = np.random.default_rng(seed) # for sampling the worlds
        self.evaluator = make_voa_evaluator(cfg, self.rng)   # pluggable: how VOA is valued
        self.mu_sum, self.mu_n = 0.0, 0       # running average of VOA(POI) per POI
        self._mu_eval = FuturesEvaluator(cfg, np.random.default_rng(None if seed is None else seed + 1))   # measures μ before that
        self._mu_measured = None              # (tick, value) of the last such measurement
        self.last_help_t = None               # tick of the last decision to help (for the cooldown)
        self.last_info = {}

    # ------------------------------------------------------------------
    # The decision
    # VOA = avg over worlds of (car J without help - car J with help)   (same seed, split at the meeting tick)
    #   judged cautiously: VOA - z * its standard error (z = voa_confidence_z)
    # drone loss (POIs), cfg.voa_drone_loss:
    #   "resume_from_car": max(0, V_now - γ^flight * V_after)
    #       V_now   = the base's search value from here, now
    #       V_after = the base's search value from the car's position at the meeting tick (where helping leaves us)
    #   "search_value": V_now, plus λ * flight ticks in J
    # base utility L_H = μ * drone loss   (μ = J per POI: running average of VOA(POI) / #POIs; until the first real
    #   one it is measured by revealing one victim, see mu(). With μ = 0 helping would be free)
    # help if cautious VOA - flight cost > base utility + δ, else the base action
    # TODO (intercept): fly to where the car WILL be at the meeting (its broadcast goal / planned path), not where
    #   it is now; matters in big worlds where the car moves a lot during the flight.
    # ------------------------------------------------------------------
    def decide(self, view):
        base_action = self.base.decide(view)
        base_info = dict(self.base.last_info)
        self.last_info = {**base_info, "voa": []}

        if self.in_cooldown(view):                        # helped recently: just search
            self.last_info["cooldown"] = True
            return base_action
        options = self.help_options(view)
        if not options:                                   # car unknown: nothing to value
            return base_action

        values = self.evaluator.evaluate(view, options)
        self.update_mu(options, values)
        loss, cost = self.drone_loss(view, base_info)
        mu = self.mu(view)
        base_utility = mu * loss

        # Each option is judged by a CAUTIOUS estimate: mean - z * standard error (z = cfg.voa_confidence_z),
        # so a help that only looks good by luck (noisy VOA) doesn't win
        scores = [v.mean - self.cfg.voa_confidence_z * v.se - cost for v in values]
        best = int(np.argmax(scores))
        help_wins = scores[best] > base_utility + self.cfg.voa_margin_to_choose

        self.last_info.update({
            "voa": [(o.kind, len(o.pois), v.mean, v.se) for o, v in zip(options, values)],
            "flight_cost": cost, "drone_loss": loss, "base_utility": base_utility, "mu": mu,
            "help": help_wins,
        })
        if help_wins:
            self.last_help_t = view.t
            option = options[best]
            return DroneAction(option.kind, pois=[(i, j) for i, j, _ in option.pois])
        return base_action

    def in_cooldown(self, view) -> bool:
        """True within cfg.voa_help_cooldown_ticks of the last decision to help."""
        return self.last_help_t is not None and view.t - self.last_help_t < self.cfg.voa_help_cooldown_ticks

    def help_options(self, view) -> List[HelpOption]:
        """What the drone could give the car now: LOC always; POI and BOTH if it has unsent POIs."""
        if view.car_pos is None:
            return []
        pois = tuple((i, j, float(view.belief[i, j])) for i, j in self.base.unsent_pois(view))
        options = [HelpOption(HELP_LOC)]
        if pois:
            options += [HelpOption(SHARE_DATA, pois), HelpOption(HELP_BOTH, pois)]
        return options

    def drone_loss(self, view, base_info) -> tuple:
        """(what helping costs the drone's search, in POIs; flight cost in J). See the decision comment above."""
        v_now = float(base_info.get("action_value", 0.0))
        if self.cfg.voa_drone_loss == "search_value":
            return v_now, self.flight_cost(view)
        if self.cfg.voa_drone_loss != "resume_from_car":
            raise ValueError(f"Unknown voa_drone_loss '{self.cfg.voa_drone_loss}' (resume_from_car / search_value)")
        t_meet = meeting_tick(view, self.cfg)
        v_after = self.base.value(self.view_after_help(view, t_meet))
        loss = max(0.0, v_now - self.cfg.drone_discount ** (t_meet - view.t) * v_after)
        self.last_info.update({"v_now": v_now, "v_after": v_after})
        return loss, 0.0

    def view_after_help(self, view, t_meet: int):
        """The drone's view if it helps: at the car's position, at the meeting tick, knowing what it knows now."""
        return dataclasses.replace(view, t=t_meet, pos=np.asarray(view.car_pos, dtype=float).copy())

    def flight_cost(self, view) -> float:
        """λ * flight ticks to the car (the drone's search time lost)."""
        return self.cfg.voa_flight_cost_multiplier * (meeting_tick(view, self.cfg) - view.t)

    def update_mu(self, options, values):
        """Feed μ with this decision's POI-only VOA, per POI."""
        for o, v in zip(options, values):
            if o.kind == SHARE_DATA and o.pois:
                self.mu_sum += v.mean / len(o.pois)
                self.mu_n += 1

    def mu(self, view) -> float:
        """J per POI, never negative: the running average of VOA(POI) / #POIs. Before the first POI valuation:
        cfg.voa_mu_default, or if that is None, measured now (and again every MU_REFRESH_TICKS)."""
        if self.mu_n:
            return max(0.0, self.mu_sum / self.mu_n)
        if self.cfg.voa_mu_default is not None:
            return self.cfg.voa_mu_default
        if self._mu_measured is None or view.t - self._mu_measured[0] >= MU_REFRESH_TICKS:
            self._mu_measured = (view.t, self._mu_eval.poi_worth(view))
        return self._mu_measured[1]

    def meeting_tick(self, view):
        return meeting_tick(view, self.cfg)

    # ------------------------------------------------------------------
    # The rest of the interface: the base's
    # ------------------------------------------------------------------
    def macro_waypoints(self, action, pos, car_pos=None):
        return self.base.macro_waypoints(action, pos, car_pos)

    def unsent_pois(self, view):
        return self.base.unsent_pois(view)
