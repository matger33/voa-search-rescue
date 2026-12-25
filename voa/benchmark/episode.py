"""One offline episode: the true world + both robots, tick by tick.

CarLite / DroneLite are the ROS executors without ROS: they keep the belief, decide when to re-plan, turn
macro-actions into motion, and handle rescues and help. They call the REAL planners (decide(view)), so a
policy that works here is the same object that runs in Gazebo.

One tick:
  1. the car broadcasts (estimated position, rescued cells, distance since LOC, its belief)
  2. whoever needs to decides (car: events + max interval; drone: every M ticks, sweep done, new POI)
  3. both move
  4. time passes (J += victims still waiting)
  5. rescue check, sensing, belief updates
  6. if the drone is helping and the radio reaches the car, the help is delivered

Differences from the executors (kept small on purpose):
  - the drone tries to send help every tick (the executor retries every second)
"""

import random
import time
from typing import Optional

import numpy as np

from ..belief import P_MIN, GridBelief, combine
from ..car_planner import EXPLORE as CAR_EXPLORE, CarPlanner, CarView, own_pose_std
from ..config import Config
from ..drone_task_planner import HELP_BOTH, HELP_LOC, INSPECT, SHARE_DATA, DroneView
from ..help_effect import help_changes_plan
from ..homing import homing_offset
from ..roofs import LOOK, roof_sites
from ..sensors import SensorSuite
from .policies import make_drone_planner
from .truth_sim import TruthParams, TruthWorld
from .worlds import WorldSpec

PARKED_TIMEOUT_TICKS = 2      # the drone gives up a meeting if it sits at the car's broadcast pose this long


def raw_cell(pos):
    """Integer cell, not clamped (an estimate with an error may lie outside the grid)."""
    return int(np.floor(pos[0])), int(np.floor(pos[1]))


# ----------------------------------------------------------------------
# The car (car_executor.py without ROS)
# ----------------------------------------------------------------------
class CarLite:

    def __init__(self, cfg: Config, seed: int, obstacles=None):
        self.cfg = cfg
        self.obstacles = obstacles            # the car knows the obstacle map (as SLAM would give it)
        self.planner = CarPlanner(cfg, seed=seed, obstacles=obstacles)
        self.suites = {c.name: SensorSuite([c], cfg.grid_w, cfg.grid_h) for c in cfg.car_sensors}
        self.belief = GridBelief(cfg.grid_w, cfg.grid_h, cfg.n_victims / (cfg.grid_w * cfg.grid_h))
        self.rescued_cells = []
        self.dist_since_loc = 0.0
        self.waypoints = []           # the current macro's waypoints, in the car's ESTIMATED frame
        self.aim = None               # the TRUE point the current waypoint was sent as (waypoint - error then)
        self.aim_wp = None            # ... and that waypoint (estimated frame), to resume it after homing
        self.homing_aim = None        # car_homing: the TRUE point a camera sighting was sent as (see voa/homing.py)
        self.needs_decision = True
        self.last_decision_t = 0
        self.n_decisions = 0
        self.action = None            # the current macro-action

    def broadcast(self, world: TruthWorld) -> dict:
        return {"est": world.car_est.copy(), "rescued_cells": list(self.rescued_cells),
                "dist_since_loc": self.dist_since_loc, "belief": self.belief.p.copy(),
                "heading": getattr(world, "car_heading", 0.0),
                "pose_std": own_pose_std(self.cfg, self.dist_since_loc) if self.cfg.car_models_own_drift else None}

    def maybe_decide(self, world: TruthWorld):
        if world.t - self.last_decision_t >= self.cfg.max_replan_interval_s / self.cfg.tick_s:
            sweeping = self.action is not None and self.action.kind == CAR_EXPLORE and (self.waypoints or self.aim is not None)
            if not (self.cfg.car_finish_sweep and sweeping):      # car_finish_sweep: the timer doesn't cut a sweep
                self.needs_decision = True
        if not self.needs_decision:
            return
        self.needs_decision = False
        self.last_decision_t = world.t
        self.n_decisions += 1
        view = CarView(t=world.t, pos=world.car_est.copy(), belief=self.belief.p.copy(),
                       n_remaining=self.cfg.n_victims - len(self.rescued_cells),
                       blocked=None if self.obstacles is None else self.obstacles.blocked,
                       obstacle_map=self.obstacles, heading=getattr(world, "car_heading", 0.0))
        action = self.planner.decide(view, pose_error_std=own_pose_std(self.cfg, self.dist_since_loc))
        self.action = action
        self.waypoints = list(self.planner.macro_waypoints(action, view.pos))
        self.aim = None

    def move(self, world: TruthWorld):
        """1 cell along the waypoints. Like Nav2 in the executor: each waypoint is sent shifted by the error
        at that moment, so the car really ends up off by its error."""
        step = 1.0
        while step > 1e-9:
            if self.homing_aim is not None:                    # homing comes first; the plan waits
                moved, arrived = world.move_car(self.homing_aim, step)
                step -= moved
                self.dist_since_loc += moved
                if arrived:
                    self.homing_aim = None
                continue
            if self.aim is None:
                if not self.waypoints:
                    self.needs_decision = True
                    return
                self.aim_wp = self.waypoints.pop(0)
                self.aim = np.asarray(self.aim_wp, dtype=float) - world.car_error
            moved, arrived = world.move_car(self.aim, step)
            step -= moved
            self.dist_since_loc += moved
            if arrived:
                self.aim = None

    def sense(self, world: TruthWorld, detections: dict):
        """Detections come relative to the car; it places them around the cell it THINKS it's on."""
        ec = raw_cell(world.car_est)
        theta = self.cfg.candidate_theta
        for name, hits in detections.items():
            suite = self.suites[name]
            reading = suite.reading_from_cells(ec, [(ec[0] + di, ec[1] + dj) for di, dj in hits],
                                               getattr(world, "seen", {}).get(("car", name)))
            lv, le = suite.likelihoods(reading)
            before = self.belief.p[reading.xs, reading.ys].copy()
            self.belief.update(reading.xs, reading.ys, lv, le)
            if np.any((before <= theta) & (self.belief.p[reading.xs, reading.ys] > theta)):
                self.needs_decision = True                        # new candidate
        if self.cfg.car_homing and self.homing_aim is None:
            off = homing_offset(detections.get("camera", []))
            if off is not None:
                # Sent like a Nav2 goal: (estimate + offset) - error = true position + offset
                self.homing_aim = world.car_est + off - world.car_error
                if self.aim is not None:                          # resume the interrupted waypoint afterwards
                    self.waypoints.insert(0, self.aim_wp)
                    self.aim = None

    def on_rescue(self, world: TruthWorld, cell):
        self.rescued_cells.append(cell)
        self.homing_aim = None
        ei, ej = raw_cell(world.car_est)                          # it marks the cell it THINKS it's on
        if self.cfg.in_grid(ei, ej):
            self.belief.set(ei, ej, P_MIN)
        self.needs_decision = True

    def on_help(self, world: TruthWorld, loc: bool, pois):
        prior = self.cfg.n_victims / (self.cfg.grid_w * self.cfg.grid_h)
        jump, rises = 0.0, []
        if loc:
            jump = float(np.hypot(*world.car_error))              # how far the car's estimate jumps
            world.reset_car_error()
            self.dist_since_loc = 0.0
        for i, j, p in pois:
            if self.cfg.in_grid(i, j):
                before = float(self.belief.p[i, j])
                self.belief.set(i, j, float(combine(before, p, prior)))
                rises.append(float(self.belief.p[i, j]) - before)
        if not help_changes_plan(self.cfg, jump, rises):
            return                                                # changed nothing: keep driving the plan
        self.waypoints, self.aim = [], None
        self.needs_decision = True                                # "help arrived" event


# ----------------------------------------------------------------------
# The drone (drone_executor.py without ROS)
# ----------------------------------------------------------------------
class DroneLite:

    def __init__(self, cfg: Config, planner, share_car_belief: bool = True, obstacles=None, covered=None):
        self.cfg = cfg
        self.obstacles = obstacles            # for the car's sake (VOA's imagined car); the drone flies over
        self.covered = covered                # (W, H) bool: cells under a roof, which the drone can't see into
        self.sites = roof_sites(cfg, covered, obstacles)      # the roofs it can look under
        self.low = 0                          # INSPECT: ticks since it started going down (0 = it is up)
        self.planner = planner
        self.share_car_belief = share_car_belief
        self.suites = {c.name: SensorSuite([c], cfg.grid_w, cfg.grid_h) for c in cfg.drone_sensors}
        self.belief = GridBelief(cfg.grid_w, cfg.grid_h, cfg.n_victims / (cfg.grid_w * cfg.grid_h))
        self.sent_pois = set()
        self.sent_poi_p = {}          # cell -> the p sent with it (for VOA's sampler)
        self.action = None
        self.waypoints = []
        self.needs_decision = True
        self.last_decision_t = 0
        self.parked_ticks = 0
        self.n_decisions = 0
        self.helps = []               # (tick, kind, n_pois, car error before, in cells)
        self.decision_s = []          # thinking time of every decision

    def view(self, world: TruthWorld, bc: dict) -> DroneView:
        return DroneView(t=world.t, pos=world.drone_pos.copy(), belief=self.belief.p.copy(),
                         rescued_cells=list(bc["rescued_cells"]), sent_pois=sorted(self.sent_pois),
                         sent_poi_p=dict(self.sent_poi_p),
                         car_pos=bc["est"].copy(), car_dist_since_loc=bc["dist_since_loc"],
                         car_pose_std=bc.get("pose_std"), car_heading=bc.get("heading", 0.0),
                         car_belief=bc["belief"] if self.share_car_belief else None,
                         blocked=None if self.obstacles is None else self.obstacles.blocked,
                         obstacle_map=self.obstacles, covered=self.covered)

    def maybe_decide(self, world: TruthWorld, bc: dict):
        if self.low:                                              # once it goes down it finishes the look
            if self.low < self.sites.ticks:
                return
            self.low, self.needs_decision = 0, True               # up again
        helping = self.action is not None and self.action.is_help
        if not helping and world.t - self.last_decision_t >= self.cfg.drone_macro_ticks:
            self.needs_decision = True                            # re-decide every M ticks
        if not self.needs_decision:
            return
        self.needs_decision = False
        self.last_decision_t = world.t
        self.n_decisions += 1
        view = self.view(world, bc)
        start = time.perf_counter()
        self.action = self.planner.decide(view)
        self.decision_s.append(time.perf_counter() - start)
        self.parked_ticks = 0
        self.waypoints = [] if self.action.is_help else list(self.planner.macro_waypoints(self.action, view.pos))

    def move(self, world: TruthWorld, bc: dict):
        """drone_speed cells along the sweep, or straight to the car's broadcast pose when helping."""
        step = self.cfg.drone_speed
        if self.action is not None and self.action.is_help:
            _, arrived = world.move_drone(bc["est"], step)
            self.parked_ticks = self.parked_ticks + 1 if arrived else 0
            return
        if self.action is not None and self.action.kind == INSPECT:
            if not self.low and self.waypoints and world.move_drone(self.waypoints[0], step)[0] > 1e-6:
                return                                            # still flying there
            self.low += 1
            return
        while step > 1e-9:
            if not self.waypoints:
                self.needs_decision = True                        # sweep done
                return
            moved, arrived = world.move_drone(self.waypoints[0], step)
            step -= moved
            if arrived:
                self.waypoints.pop(0)

    def report_height(self, world: TruthWorld):
        """Tell the world whether the drone went down (INSPECT) and which roof it looks under now."""
        world.drone_low = self.low > 0
        world.drone_look = self.action.target if 1 < self.low < 2 + self.cfg.drone_look_ticks else None

    def sense(self, world: TruthWorld, detections: dict, rescued_cells):
        cell = raw_cell(world.drone_pos)
        theta = self.cfg.poi_theta
        for name, hits in detections.items():
            if name == LOOK:                                      # looking under a roof
                site = world.drone_look
                s = self.sites.sites[site]
                seen = {(cell[0] + di, cell[1] + dj) for di, dj in hits}
                xs, ys = s.xs, s.ys
                lv, le = self.sites.likelihoods(site, np.array([c in seen for c in zip(xs.tolist(), ys.tolist())]))
            else:
                suite = self.suites[name]
                reading = suite.reading_from_cells(cell, [(cell[0] + di, cell[1] + dj) for di, dj in hits],
                                                   getattr(world, "seen", {}).get(("drone", name)))
                xs, ys = reading.xs, reading.ys
                lv, le = suite.likelihoods(reading)
                if self.covered is not None:                      # it sees nothing under a roof: no evidence
                    hidden = self.covered[xs, ys]
                    lv, le = np.where(hidden, 1.0, lv), np.where(hidden, 1.0, le)
            before = self.belief.p[xs, ys].copy()
            self.belief.update(xs, ys, lv, le)
            if np.any((before <= theta) & (self.belief.p[xs, ys] > theta)):
                if self.action is None or not self.action.is_help:
                    self.needs_decision = True                    # new POI (a help in progress isn't interrupted)
        for i, j in rescued_cells:                                # nobody is waiting there any more
            self.belief.set(i, j, P_MIN)

    def try_help(self, world: TruthWorld, bc: dict, car: CarLite):
        """Deliver the help if the radio reaches the car; give up if parked at its broadcast pose and it doesn't."""
        if self.action is None or not self.action.is_help:
            return
        if not world.radio_ok():
            if self.parked_ticks > PARKED_TIMEOUT_TICKS:
                self.action = None
                self.needs_decision = True
            return
        kind = self.action.kind
        # The POIs are those unsent NOW (the drone may have found more on the way)
        cells = self.planner.unsent_pois(self.view(world, bc)) if kind in (SHARE_DATA, HELP_BOTH) else []
        pois = [(i, j, float(self.belief.p[i, j])) for i, j in cells]
        self.helps.append((world.t, kind, len(cells), float(np.hypot(*world.car_error))))
        car.on_help(world, loc=kind in (HELP_LOC, HELP_BOTH), pois=pois)
        for i, j, p in pois:
            self.sent_pois.add((i, j))
            self.sent_poi_p[(i, j)] = p
        self.action = None
        self.needs_decision = True


# ----------------------------------------------------------------------
# One episode
# ----------------------------------------------------------------------
def run_episode(cfg: Config, spec: WorldSpec, policy: str, truth: Optional[TruthParams] = None,
                share_car_belief: bool = True, record: bool = False) -> dict:
    """Play one episode to the end. Same spec + same policy -> same result.
    record=True adds r["trace"] (per-tick positions + events) for voa/benchmark/visualize.py; it only watches,
    so J and every decision are identical with or without it."""
    start = time.time()
    random.seed(spec.seed)        # pomdp_py draws particles with Python's `random`: seed it, or runs differ
    covered = None
    if cfg.roofs_hide_from_drone and spec.covered:
        covered = np.zeros((cfg.grid_w, cfg.grid_h), dtype=bool)
        covered[tuple(np.array(spec.covered).T)] = True
    world = TruthWorld(cfg, spec.victims, spec.car_start, spec.drone_start, seed=spec.seed, params=truth,
                       obstacles=spec.obstacles, covered=covered)
    car = CarLite(cfg, seed=spec.seed + 1, obstacles=spec.obstacles)
    drone = DroneLite(cfg, make_drone_planner(cfg, policy, seed=spec.seed + 2), share_car_belief, spec.obstacles, covered)
    max_error = 0.0
    trace = Trace(world) if record else None

    while not world.done():
        bc = car.broadcast(world)
        car.maybe_decide(world)
        drone.maybe_decide(world, bc)
        car.move(world)
        drone.move(world, bc)
        drone.report_height(world)
        world.tick()
        cell = world.check_rescue()
        if cell is not None:
            car.on_rescue(world, cell)
        car.sense(world, world.detect("car"))
        bc = car.broadcast(world)
        drone.sense(world, world.detect("drone"), bc["rescued_cells"])
        n_helps_before, sent_before = len(drone.helps), set(drone.sent_pois)
        drone.try_help(world, bc, car)
        max_error = max(max_error, float(np.hypot(*world.car_error)))
        if trace is not None:
            trace.tick(world, car, drone, cell, n_helps_before, sent_before)

    kinds = [h[1] for h in drone.helps]
    return {"policy": policy, "world": spec.seed, "level": spec.level, "tiles": spec.tiles,
            "drone_far": spec.drone_far, "grid": cfg.grid_w,
            "J": world.J,
            "rescued": int(world.rescued.sum()), "n_victims": len(spec.victims), "t_end": world.t,
            "helps": len(drone.helps), "helps_loc": kinds.count(HELP_LOC), "helps_poi": kinds.count(SHARE_DATA),
            "helps_both": kinds.count(HELP_BOTH), "help_log": drone.helps, "max_car_error": max_error,
            "car_decisions": car.n_decisions, "drone_decisions": drone.n_decisions,
            "drone_ms": 1000 * float(np.mean(drone.decision_s)) if drone.decision_s else 0.0,
            "wall_s": time.time() - start, **({"trace": trace.as_dict()} if trace is not None else {})}




class Trace:
    """Per-tick record of an episode for the pictures. Only watches."""

    def __init__(self, world: TruthWorld):
        self.car_true = [world.car_true.tolist()]
        self.car_est = [world.car_est.tolist()]
        self.drone = [world.drone_pos.tolist()]
        self.car_err = [float(np.hypot(*world.car_error))]
        self.rescues = []             # [tick, i, j]
        self.helps = []               # [tick, kind, car x, car y] (the car's true position)
        self.pois = []                # [tick, i, j] cells sent
        self.actions = []             # [tick, "car" / "drone", action] at every decision
        self._n_car = self._n_drone = 0

    def tick(self, world, car, drone, rescued_cell, n_helps_before, sent_before):
        self.car_true.append(world.car_true.tolist())
        self.car_est.append(world.car_est.tolist())
        self.drone.append(world.drone_pos.tolist())
        self.car_err.append(float(np.hypot(*world.car_error)))
        if rescued_cell is not None:
            self.rescues.append([world.t, int(rescued_cell[0]), int(rescued_cell[1])])
        for h in drone.helps[n_helps_before:]:
            self.helps.append([world.t, h[1], float(world.car_true[0]), float(world.car_true[1])])
        for i, j in sorted(drone.sent_pois - sent_before):
            self.pois.append([world.t, int(i), int(j)])
        if car.n_decisions > self._n_car:
            self._n_car = car.n_decisions
            self.actions.append([world.t, "car", repr(car.action)])
        if drone.n_decisions > self._n_drone:
            self._n_drone = drone.n_decisions
            self.actions.append([world.t, "drone", repr(drone.action)])

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
