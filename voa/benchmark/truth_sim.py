"""The true world of an offline episode.

It holds what no robot knows: where the victims are, where the car really is, and how far off its estimate is.
Separate from the planners' imagination on purpose: the truth may differ from what they assume (TruthParams).

Dice: every (tick, stream) has its own random generator, so two policies in the same world see the same luck
(same drift noise, same detection dice) as long as they do the same thing. That makes comparisons less noisy.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from ..car_planner import heading_after
from ..config import Config, SensorConfig
from ..grid_paths import ObstacleMap, follow
from ..roofs import LOOK, roof_sites
from ..sensors import SensorSuite

CAR_DRIFT, CAR_SENSE, DRONE_SENSE = 1, 2, 3       # random streams


@dataclass
class TruthParams:
    """Where the true world may differ from what the planners assume. None = same as the config."""
    sigma_odo: Optional[float] = None                        # the car's real drift
    car_sensors: Optional[List[SensorConfig]] = None         # the car's real sensors
    drone_sensors: Optional[List[SensorConfig]] = None       # the drone's real sensors


class TruthWorld:

    def __init__(self, cfg: Config, victims, car_start, drone_start, seed: int,
                 params: Optional[TruthParams] = None, obstacles: Optional[ObstacleMap] = None, covered=None):
        p = params or TruthParams()
        self.cfg = cfg
        self.seed = int(seed)
        self.sigma_odo = cfg.sigma_odo if p.sigma_odo is None else p.sigma_odo
        self.obstacles = obstacles
        self.covered = covered           # (W, H) bool: cells under a roof: the drone gets no detections from them
        self.sites = roof_sites(cfg, covered, obstacles)
        self.drone_low = False           # INSPECT: it went down (its downward camera is off)
        self.drone_look = None           # ... and looks in from this roof site
        self.victims = np.array(victims, dtype=int).reshape(-1, 2)
        self.rescued = np.zeros(len(self.victims), dtype=bool)
        self.victim_grid = np.zeros((cfg.grid_w, cfg.grid_h), dtype=bool)
        self.victim_grid[self.victims[:, 0], self.victims[:, 1]] = True
        self.car_true = np.asarray(car_start, dtype=float).copy()
        self.car_error = np.zeros(2)                         # estimate = true + error
        self.drone_pos = np.asarray(drone_start, dtype=float).copy()
        self.sensors = {"car": p.car_sensors or cfg.car_sensors, "drone": p.drone_sensors or cfg.drone_sensors}
        self._suites = {r: [(c.name, SensorSuite([c], cfg.grid_w, cfg.grid_h)) for c in s] for r, s in self.sensors.items()}
        for suites in self._suites.values():
            for _, suite in suites:
                suite.set_walls(None if obstacles is None or obstacles.open else obstacles.blocked)
        self.car_heading = 0.0           # radians: where the car's camera looks (the direction of its last drive)
        self._car_was = self.car_true
        self.seen = {}                   # (robot, sensor) -> which offsets it saw in the last detect(); None = all in range
        self.t = 0
        self.J = 0.0
        self._dice = {}

    @property
    def car_est(self) -> np.ndarray:
        return self.car_true + self.car_error

    def dice(self, stream: int) -> np.random.Generator:
        """The generator of (this tick, stream). Asking again in the same tick continues it."""
        if stream not in self._dice or self._dice[stream][0] != self.t:
            self._dice[stream] = (self.t, np.random.default_rng([self.seed, self.t, stream]))
        return self._dice[stream][1]

    # ------------------------------------------------------------------
    def tick(self):
        """One tick passes: every victim still waiting adds 1 to J."""
        self.t += 1
        self.car_heading = heading_after(self._car_was, self.car_true, self.car_heading)
        self._car_was = self.car_true
        self.J += float((~self.rescued).sum())

    def done(self) -> bool:
        return self.t >= self.cfg.t_max or bool(self.rescued.all())

    # ------------------------------------------------------------------
    # Motion
    # ------------------------------------------------------------------
    def move_car(self, aim_true, step: float) -> Tuple[float, bool]:
        """Drive the car's TRUE position up to `step` cells toward aim_true (what Nav2 was really sent), along the
        shortest path around obstacles (Nav2 plans on the true map). An unreachable aim is given up (arrived).
        The estimate drifts: error += N(0, sigma_odo * sqrt(moved)) per axis. Returns (moved, arrived)."""
        self.car_true, moved, arrived = follow(self.car_true, aim_true, step, self.obstacles)
        if moved > 0 and self.sigma_odo > 0:
            self.car_error = self.car_error + self.dice(CAR_DRIFT).normal(0.0, self.sigma_odo * np.sqrt(moved), 2)
        return moved, arrived

    def move_drone(self, target, step: float) -> Tuple[float, bool]:
        """The drone flies up to `step` cells toward target (no drift). Returns (moved, arrived)."""
        d = np.asarray(target, dtype=float) - self.drone_pos
        n = float(np.hypot(*d))
        if n <= step:
            self.drone_pos = np.asarray(target, dtype=float).copy()
            return n, True
        self.drone_pos = self.drone_pos + d / n * step
        return step, False

    # ------------------------------------------------------------------
    # Sensing (the fake detectors): detections RELATIVE to the robot, in cells
    # Roofs (Config.roofs_hide_from_drone): the drone gets nothing from covered cells, and its belief update and
    # imagination skip them (episode.DroneLite.sense, DroneTaskPlanner.simulate_macro). Same in fake_detector.py.
    # ------------------------------------------------------------------
    def detect(self, robot: str) -> dict:
        """One tick of detections for each sensor of `robot` ("car" / "drone").

        For every cell within a sensor's range of the robot's TRUE cell:
          an unrescued victim is reported with probability p_max * exp(-d^2 / 2 falloff^2), an empty cell with eps.
        Returns {sensor name: [(di, dj), ...]} offsets from the robot's true cell; the robot places them around
        the cell it thinks it is on. self.seen says what each camera could see (field of view, walls)."""
        pos = self.car_true if robot == "car" else self.drone_pos
        cell = (int(np.floor(pos[0])), int(np.floor(pos[1])))
        rng = self.dice(CAR_SENSE if robot == "car" else DRONE_SENSE)
        out = {}
        for name, suite in self._suites[robot]:
            if robot == "drone" and self.drone_low and name == "camera":
                continue
            heading = self.car_heading if robot == "car" else 0.0
            r = suite.sense(cell, self.victim_grid, rng, heading)
            seen = suite.seen_from(cell, heading)
            self.seen[robot, name] = None if seen is None else seen[0]
            hit = r.z[0]
            if robot == "drone" and self.covered is not None:
                hit = hit & ~self.covered[r.xs, r.ys]
            out[name] = [(int(i), int(j)) for i, j in zip(r.xs[hit] - cell[0], r.ys[hit] - cell[1])]
        if robot == "drone" and self.drone_look is not None:
            s, hit = self.sites.sites[self.drone_look], self.sites.sense(self.drone_look, self.victim_grid, rng)
            out[LOOK] = [(int(i), int(j)) for i, j in zip(s.xs[hit] - cell[0], s.ys[hit] - cell[1])]
        return out

    # ------------------------------------------------------------------
    # Rescue, radio, help
    # ------------------------------------------------------------------
    def check_rescue(self):
        """The car rescues the victim whose cell it is truly on. Returns the cell, or None."""
        cell = (int(np.floor(self.car_true[0])), int(np.floor(self.car_true[1])))
        hit = (~self.rescued) & (self.victims[:, 0] == cell[0]) & (self.victims[:, 1] == cell[1])
        if not hit.any():
            return None
        self.rescued |= hit
        self.victim_grid[cell] = False
        return cell

    def radio_ok(self) -> bool:
        """The TRUE distance between the robots is within R_comm."""
        return float(np.hypot(*(self.car_true - self.drone_pos))) <= self.cfg.r_comm

    def reset_car_error(self):
        """LOC help: the estimate snaps to the true position (the car itself doesn't move)."""
        self.car_error = np.zeros(2)
