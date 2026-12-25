"""All parameters in one place (DESIGN.md section 8). Car and drone parameters.

    cfg = Config()                                   # defaults
    cfg = Config().replace(planning_time_s=2.0)      # change a field
    cfg = Config.from_layout("voa/layouts/sar_layout.json")   # grid taken from a layout file

Grid conventions:
  - cell (i, j) covers x in [origin_x + i*cell_size, ...+cell_size), same for y.
  - "cell coordinates" are continuous: (x - origin_x) / cell_size. Cell (i, j) has center (i + 0.5, j + 0.5).
  - Belief arrays are indexed [i, j] with shape (grid_w, grid_h).
"""

import dataclasses
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Tuple

MAP_CELLS = 20                       # one generated map is 20 x 20 cells (10 x 10 m)


@dataclass
class SensorConfig:
    """P(detect | victim in cell) = p_max * exp(-d^2 / (2 * falloff^2))   for cells with d <= range
    P(detect | empty cell)     = eps"""
    name: str
    range: float      # cells
    p_max: float      # detection probability at distance 0 (blinking folded in)
    falloff: float    # Gaussian width s, cells
    eps: float        # false-alarm probability per cell per tick
    fov_deg: float = 360.0       # it sees this wide, around the robot's heading. 360 = all around
    walls_block: bool = False    # walls and clutter hide what is behind them (sensors.sight_table)
    sees_over: float = 0.0       # walls_block: the first part of the line of sight that passes above the walls (0 = none, a robot on the ground)


DRONE_HEIGHT, WALL_HEIGHT = 2.0, 0.6      # meters (run_fleet.py, make_world.WALL_H)


def _default_car_sensors(realistic: bool = True):
    signal = SensorConfig("signal", range=4.0, p_max=0.5, falloff=2.0, eps=0.03)              # radio: passes walls
    if realistic:             # looks forward, 4 m, as wide as the camera in description/camera.xacro
        return [signal, SensorConfig("camera", range=8.0, p_max=0.95, falloff=5.0, eps=0.001, fov_deg=62.4, walls_block=True)]
    return [signal, SensorConfig("camera", range=1.0, p_max=0.95, falloff=1.0, eps=0.001)]


def _default_drone_sensors(realistic: bool = True):
    signal = SensorConfig("signal", range=6.0, p_max=0.5, falloff=3.0, eps=0.03)
    if realistic:             # looks down from 2 m: a circle of 3 m, minus the strips hidden behind the walls
        return [signal, SensorConfig("camera", range=6.0, p_max=0.8, falloff=3.0, eps=0.01, walls_block=True,
                                     sees_over=1.0 - WALL_HEIGHT / DRONE_HEIGHT)]
    return [signal, SensorConfig("camera", range=3.0, p_max=0.8, falloff=1.5, eps=0.01)]


@dataclass
class Config:
    # --- Grid ---
    origin_x: float = -6.0       # meters, map frame
    origin_y: float = -5.0
    cell_size: float = 0.5       # meters
    grid_w: int = 20
    grid_h: int = 20

    # --- Episode ---
    n_victims: int = 5           # N, known
    t_max: int = 200             # ticks; unrescued victims count as t_max in J
    tick_s: float = 2.0          # seconds per tick (~ time for the car to cross one cell at Nav2's 0.26 m/s)

    # --- Car drift (the car executor injects it; 0 = no drift) ---
    sigma_odo: float = 0.1       # the car's ACTUAL odometry noise: per-axis std grows by sigma_odo * sqrt(cells driven)

    realistic_cameras: bool = True   # the car's camera sees 4 m forward (62 deg), the drone's 3 m around, and walls block them.
                                     # False = 0.5 m / 1.5 m, all around and through walls (before 2026-12-25)

    # --- Car ---
    car_sensors: List[SensorConfig] = field(default_factory=_default_car_sensors)
    k_goto: int = 3                      # GOTO actions for the top-k belief cells
    region_rows: int = 3                 # EXPLORE regions = region_rows x region_cols
    region_cols: int = 3
    explore_lane_spacing: int = 3        # cells between sweep lanes inside a region
    candidate_theta: float = 0.5         # a cell becomes a "new candidate" when car belief crosses this
    car_homing: bool = False             # camera sees a victim next to the car -> drive to it by the sighting, not the map (voa/homing.py)
    car_keep_plan_on_small_help: bool = True   # a help re-decides only if it changed something (voa/help_effect.py); False = every help re-decides
    car_replan_min_loc_jump: float = 0.5 # cells: a LOC that moves the car's estimate less than this changes nothing
    car_replan_min_poi_rise: float = 0.1 # a POI help that raises no cell's belief by this much changes nothing
    car_finish_sweep: bool = False       # an EXPLORE sweep isn't cut by the max_replan_interval timer (only by events: rescue, candidate, help)
    car_models_own_drift: bool = False   # the car plans with its OWN pose uncertainty (std = sigma * sqrt(cells driven since LOC)): its POMCP worlds
                                         # start off by N(0, std) and keep drifting, and it broadcasts std to the drone (voa/car_planner.own_pose_std).
                                         # False = the car trusts its estimate and the drone computes the std itself (before 2026-12-16)
    car_assumed_odometry_noise: Optional[float] = None  # the car's odometry noise as the CAR assumes it (car_models_own_drift); None = sigma_odo
    planning_time_s: float = 1.0         # POMCP thinking time per decision
    car_num_sims: int = 0                # >0: think for exactly this many simulations instead (reproducible; benchmark)
    n_particles: int = 200               # root particles (sampled worlds)
    ucb_c: float = 50.0                  # UCB exploration constant (returns are in "victim-ticks"; tune)
    max_replan_interval_s: float = 20.0  # safety net: re-decide at least this often

    # --- Drone ---
    drone_sensors: List[SensorConfig] = field(default_factory=_default_drone_sensors)
    drone_speed: float = 3.0             # cells per tick (drone : car = 3 : 1)
    drone_macro_ticks: int = 5           # M: a macro ends after at most M ticks (re-decide every M ticks)
    drone_region_rows: int = 4           # EXPLORE regions = rows x cols (per 20 x 20 map if drone_regions_per_map)
    drone_region_cols: int = 4
    drone_regions_per_map: bool = True   # True: rows x cols per 20 x 20 map, so 3 x 3 maps get 12 x 12 regions; False: for the whole world
    drone_k_regions: int = 16            # the tree chooses among this many regions, the best by the greedy score. 0 = all (before 2026-12-22):
                                         # with 144 regions and 30 simulations POMCP only ever tried the first 30 = the bottom strip of a 3 x 3 world
    drone_lane_spacing: int = 3          # cells between sweep lanes inside a drone region
    roofs_hide_from_drone: bool = True   # level 3: the drone sees nothing in cells under a roof, and knows it. False = it sees through roofs (before 2026-12-22)
    drone_can_look_under_roofs: bool = True   # INSPECT: go down in front of a roof's opening and look in (voa/roofs.py). False = it never finds victims under roofs
    drone_look_ticks: int = 3            # ticks of looking in; going down and up take one more tick each
    drone_look_sensor: SensorConfig = field(default_factory=lambda: SensorConfig("look", range=8.0, p_max=0.8, falloff=4.0, eps=0.01))
    drone_k_inspect: int = 4             # the tree chooses among this many INSPECT sites, the best by the greedy score
    poi_theta: float = 0.7               # θ: a cell becomes a POI when the drone's belief first crosses it
    false_poi_penalty: float = 0.0       # optional reward penalty for an imagined POI on an empty cell
    drone_planning_time_s: float = 0.5   # POMCP thinking time per decision
    drone_num_sims: int = 0              # >0: think for exactly this many simulations instead (reproducible; benchmark)
    drone_n_particles: int = 200         # root particles (sampled worlds)
    drone_ucb_c: float = 1.0             # UCB exploration constant (returns are in "POIs found"; tune)
    drone_discount: float = 0.97         # per tick: earlier finds are worth more
    drone_horizon_ticks: int = 0         # 0 = imagine to the episode end; >0 = cut there + leaf evaluator

    # --- Help ---
    # "threshold" = base help rule below, "never" = no helping (search only), "voa" = single-step VOA
    drone_help_policy: str = "threshold"
    help_n0: int = 2                     # meet if at least n0 POIs not yet sent to the car ...
    help_d0: float = 1.0                 # ... or the car's estimated drift > d0 cells
    r_comm: float = 4.0                  # cells; help is delivered only within this distance

    # --- VOA ---
    voa_sample_amount: int = 20          # K sampled worlds per decision
    voa_flight_cost_multiplier: float = 1.0  # λ: J per flight tick. Used only with voa_drone_loss = "search_value"
    voa_margin_to_choose: float = 0.0    # δ (J): the margin a help must win by
    voa_confidence_z: float = 2.0        # help only if VOA - z * its standard error still wins (0 = trust the mean)
    voa_help_cooldown_ticks: int = 10    # after deciding to help, don't consider helping again for this many ticks
    # The helper's loss L (proposal, equation 6), in POIs before it is turned into J with μ:
    #   "resume_from_car" = search value now - discounted search value starting from the car at the meeting tick
    #                       (asks the base planner twice; includes the flight time and where the drone ends up)
    #   "search_value"    = the whole search value now + λ * flight ticks (the first, cruder version)
    voa_drone_loss: str = "resume_from_car"
    # μ (J per POI) turns the loss into J, so it can be compared with VOA. It is the running average of VOA(POI) per
    # POI. Until VOA has valued its first real POI help:  None = measure it now, by playing the futures with one of the
    # victims revealed; a number = use that number (0 = helping is free until then, the behavior before 2026-12-22)
    voa_mu_default: Optional[float] = None
    voa_assumed_odometry_noise: Optional[float] = 0.1  # the car's odometry noise as the DRONE assumes it; None = the true sigma_odo

    class Voa_Sampling_Types(str, Enum):
        COMBINED = "combined"            # drone belief x the car's OWN evidence (sent POIs divided back out)
        COMBINED_RAW = "combined_raw"    # OLD: drone belief x the raw car belief (counts sent POIs twice). For A/B only
        COMBINED_DRONE_POIS = "combined_drone_pois"   # COMBINED, but sent POI cells use the drone's belief alone
        DRONE_ONLY = "drone_only"

    voa_sampler: Voa_Sampling_Types = Voa_Sampling_Types.COMBINED_DRONE_POIS   # best calibrated on sent POIs (2026-12-03)
    voa_car_redecide_on_candidate: bool = True  # the imagined car re-decides whenever a cell crosses θ, like the real one
    voa_skip_no_op_help: bool = False    # in a sampled world where the help changes nothing for the car (same thresholds as car_replan_min_*), count VOA = 0 without playing the future

    # How VOA values the car's future (the single-step estimators of Goshen & Keren):
    #   "futures"      = Rollout-Policy: play whole imagined car futures per world, with voa_car_policy below
    #   "first_action" = First-Action: the car's POMCP root value with the help - without
    #   "full_information" = Full-Information, adapted to information help (see FullInformationEvaluator)
    voa_value_method: str = "futures"
    # "futures" only: how the imagined car decides at each of its decisions:
    #   "greedy"      = its greedy rule (fastest) = Rollout-Policy
    #   "pomcp"       = its POMCP at every decision, with voa_car_num_sims each
    #   "pomcp_first" = POMCP for its first decision, greedy afterwards
    voa_car_policy: str = "greedy"
    voa_car_num_sims: int = 10           # simulations per imagined car POMCP decision ("futures" with pomcp)
    voa_first_action_num_sims: int = 30  # simulations per POMCP call ("first_action")
    voa_first_action_repeats: int = 4    # independent repeats per decision: their spread gives VOA's standard error

    # ------------------------------------------------------------------
    def map_tiles(self) -> int:
        """How many 20 x 20-cell maps per side (1 for the hand-made world, k for k x k tiled worlds)."""
        return max(1, round(self.grid_w / MAP_CELLS))

    # ------------------------------------------------------------------
    # Meters <-> cells
    # ------------------------------------------------------------------
    def to_cell_coords(self, x: float, y: float) -> Tuple[float, float]:
        """Map-frame meters -> continuous cell coordinates."""
        return (x - self.origin_x) / self.cell_size, (y - self.origin_y) / self.cell_size

    def cell_of(self, x: float, y: float) -> Tuple[int, int]:
        """Map-frame meters -> integer cell (may be outside the grid)."""
        cx, cy = self.to_cell_coords(x, y)
        return int(math.floor(cx)), int(math.floor(cy))

    def to_meters(self, cx: float, cy: float) -> Tuple[float, float]:
        """Continuous cell coordinates -> map-frame meters."""
        return self.origin_x + cx * self.cell_size, self.origin_y + cy * self.cell_size

    def in_grid(self, i: int, j: int) -> bool:
        return 0 <= i < self.grid_w and 0 <= j < self.grid_h

    # ------------------------------------------------------------------
    def replace(self, **changes) -> "Config":
        return dataclasses.replace(self, **changes)

    @classmethod
    def from_layout(cls, path: str, **overrides) -> "Config":
        """Grid, N and t_max from a layout file (voa/make_world.py)."""
        with open(path) as f:
            layout = json.load(f)
        g = layout["grid"]
        values = dict(origin_x=g["origin_x"], origin_y=g["origin_y"], cell_size=g["cell_size"],
                      grid_w=g["width"], grid_h=g["height"], n_victims=len(layout["discs"]))
        if "tiles" in layout:
            values["t_max"] = 200 * int(layout["tiles"])
        values.update(overrides)
        return cls(**values)

    def __post_init__(self):
        # realistic_cameras picks the default sensors; sensors given explicitly stay as they are
        for f, default in (("car_sensors", _default_car_sensors), ("drone_sensors", _default_drone_sensors)):
            if getattr(self, f) == default(not self.realistic_cameras):
                setattr(self, f, default(self.realistic_cameras))
        self.voa_sampler = Config.Voa_Sampling_Types(self.voa_sampler)      # accept the plain name from a YAML file
