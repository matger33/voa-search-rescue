"""
Here we will have base functions that each one of the 
voa implementations we will create later will use.
What does each voa need:
Sampling funtions - the abilty to sample "voa_sample_amount" worlds for the VOA.
Sampling types - we want to be able to sample using the drones belief on its own and the drones belief
together with the cars belief.
What do I need in VOA in general:
__init__ 
simulate expected utility of car model with help
simulate expected utility of car model without help
simulate expected utility of drone_model that doesnt help the car model
simulate dexpected utility of rone_model that does help the car model
since we have partial observebility of the enviorment for those functions we need a good sampler.

Specific areas of research to explore later:
1) multi-step VOA.
2) state abstraction into a problem that we solved offline.
3) VOA requests - the car decides when it recieves help.
other paramters to tune - 
Drone rewared shaping to achieve best alignment possible with the cars objective
In the case of multi step VOA - we might want to allow drone macro action only after a cooldown
In the general case we might want to change the tick ratio when simulating the car or drone so they will
make decisions after 4 second and not 2(doesnt change the decision by a lot and saves time)
If we have a good enough simulator we might want to tune these paramters using machine learning.

The main goal of these project is to find a version of VOA that can meet multi robot benchmarks - 
for that we might also wnat to rely on current papers that have introduced many VOA heuristics.
"""

import math
from dataclasses import dataclass
from typing import List

import numpy as np

from .belief import combine, uncombine
from .car_planner import CarState
from .config import Config
from .drone_task_planner import DroneState, DroneView, car_error_std
from .samplers import sample_pose_error, sample_victims


@dataclass
class World:
    """One sampled guess of what the drone doesn't know. Not tied to the car or the drone:
    VOA_Core.to_car_state / to_drone_state turn it into each robot's imagined state."""
    victims: np.ndarray      # (n, 2) cells of the still-unrescued victims
    pose_error: np.ndarray   # (2,) cells: the car's real position error (estimate = true + error)
    seed: int                # dice for this world: reused for every option, so options are compared fairly


@dataclass
class HelpOption:
    """One help the drone could give: what VOA values."""
    kind: str                     # SHARE_DATA (POI) / HELP_LOC / HELP_BOTH
    pois: tuple = ()              # ((i, j, drone's p), ...) for POI help

    @property
    def loc(self) -> bool:
        """Does this help reset the car's pose error?"""
        return self.kind in ("HELP_LOC", "HELP_BOTH")


class VOA_Core:

    @staticmethod
    def voa_sampler(view: DroneView, cfg: Config, rng: np.random.Generator) -> List[World]:
        """Sample cfg.voa_sample_amount worlds for VOA.

        Each world: N - rescued victims drawn ∝ the sampling belief (rescued / obstacle cells excluded),
        the car's pose error ~ N(0, sigma * sqrt(cells driven since its last LOC)) per axis, and a dice seed."""
        prior = cfg.n_victims / (cfg.grid_w * cfg.grid_h)
        belief = VOA_Core.view_sampling_belief(view, cfg).copy()
        for i, j in view.rescued_cells:
            belief[i, j] = 0.0
        if view.blocked is not None:
            belief[view.blocked] = 0.0
        n_remaining = cfg.n_victims - len(view.rescued_cells)

        # The car's odometry noise as the DRONE assumes it (None = the true sigma_odo)
        sigma = cfg.sigma_odo if cfg.voa_assumed_odometry_noise is None else cfg.voa_assumed_odometry_noise
        error_std = car_error_std(view, sigma)            # the car's own report if it broadcasts one

        worlds = []
        for _ in range(cfg.voa_sample_amount):
            worlds.append(World(victims=sample_victims(belief, n_remaining, rng),
                                pose_error=sample_pose_error(0.0, error_std, rng),
                                seed=int(rng.integers(2 ** 31))))
        return worlds

    @staticmethod
    def to_car_state(world: World, view: DroneView, cfg: Config) -> CarState:
        """The imagined car in this world, now: at its broadcast (estimated) position, really off by the world's
        pose error, acting on its own belief. If the car's belief is unknown, it is assumed to know nothing yet."""
        est = np.asarray(view.car_pos, dtype=float)
        if view.car_belief is not None:
            belief = view.car_belief.copy()
        else:
            belief = np.full((cfg.grid_w, cfg.grid_h), cfg.n_victims / (cfg.grid_w * cfg.grid_h))
        return CarState(victims=world.victims.copy(), rescued=np.zeros(len(world.victims), dtype=bool),
                        true_pos=est - world.pose_error, pose_error=world.pose_error.copy(),
                        belief=belief, t=view.t, heading=view.car_heading)

    @staticmethod
    def to_drone_state(world: World, view: DroneView, cfg: Config) -> DroneState:
        """The imagined drone in this world, now: its real position and belief; cells already above θ count as
        found. (Same as DroneTaskPlanner.sample_state, but with the world's victims instead of fresh ones.)"""
        return DroneState(victims=world.victims.copy(), pos=np.asarray(view.pos, dtype=float).copy(),
                          belief=view.belief.copy(), found=view.belief > cfg.poi_theta, t=view.t)

    @staticmethod
    def view_sampling_belief(view: DroneView, cfg: Config) -> np.ndarray:
        """The belief VOA draws victims from, per cfg.voa_sampler (before rescued / obstacle cells are zeroed).

        COMBINED_RAW:        drone x raw car belief (sent POIs counted twice)
        COMBINED:            drone x the car's own evidence (sent POIs divided back out)
        COMBINED_DRONE_POIS: COMBINED, but on sent POI cells the drone's belief alone. Why: there the car's own
                             evidence is often a false 'empty' (it looked from a drifted pose); the drone doesn't drift
        DRONE_ONLY:          the drone's belief"""
        T = Config.Voa_Sampling_Types
        prior = cfg.n_victims / (cfg.grid_w * cfg.grid_h)
        if cfg.voa_sampler == T.COMBINED_RAW:
            car = view.car_belief
        else:
            car = VOA_Core.car_own_evidence(view.car_belief, view.sent_poi_p, prior)
        belief = VOA_Core.sampling_belief(car, view.belief, cfg.voa_sampler, prior)
        if cfg.voa_sampler == T.COMBINED_DRONE_POIS and car is not None and view.sent_pois:
            belief = belief.copy()
            for i, j in view.sent_pois:
                belief[i, j] = view.belief[i, j]
        return belief

    @staticmethod
    def sampling_belief(car_belief: np.ndarray, drone_belief: np.ndarray, sampling_type: Config.Voa_Sampling_Types,
                        prior: float) -> np.ndarray:
        """Which belief VOA draws the imagined victims from.

        COMBINED:   drone belief x car belief (falls back to the drone's alone if the car's is unknown)
        DRONE_ONLY: the drone's belief
        prior = the starting belief per cell (N / number of cells); combine() divides it out once."""

        if car_belief is not None and sampling_type in (Config.Voa_Sampling_Types.COMBINED,
                                                        Config.Voa_Sampling_Types.COMBINED_RAW,
                                                        Config.Voa_Sampling_Types.COMBINED_DRONE_POIS):
            # car_belief must hold only the car's OWN evidence (see car_own_evidence), or this double counts
            return combine(drone_belief, car_belief, prior)
        return drone_belief

    @staticmethod
    def car_own_evidence(car_belief, sent_poi_p: dict, prior: float):
        """The car's belief minus the POIs the drone sent it. Why: those p's are already in the drone's belief,
        so combining the raw car belief with the drone's would count them twice (worlds too sure of the POIs).
        The car's own sensing stays (odds updates commute, so dividing the sent odds out leaves exactly the rest,
        up to P_MIN/P_MAX clipping). None stays None."""
        if car_belief is None or not sent_poi_p:
            return car_belief
        own = car_belief.copy()
        for (i, j), p in sent_poi_p.items():
            own[i, j] = uncombine(own[i, j], p, prior)
        return own
