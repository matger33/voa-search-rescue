"""The worlds and configs of the offline benchmark. Same generator as Gazebo (voa/make_world.py).

    level 0      open ground, no obstacles (for comparison)
    level 1-3    make_world.py levels
    tiles k      one world of 20k x 20k cells with its own random rooms (the area of k x k maps)
"""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import numpy as np

from .. import make_world as mw
from ..config import Config
from ..grid_paths import ObstacleMap

BUDGETS = {
    "tiny": dict(car_num_sims=10, drone_num_sims=10, voa_sample_amount=5),     # for tests: just runs
    "fast": dict(car_num_sims=30, drone_num_sims=30, voa_sample_amount=20),    # day-to-day comparisons
    "full": dict(car_num_sims=100, drone_num_sims=100, voa_sample_amount=40),  # closer to the real budgets
}
TILE = mw.GRID_W                              # cells per map side (20)
MAX_TILES = 6


def to_cells(xy):
    """Map-frame meters -> continuous cell coordinates."""
    return (xy[0] - mw.X0) / mw.CELL, (xy[1] - mw.Y0) / mw.CELL


CAR_START = to_cells(mw.CAR_SPAWN)


@dataclass
class WorldSpec:
    level: int
    tiles: int
    seed: int
    victims: np.ndarray                       # (n, 2) cells
    car_start: tuple                          # cell coordinates
    drone_start: tuple
    obstacles: Optional[ObstacleMap] = None
    covered: list = field(default_factory=list)      # cells under a roof (level 3)
    drone_far: bool = False


def make_config(tiles: int = 1, budget: str = "fast", n_victims: int = 5, t_max: int = None, **overrides) -> Config:
    """The config for a world of `tiles` x `tiles` maps. t_max = 200 ticks per map side unless given."""
    if budget not in BUDGETS:
        raise ValueError(f"Unknown budget '{budget}' (choose from {sorted(BUDGETS)})")
    t_max = 200 * tiles if t_max is None else t_max
    cfg = Config(grid_w=TILE * tiles, grid_h=TILE * tiles, n_victims=n_victims, t_max=t_max, **BUDGETS[budget])
    return cfg.replace(**overrides)


def make_world(level: int, tiles: int, seed: int, n_victims: int, drone_far: bool = False) -> WorldSpec:
    """World (level, tiles, seed, N, drone_far). Victims are always reachable by the car from its start."""
    if level == 0:
        return _open_world(tiles, seed, n_victims, drone_far)
    w = _generated(level, seed, n_victims, tiles, drone_far)
    return WorldSpec(level, tiles, seed, np.array(w.victims), to_cells(w.car_spawn), to_cells(w.drone_spawn),
                     ObstacleMap(w.blocked, w.edges), list(w.covered), drone_far)


def gazebo_world(level: int, tiles: int, seed: int, n_victims: int, drone_far: bool = False) -> mw.GenWorld:
    """The same world as make_world, as Gazebo needs it. Level 0 gets only its outer walls."""
    if level > 0:
        return _generated(level, seed, n_victims, tiles, drone_far)
    spec = _open_world(tiles, seed, n_victims, drone_far)
    far = (tiles - 1) * mw.TILE_M
    bounds = (mw.X0, mw.X1 + far, mw.Y0, mw.Y1 + far)
    drone = (mw.X0 + spec.drone_start[0] * mw.CELL, mw.Y0 + spec.drone_start[1] * mw.CELL)
    return mw._finish(mw.GenWorld(0, seed, n_victims, tiles, drone_far, mw.perimeter(*bounds), [],
                                  [(int(i), int(j)) for i, j in spec.victims], [], bounds, mw.CAR_SPAWN, drone))


@lru_cache(maxsize=8)
def _generated(level, seed, n_victims, tiles, drone_far):
    return mw.generate_world(level, seed, n_victims, tiles, drone_far)


def _open_world(tiles, seed, n_victims, drone_far):
    rng = np.random.default_rng([seed, 0, n_victims, tiles])
    size = TILE * tiles
    cells = [(i, j) for i in range(size) for j in range(size) if np.hypot(i + 0.5 - CAR_START[0], j + 0.5 - CAR_START[1]) > 2]
    victims = np.array([cells[int(k)] for k in rng.choice(len(cells), n_victims, replace=False)])
    far = (tiles - 1) * mw.TILE_M
    spawn = mw.DRONE_SPAWN
    if drone_far:
        spawn = mw.DRONE_SPAWN_FAR if tiles == 1 else (spawn[0] + far, spawn[1] + far)
    return WorldSpec(0, tiles, seed, victims, CAR_START, to_cells(spawn), None, [], drone_far)
