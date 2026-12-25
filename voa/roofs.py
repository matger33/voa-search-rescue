"""Looking under a roof: the drone goes down in front of an opening and looks along the covered corridor.

From above the drone sees nothing under a roof. INSPECT(site) (drone_task_planner.py) flies to a site and spends
    1 tick going down, Config.drone_look_ticks looking in, 1 tick going up
A site is a free cell in front of an opening, and the covered cells seen from it: the straight line into the corridor.
The drone doesn't fly in (the roof is 0.28 m high). While it is low its downward camera is off; the signal sensor works.

The truth (benchmark/truth_sim.py), the drone (episode.DroneLite) and its imagination use the same RoofSites.
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .grid_paths import ObstacleMap

LOOK = "look"              # the name of this sensor in the detections


@dataclass
class Site:
    cell: tuple            # where the drone goes down (i, j)
    xs: np.ndarray         # the covered cells it sees from there, nearest first
    ys: np.ndarray
    p_hit: np.ndarray      # P(detect | victim) in each of them


class RoofSites:

    def __init__(self, cfg, covered: np.ndarray, obstacles: Optional[ObstacleMap]):
        self.eps = cfg.drone_look_sensor.eps
        self.ticks = 2 + cfg.drone_look_ticks                       # down + look + up
        self.sites: List[Site] = []
        omap = obstacles or ObstacleMap(np.zeros_like(covered))
        s, (W, H) = cfg.drone_look_sensor, covered.shape
        for i, j in np.argwhere(covered):
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):       # is the cell on the other side an opening?
                m = (int(i - dx), int(j - dy))
                if not omap.is_free(m) or covered[m] or not self._linked(omap, m, (dx, dy)):
                    continue
                cells = []
                c = (int(i), int(j))
                while omap.is_free(c) and covered[c] and len(cells) < int(s.range):
                    cells.append(c)
                    c = (c[0] + dx, c[1] + dy)
                if cells:
                    xs, ys = np.array(cells).T
                    d = np.arange(1, len(cells) + 1)
                    self.sites.append(Site(m, xs, ys, s.p_max * np.exp(-d ** 2 / (2 * s.falloff ** 2))))
        self.cx = np.array([v.cell[0] + 0.5 for v in self.sites])
        self.cy = np.array([v.cell[1] + 0.5 for v in self.sites])

    @staticmethod
    def _linked(omap, m, d) -> bool:
        """The car can drive from m one cell in direction d (so there is no wall between them)."""
        a = m if sum(d) > 0 else (m[0] + d[0], m[1] + d[1])
        return bool(omap.edges[a[0], a[1], 0 if d[0] else 1])

    def __len__(self):
        return len(self.sites)

    def center(self, k: int):
        return float(self.cx[k]), float(self.cy[k])

    def sense(self, k: int, victim_grid: np.ndarray, rng) -> np.ndarray:
        """One tick of looking in from site k: a bool per cell it sees."""
        s = self.sites[k]
        return rng.random(len(s.xs)) < np.where(victim_grid[s.xs, s.ys], s.p_hit, self.eps)

    def likelihoods(self, k: int, z: np.ndarray):
        """(P(z | victim), P(z | empty)) per cell."""
        p = self.sites[k].p_hit
        return np.where(z, p, 1.0 - p), np.where(z, self.eps, 1.0 - self.eps)

    def scores(self, unfound: np.ndarray, pos) -> np.ndarray:
        """Per site, like a region's score: the unfound belief it can see / (1 + distance)."""
        mass = np.array([unfound[s.xs, s.ys].sum() for s in self.sites])
        return mass / (1.0 + np.hypot(self.cx - pos[0], self.cy - pos[1]))


def roof_sites(cfg, covered, obstacles) -> Optional[RoofSites]:
    """None if the drone can't look under roofs (or there is nothing to look under)."""
    if not cfg.drone_can_look_under_roofs or covered is None or not covered.any():
        return None
    r = RoofSites(cfg, covered, obstacles)
    return r if len(r) else None
