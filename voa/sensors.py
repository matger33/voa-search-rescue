"""The probabilistic sensor model, shared by the truth (fake detections) and the planners (imagined ones).

    P(detect | victim in cell) = p_max * exp(-d^2 / (2 * falloff^2))   for cells with d <= range
    P(detect | empty cell)     = eps

d = distance between cell centers. Cells out of a sensor's range say nothing (likelihood ratio 1).
Cameras (SensorConfig.fov_deg, walls_block) also need the robot's heading and the walls: cells outside the field of
view or behind a wall say nothing either. The signal sensor passes through walls.
A real detector can later replace sense() only; planners keep this model for imagined futures.
"""

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np

from .config import SensorConfig


@dataclass
class Reading:
    """One tick of detections around a cell."""
    xs: np.ndarray       # (m,) cells looked at (inside the grid)
    ys: np.ndarray
    z: np.ndarray        # (n_sensors, m) bool: did sensor s report cell m
    idx: np.ndarray      # (m,) which offsets of the suite these cells are
    seen: Optional[np.ndarray] = None    # (n_sensors, m) bool: did sensor s see cell m at all. None = everything in range


_tables = OrderedDict()                  # sight tables already computed (one per map and camera)


def sight_table(blocked: np.ndarray, di: np.ndarray, dj: np.ndarray, sees_over: float) -> np.ndarray:
    """(W, H, m) bool: nothing stands between cell (i, j) and its m-th neighbor (i + di, j + dj).
    A blocked cell hides what is behind it, unless the line passes it within its first `sees_over` part (above it)."""
    key = (blocked.tobytes(), blocked.shape, di.tobytes(), dj.tobytes(), sees_over)
    if key in _tables:
        _tables.move_to_end(key)
        return _tables[key]
    W, H = blocked.shape
    r = int(max(np.abs(di).max(), np.abs(dj).max()))
    b = np.pad(blocked, r)
    table = np.ones((W, H, len(di)), dtype=bool)
    for k, (a, c) in enumerate(zip(di.tolist(), dj.tolist())):
        n = 4 * max(abs(a), abs(c))
        between = {(math.floor(0.5 + a * f), math.floor(0.5 + c * f)) for f in (s / n for s in range(1, n)) if f >= sees_over}
        for x, y in between - {(0, 0), (a, c)}:
            table[:, :, k] &= ~b[r + x:r + x + W, r + y:r + y + H]
    _tables[key] = table
    if len(_tables) > 16:
        _tables.popitem(last=False)
    return table


def sensor_config(cfgs: List[SensorConfig], name: str) -> SensorConfig:
    for c in cfgs:
        if c.name == name:
            return c
    raise KeyError(f"No sensor '{name}' (have {[c.name for c in cfgs]})")


class SensorSuite:
    """All the sensors of one robot, read together."""

    def __init__(self, sensor_cfgs: List[SensorConfig], grid_w: int, grid_h: int):
        self.cfgs = list(sensor_cfgs)
        self.grid_w, self.grid_h = grid_w, grid_h
        r = int(math.ceil(max(c.range for c in self.cfgs)))
        di, dj = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing="ij")
        di, dj = di.ravel(), dj.ravel()
        d = np.hypot(di, dj)
        keep = d <= max(c.range for c in self.cfgs) + 1e-9
        self.di, self.dj, d = di[keep], dj[keep], d[keep]
        self.offsets = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(self.di, self.dj))}
        self.in_range = np.array([d <= c.range + 1e-9 for c in self.cfgs])                    # (s, m)
        self.p_hit = np.array([c.p_max * np.exp(-d ** 2 / (2 * c.falloff ** 2)) for c in self.cfgs]) * self.in_range
        self.p_false = np.array([np.full(len(d), c.eps) for c in self.cfgs]) * self.in_range
        # likelihoods per sensor and offset, [not detected, detected]; 1 out of range
        one = ~self.in_range
        self._lv = np.stack([np.where(one, 1.0, 1.0 - self.p_hit), np.where(one, 1.0, self.p_hit)])
        self._le = np.stack([np.where(one, 1.0, 1.0 - self.p_false), np.where(one, 1.0, self.p_false)])
        self._s = np.arange(len(self.cfgs))[:, None]
        # cameras: which offsets are inside the field of view, per heading (HEADINGS directions)
        self.all_around = not any(c.fov_deg < 360 or c.walls_block for c in self.cfgs)
        angle, head = np.arctan2(self.dj, self.di), np.arange(self.HEADINGS)[:, None] * 2 * np.pi / self.HEADINGS
        off = np.abs((angle - head + np.pi) % (2 * np.pi) - np.pi)                            # (headings, m)
        self._fov = np.stack([(off <= np.radians(c.fov_deg) / 2 + 1e-9) | (d == 0) for c in self.cfgs], axis=1)   # (headings, s, m)
        self._walls, self._sight = None, None

    HEADINGS = 64

    def set_walls(self, blocked: Optional[np.ndarray]):
        """(W, H) bool: the cells that block a camera's view. None = open ground."""
        if blocked is self._walls:
            return
        self._walls, self._sight = blocked, None
        if blocked is not None and any(c.walls_block for c in self.cfgs):
            self._sight = [sight_table(blocked, self.di, self.dj, c.sees_over) if c.walls_block else None for c in self.cfgs]

    def seen_from(self, cell: Tuple[int, int], heading: float) -> Optional[np.ndarray]:
        """(n_sensors, all offsets) bool: which offsets each sensor sees from `cell`, looking along `heading` (radians).
        None = everything in range."""
        if self.all_around:
            return None
        seen = self._fov[int(round(heading * self.HEADINGS / (2 * math.pi))) % self.HEADINGS]
        if self._sight is not None:
            seen = seen.copy()
            for k, t in enumerate(self._sight):
                if t is not None:
                    seen[k] &= t[cell[0], cell[1]]
        return seen

    def _cells_around(self, cell: Tuple[int, int]):
        xs, ys = self.di + cell[0], self.dj + cell[1]
        idx = np.nonzero((xs >= 0) & (xs < self.grid_w) & (ys >= 0) & (ys < self.grid_h))[0]
        return xs[idx], ys[idx], idx

    def sense(self, cell: Tuple[int, int], victim_grid: np.ndarray, rng: np.random.Generator,
              heading: float = 0.0) -> Reading:
        """Draw one tick of detections at `cell`. The dice are drawn for every offset, in the grid or not, so
        the same rng state gives the same dice wherever the robot is."""
        dice = rng.random(self.p_hit.shape)
        xs, ys, idx = self._cells_around(cell)
        p = np.where(victim_grid[xs, ys], self.p_hit[:, idx], self.p_false[:, idx])
        z, seen = dice[:, idx] < p, self.seen_from(cell, heading)
        if seen is not None:
            seen = seen[:, idx]
            z = z & seen
        return Reading(xs, ys, z, idx, seen)

    def reading_from_cells(self, cell: Tuple[int, int], hit_cells: Iterable[Tuple[int, int]],
                           seen: Optional[np.ndarray] = None) -> Reading:
        """The reading of a robot standing at `cell` that got detections at `hit_cells` (single-sensor suites).
        seen: (all offsets,) bool, what the sensor saw at all (a real camera knows it from its depth image)."""
        xs, ys, idx = self._cells_around(cell)
        flags = np.zeros(len(self.di), dtype=bool)
        for i, j in hit_cells:
            k = self.offsets.get((int(i) - cell[0], int(j) - cell[1]))
            if k is not None:
                flags[k] = True
        return Reading(xs, ys, np.repeat(flags[idx][None, :], len(self.cfgs), axis=0), idx,
                       None if seen is None else np.asarray(seen, dtype=bool)[None, idx])

    def likelihoods(self, r: Reading):
        """(P(reading | victim), P(reading | empty)) per cell, over all sensors."""
        z = r.z.astype(np.intp)
        lv, le = self._lv[z, self._s, r.idx], self._le[z, self._s, r.idx]
        if r.seen is not None:
            lv, le = np.where(r.seen, lv, 1.0), np.where(r.seen, le, 1.0)
        return lv.prod(axis=0), le.prod(axis=0)
