"""The probabilistic sensor model, shared by the truth (fake detections) and the planners (imagined ones).

    P(detect | victim in cell) = p_max * exp(-d^2 / (2 * falloff^2))   for cells with d <= range
    P(detect | empty cell)     = eps

d = distance between cell centers. Cells out of a sensor's range say nothing (likelihood ratio 1).
A real detector can later replace sense() only; planners keep this model for imagined futures.
"""

import math
from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np

from .config import SensorConfig


@dataclass
class Reading:
    """One tick of detections around a cell."""
    xs: np.ndarray       # (m,) cells looked at (inside the grid)
    ys: np.ndarray
    z: np.ndarray        # (n_sensors, m) bool: did sensor s report cell m
    idx: np.ndarray      # (m,) which offsets of the suite these cells are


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

    def _cells_around(self, cell: Tuple[int, int]):
        xs, ys = self.di + cell[0], self.dj + cell[1]
        idx = np.nonzero((xs >= 0) & (xs < self.grid_w) & (ys >= 0) & (ys < self.grid_h))[0]
        return xs[idx], ys[idx], idx

    def sense(self, cell: Tuple[int, int], victim_grid: np.ndarray, rng: np.random.Generator) -> Reading:
        """Draw one tick of detections at `cell`. The dice are drawn for every offset, in the grid or not, so
        the same rng state gives the same dice wherever the robot is."""
        dice = rng.random(self.p_hit.shape)
        xs, ys, idx = self._cells_around(cell)
        p = np.where(victim_grid[xs, ys], self.p_hit[:, idx], self.p_false[:, idx])
        return Reading(xs, ys, dice[:, idx] < p, idx)

    def reading_from_cells(self, cell: Tuple[int, int], hit_cells: Iterable[Tuple[int, int]]) -> Reading:
        """The reading of a robot standing at `cell` that got detections at `hit_cells` (single-sensor suites)."""
        xs, ys, idx = self._cells_around(cell)
        flags = np.zeros(len(self.di), dtype=bool)
        for i, j in hit_cells:
            k = self.offsets.get((int(i) - cell[0], int(j) - cell[1]))
            if k is not None:
                flags[k] = True
        return Reading(xs, ys, np.repeat(flags[idx][None, :], len(self.cfgs), axis=0), idx)

    def likelihoods(self, r: Reading):
        """(P(reading | victim), P(reading | empty)) per cell, over all sensors."""
        z = r.z.astype(np.intp)
        return self._lv[z, self._s, r.idx].prod(axis=0), self._le[z, self._s, r.idx].prod(axis=0)
