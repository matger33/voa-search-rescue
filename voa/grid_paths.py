"""Driving around obstacles on the grid: shortest paths between cells.

Used by the car's planner (its imagined car drives around obstacles, and greedy uses path distance) and by the
benchmark's truth (the real car, as Nav2 would drive it). The drone flies over everything and doesn't need this.

A cell is blocked when the car can't stand at its center. Two free neighbor cells are linked when the car can drive
straight between their centers (8 neighbors; a thin wall between two free cells removes the link).
"""

from typing import List, Optional, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

Cell = Tuple[int, int]
DIRS = ((1, 0), (0, 1), (1, 1), (1, -1))      # each link is stored once, from the cell it starts at
GIVE_UP_CELLS = 2.0                           # an aim inside an obstacle: drive to the nearest free cell if this close


class ObstacleMap:
    """blocked: (W, H) bool. edges: (W, H, 4) bool, link from (i, j) in direction DIRS[k]; None = derived from
    `blocked` (diagonals only where both side cells are free)."""

    def __init__(self, blocked: np.ndarray, edges: Optional[np.ndarray] = None):
        self.blocked = np.asarray(blocked, dtype=bool)
        self.W, self.H = self.blocked.shape
        self.edges = self._edges_from_blocked() if edges is None else np.asarray(edges, dtype=bool)
        self.open = not self.blocked.any() and edges is None      # nothing in the way: straight lines
        self._graph = None
        self._cache = {}                                          # target cell -> (distances, next cell toward it)
        self._free = np.argwhere(~self.blocked)

    def _edges_from_blocked(self) -> np.ndarray:
        free = np.pad(~self.blocked, 1)
        e = np.zeros((self.W, self.H, 4), dtype=bool)
        c = free[1:-1, 1:-1]
        for k, (dx, dy) in enumerate(DIRS):
            shift = lambda a, b: free[1 + a:1 + a + self.W, 1 + b:1 + b + self.H]
            e[:, :, k] = c & shift(dx, dy) & shift(dx, 0) & shift(0, dy)
        return e

    def _sparse_graph(self):
        if self._graph is None:
            rows, cols, w = [], [], []
            for k, (dx, dy) in enumerate(DIRS):
                i, j = np.nonzero(self.edges[:, :, k])
                rows.append(i * self.H + j)
                cols.append((i + dx) * self.H + j + dy)
                w.append(np.full(len(i), np.hypot(dx, dy)))
            n = self.W * self.H
            self._graph = csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        return self._graph

    def in_grid(self, c: Cell) -> bool:
        return 0 <= c[0] < self.W and 0 <= c[1] < self.H

    def is_free(self, c: Cell) -> bool:
        return self.in_grid(c) and not self.blocked[c[0], c[1]]

    def nearest_free(self, cell: Cell) -> Cell:
        if self.is_free(cell):
            return cell
        d = np.hypot(self._free[:, 0] - cell[0], self._free[:, 1] - cell[1])
        i, j = self._free[int(np.argmin(d))]
        return int(i), int(j)

    def _toward(self, cell: Cell):
        """(distance of every cell to `cell`, the next cell on the way to it as a flat index, negative = none)."""
        hit = self._cache.get(cell)
        if hit is None:
            d, prev = dijkstra(self._sparse_graph(), directed=False, indices=cell[0] * self.H + cell[1],
                               return_predecessors=True)
            hit = (d.reshape(self.W, self.H).astype(np.float32), prev.astype(np.int32))
            self._cache[cell] = hit
        return hit

    def distance_from(self, cell: Cell) -> np.ndarray:
        """(W, H) path length in cells from `cell` to every cell; inf = unreachable."""
        return self._toward(cell)[0]

    def route(self, pos, target) -> Optional[List[np.ndarray]]:
        """The points to drive through from pos to target (the last one is the end). None = can't get there.
        A target inside an obstacle ends at the nearest free cell, if it is within GIVE_UP_CELLS (like Nav2's
        goal tolerance); otherwise it can't be reached."""
        end = np.asarray(target, dtype=float)
        goal = (int(np.floor(end[0])), int(np.floor(end[1])))
        if not self.is_free(goal):
            goal = self.nearest_free(goal)
            center = np.array([goal[0] + 0.5, goal[1] + 0.5])
            if np.hypot(*(center - end)) > GIVE_UP_CELLS:
                return None
            end = center
        raw = (int(np.floor(pos[0])), int(np.floor(pos[1])))
        cell = self.nearest_free(raw)
        dist, nxt = self._toward(goal)
        if not np.isfinite(dist[cell]):
            return None
        pts = [] if cell == raw else [np.array([cell[0] + 0.5, cell[1] + 0.5])]
        while cell != goal:
            cell = divmod(int(nxt[cell[0] * self.H + cell[1]]), self.H)
            if cell != goal:
                pts.append(np.array([cell[0] + 0.5, cell[1] + 0.5]))
        pts.append(end)
        return pts


def cell_of(pos, W: int, H: int) -> Cell:
    """The cell of a position, clamped to the grid."""
    return min(max(int(np.floor(pos[0])), 0), W - 1), min(max(int(np.floor(pos[1])), 0), H - 1)


def follow(pos, target, step: float, omap: Optional[ObstacleMap]):
    """Move up to `step` cells from pos toward target along the shortest path (straight if there are no obstacles).
    Returns (new pos, cells moved, arrived). An unreachable target is given up: (pos, 0, True)."""
    pos = np.asarray(pos, dtype=float)
    if omap is None or omap.open:
        points = [np.asarray(target, dtype=float)]
    else:
        points = omap.route(pos, target)
        if points is None:
            return pos.copy(), 0.0, True
    left = step
    for p in points:
        d = p - pos
        n = float(np.hypot(d[0], d[1]))
        if n > left:
            return pos + d / n * left, step, False
        pos, left = p, left - n
    return pos.copy(), step - left, True
