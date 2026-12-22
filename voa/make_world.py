#!/usr/bin/env python3
"""
SAR world generator: writes a Gazebo .world and its matching layout JSON from (level, seed, N).

    python3 voa/make_world.py --level 3 --seed 7 --n-victims 5 [--preview]
    python3 voa/make_world.py --level 3 --seed 0 --n-victims 12 --tiles 3 [--drone-far] [--preview]
        (a big world: 3 x 3 maps = 30 x 30 m, 60 x 60 cells; --drone-far = the drone starts far from the car)

Same (level, seed, N) -> same map. The layout JSON is what Config.from_layout / car_executor read
(grid + discs), plus extra fields: level, seed, covered_cells (under a roof), blocked cells and links, spawns.

Levels (each adds to the previous one):
  1  open 10x10 m area, a few barrels/cones
  2  more clutter + interior walls with doorways (rooms / corridors)
  3  the south-east room's ONLY entrance is blocked by a pushable box, and 2 roofed sections
     (a tunnel open at both ends + a dead-end cave). Some victims are forced into them.

Heights this relies on (see description/*.xacro and run_fleet.py):
  car top ~0.26 m, car lidar scan plane ~0.235 m; drone flies at z = 0.90 m (planar, gravity off).
  - Pushable box: 0.20 m tall -> below the car lidar plane, so SLAM / Nav2 never see it and plan
    straight through the doorway; the car pushes it away physically. It slides easily (PUSH_MU): the
    planners assume it costs no time, and with normal friction the car's wheels slipped (0.02 instead of 0.26 m/s).
  - Roof: slab from z = 0.28 to 0.40 -> the car passes under it (2 cm clearance).
    Cells under a roof are listed in covered_cells.

REBUILT 2026-12-22 (the original was lost with the VM). Same levels, sizes and rules, but NOT the same maps:
seed 7 here is a different map than seed 7 before that date, so J per world can't be compared with older runs.
"""

import argparse
import json
import math
import os
from dataclasses import dataclass, field
from typing import List

import numpy as np
from scipy.ndimage import label

# ---------------------------------------------------------------- geometry constants
X0, X1, Y0, Y1 = -6.0, 4.0, -5.0, 5.0         # search area (map frame = Gazebo world frame)
CELL = 0.5
GRID_W, GRID_H = 20, 20
TILE_M = X1 - X0                              # one map is 10 x 10 m
CAR_SPAWN = (0.0, 0.0)
DRONE_SPAWN = (0.0, 2.0)
DRONE_SPAWN_FAR = (-5.25, 4.25)               # --drone-far on a single map: the corner farthest from the car
SPAWN_CLEAR = 0.8                             # nothing this close to a spawn (m)
WALL_T = 0.1                                  # wall thickness
WALL_H = 0.6
DOOR_W = 1.0
CAR_R = 0.19                                  # obstacles are grown by this to get where the car's center can be
RES = 0.05                                    # raster resolution
BARREL_R, CONE_R = 0.2, 0.15
N_CLUTTER = {1: 8, 2: 12, 3: 14}


@dataclass
class Box:
    """An axis-aligned box. kind: wall / push (pushable) / roof."""
    name: str
    x: float
    y: float
    sx: float
    sy: float
    kind: str = "wall"

    def contains(self, x, y, margin=0.0):
        return abs(x - self.x) <= self.sx / 2 + margin and abs(y - self.y) <= self.sy / 2 + margin


@dataclass
class GenWorld:
    level: int
    seed: int
    n_victims: int
    tiles: int
    drone_far: bool
    boxes: List[Box]
    clutter: list                 # (kind, x, y)
    victims: list                 # (i, j) cells
    covered: list                 # (i, j) cells under a roof
    bounds: tuple                 # x0, x1, y0, y1 (m)
    car_spawn: tuple
    drone_spawn: tuple            # meters
    blocked: np.ndarray = field(default=None, repr=False)    # (W, H) bool: cells the car can't stand in
    edges: np.ndarray = field(default=None, repr=False)      # (W, H, 4) bool: see grid_paths.ObstacleMap

    @property
    def grid_w(self):
        return GRID_W * self.tiles

    @property
    def grid_h(self):
        return GRID_H * self.tiles


def cell_of(x, y):
    return int(math.floor((x - X0) / CELL)), int(math.floor((y - Y0) / CELL))


def cell_center(i, j):
    return X0 + (i + 0.5) * CELL, Y0 + (j + 0.5) * CELL


# ---------------------------------------------------------------- walls
def wall_with_doors(name, axis, fixed, lo, hi, door_centers):
    """A straight wall along `axis` at coordinate `fixed`, from lo to hi, minus a DOOR_W gap at each door center."""
    out, start = [], lo
    for d in sorted(door_centers) + [None]:
        end = hi if d is None else d - DOOR_W / 2
        if end - start > 0.05:
            mid, length = (start + end) / 2, end - start
            n = f"{name}_{len(out)}"
            out.append(Box(n, mid, fixed, length, WALL_T) if axis == "x" else Box(n, fixed, mid, WALL_T, length))
        if d is not None:
            start = d + DOOR_W / 2
    return out


def perimeter(x0=X0, x1=X1, y0=Y0, y1=Y1):
    return [Box("wall_s", (x0 + x1) / 2, y0, x1 - x0 + WALL_T, WALL_T), Box("wall_n", (x0 + x1) / 2, y1, x1 - x0 + WALL_T, WALL_T),
            Box("wall_w", x0, (y0 + y1) / 2, WALL_T, y1 - y0 + WALL_T), Box("wall_e", x1, (y0 + y1) / 2, WALL_T, y1 - y0 + WALL_T)]


def pick_doors(rng, n, lo, hi, min_gap=1.6):
    """n door centers in [lo, hi], on cell centers, at least min_gap apart; None if they don't fit."""
    c = [v for v in np.arange(math.floor(lo / CELL) * CELL + CELL / 2, hi, CELL) if v >= lo]
    for _ in range(30):
        if len(c) < n:
            return None
        d = sorted(float(v) for v in rng.choice(c, n, replace=False))
        if all(b - a >= min_gap for a, b in zip(d, d[1:])):
            return d
    return None


def cave(name, i, j, horizontal, n_cells, closed_end):
    """A roofed corridor one cell wide: two parallel walls, a roof, and an end wall if closed.
    (i, j) = its first corridor cell. Returns (boxes, corridor cells)."""
    cells = [(i + k, j) if horizontal else (i, j + k) for k in range(n_cells)]
    (xa, ya), (xb, yb) = cell_center(*cells[0]), cell_center(*cells[-1])
    cx, cy, length = (xa + xb) / 2, (ya + yb) / 2, n_cells * CELL
    gap = CELL                                      # wall centers are one cell away from the corridor's center line
    if horizontal:
        b = [Box(name + "_a", cx, cy - gap, length, WALL_T), Box(name + "_b", cx, cy + gap, length, WALL_T)]
        if closed_end:
            b.append(Box(name + "_end", cx + length / 2, cy, WALL_T, 2 * gap + WALL_T))
        b.append(Box(name + "_roof", cx, cy, length, 2 * gap + WALL_T, "roof"))
    else:
        b = [Box(name + "_a", cx - gap, cy, WALL_T, length), Box(name + "_b", cx + gap, cy, WALL_T, length)]
        if closed_end:
            b.append(Box(name + "_end", cx, cy + length / 2, 2 * gap + WALL_T, WALL_T))
        b.append(Box(name + "_roof", cx, cy, 2 * gap + WALL_T, length, "roof"))
    return b, cells


# ---------------------------------------------------------------- where the car can drive
class Raster:
    """A fine grid over the area: where the car's center can be."""

    def __init__(self, bounds=(X0, X1, Y0, Y1)):
        self.x0, self.x1, self.y0, self.y1 = bounds
        # sample points ON multiples of RES, so every cell center is one of them (same clearance on all sides)
        self.xs = self.x0 + RES * np.arange(round((self.x1 - self.x0) / RES) + 1)
        self.ys = self.y0 + RES * np.arange(round((self.y1 - self.y0) / RES) + 1)

    def free_for_car(self, boxes, clutter, pushables_block):
        free = np.ones((len(self.xs), len(self.ys)), dtype=bool)
        for b in boxes:
            if b.kind == "roof" or (b.kind == "push" and not pushables_block):
                continue
            mx = np.abs(self.xs - b.x) < b.sx / 2 + CAR_R
            my = np.abs(self.ys - b.y) < b.sy / 2 + CAR_R
            free[np.ix_(mx, my)] = False
        for kind, x, y in clutter:
            r = (BARREL_R if kind == "barrel" else CONE_R) + CAR_R
            i = np.nonzero(np.abs(self.xs - x) < r)[0]
            j = np.nonzero(np.abs(self.ys - y) < r)[0]
            free[np.ix_(i, j)] &= (self.xs[i][:, None] - x) ** 2 + (self.ys[j][None, :] - y) ** 2 >= r * r
        return free

    def reachable(self, free, start):
        lab, _ = label(free)
        k = self.at(lab, *start)
        return (lab == k) & free if k else np.zeros_like(free)

    def at(self, grid, x, y):
        i = min(max(round((x - self.x0) / RES), 0), len(self.xs) - 1)
        j = min(max(round((y - self.y0) / RES), 0), len(self.ys) - 1)
        return grid[i, j]

    def cells(self, reach):
        """(W, H) bool: the car can stand at the cell's center (and get there)."""
        W, H = round((self.x1 - self.x0) / CELL), round((self.y1 - self.y0) / CELL)
        c = [round((k + 0.5) * CELL / RES) for k in range(max(W, H))]
        return reach[np.ix_(c[:W], c[:H])]

    def links(self, reach, ok):
        """(W, H, 4) bool: straight drives between neighbor cell centers (directions of grid_paths.DIRS)."""
        from voa.grid_paths import DIRS
        W, H = ok.shape
        e = np.zeros((W, H, 4), dtype=bool)
        n = round(CELL / RES)
        ci = np.round((np.arange(W) + 0.5) * CELL / RES).astype(int)
        cj = np.round((np.arange(H) + 0.5) * CELL / RES).astype(int)
        for k, (dx, dy) in enumerate(DIRS):
            wi = np.arange(W - 1) if dx else np.arange(W)
            hj = np.arange(H - 1) if dy == 1 else (np.arange(1, H) if dy == -1 else np.arange(H))
            good = np.ones((len(wi), len(hj)), dtype=bool)
            for s in range(n + 1):
                good &= reach[np.ix_(ci[wi] + dx * s, cj[hj] + dy * s)]
            e[np.ix_(wi, hj, [k])] = good[:, :, None]
        return e


def near_spawn(x, y, r=SPAWN_CLEAR):
    return any(math.hypot(x - sx, y - sy) < r for sx, sy in (CAR_SPAWN, DRONE_SPAWN, DRONE_SPAWN_FAR))


def overlaps(cells, taken, margin=1):
    return any((i + a, j + b) in taken for i, j in cells for a in range(-margin, margin + 1) for b in range(-margin, margin + 1))


# ---------------------------------------------------------------- one map
def try_build(level, n_victims, rng):
    """One attempt. None if the map breaks a rule (unreachable areas, SE room not closed, no room for something)."""
    boxes, taken, corridors = perimeter(), set(), []
    xw = yw = hdoor = None
    if level >= 2:
        # vertical wall at xw, horizontal wall at yw east of it
        xw = cell_center(int(rng.integers(5, 8)), 0)[0]
        yw = cell_center(0, int(rng.integers(4, 7)))[1]
        v_lo = yw + 0.9 if level == 3 else Y0 + 0.8          # L3: west doors only into the north part
        vdoors = pick_doors(rng, 2, v_lo, Y1 - 0.8)
        hdoors = pick_doors(rng, 1 if level == 3 else 2, xw + 0.9, X1 - 0.8)
        if vdoors is None or hdoors is None:
            return None
        boxes += wall_with_doors("wall_v", "y", xw, Y0, Y1, vdoors) + wall_with_doors("wall_h", "x", yw, xw, X1, hdoors)
        wi, wj = cell_of(xw, yw)
        taken |= {(wi, j) for j in range(GRID_H)} | {(i, wj) for i in range(wi, GRID_W)}
        for d in vdoors:                                     # keep both sides of every door clear
            taken |= {(wi + a, cell_of(0, d)[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
        for d in hdoors:
            taken |= {(cell_of(d, 0)[0] + a, wj + b) for a in (-1, 0, 1) for b in (-1, 0, 1)}
        hdoor = hdoors[0]
    if level == 3:
        boxes.append(Box("pushable_box", hdoor, yw, 0.7, 0.3, "push"))
        for name, closed in (("tunnel", False), ("cave", True)):
            for _ in range(60):
                horizontal, n = bool(rng.integers(2)), int(rng.integers(3, 6))
                i = int(rng.integers(2, GRID_W - 2 - (n if horizontal else 0)))
                j = int(rng.integers(2, GRID_H - 2 - (0 if horizontal else n)))
                b, cells = cave(name, i, j, horizontal, n, closed)
                foot = [(ci + a, cj + c) for ci, cj in cells for a in (-1, 0, 1) for c in (-1, 0, 1)]
                if overlaps(foot, taken, 0) or any(near_spawn(*cell_center(*c)) for c in foot) or (j < cell_of(xw, yw)[1] and i > cell_of(xw, yw)[0]):
                    continue
                boxes += b
                taken |= set(foot)
                corridors.append(cells)
                ends = [cells[0], cells[-1]] if not closed else [cells[0]]      # keep the openings clear
                for (ei, ej), s in zip(ends, (-1, 1)):
                    taken |= {(ei + (s * k if horizontal else 0), ej + (0 if horizontal else s * k)) for k in (1, 2)}
                break
            else:
                return None

    clutter = []
    for idx in range(N_CLUTTER[level]):
        for _ in range(60):
            x, y = float(rng.uniform(X0 + 0.6, X1 - 0.6)), float(rng.uniform(Y0 + 0.6, Y1 - 0.6))
            if near_spawn(x, y) or cell_of(x, y) in taken or any(math.hypot(x - a, y - b) < 0.7 for _, a, b in clutter):
                continue
            clutter.append(("barrel" if rng.random() < 0.5 else "cone", x, y))
            break

    R = Raster()
    free = R.free_for_car(boxes, clutter, False)
    reach = R.reachable(free, CAR_SPAWN)
    if reach.sum() < 0.97 * free.sum():                      # closed-off pockets
        return None
    if level == 3:
        shut = R.reachable(R.free_for_car(boxes, clutter, True), CAR_SPAWN)
        if R.at(shut, hdoor, yw - 0.6) or not R.at(reach, hdoor, yw - 0.6):     # the box must be the only way in
            return None

    ok = R.cells(reach)
    cand = [(int(i), int(j)) for i, j in np.argwhere(ok) if not near_spawn(*cell_center(i, j), 1.0)]
    victims = []
    if level == 3:                                           # force victims into the tunnel, the cave and the SE room
        wi, wj = cell_of(xw, yw)
        groups = [[c for c in g if ok[c]] for g in corridors] + [[c for c in cand if c[0] > wi and c[1] < wj]]
        for g in groups[:n_victims]:
            if not g:
                return None
            victims.append(g[int(rng.integers(len(g)))])
    rest = [c for c in cand if c not in victims]
    if len(rest) < n_victims - len(victims):
        return None
    victims += [rest[int(k)] for k in rng.choice(len(rest), n_victims - len(victims), replace=False)]
    return boxes, clutter, victims, [c for g in corridors for c in g]


def generate(level, seed, n_victims, max_tries=500):
    rng = np.random.default_rng([seed, level, n_victims])
    for _ in range(max_tries):
        out = try_build(level, n_victims, rng)
        if out is not None:
            return out
    raise RuntimeError(f"no valid map for level={level} seed={seed} N={n_victims}")


# ---------------------------------------------------------------- k x k maps
def generate_world(level, seed, n_victims, tiles=1, drone_far=False, max_tries=20) -> GenWorld:
    """tiles = 1: exactly generate(level, seed, N) (the classic 10 x 10 m map).
    tiles = k: k x k maps side by side (map (tx, ty) = generate(level, seed*100 + tx*k + ty, N), shifted by 10 m),
    the walls between neighbor maps get 2 doorways each (placed where both sides are normally reachable, so they
    never bypass a level-3 pushable box), and N victims are picked from all maps' victims.
    drone_far: the drone starts far from the car: in the far corner map, or in the far corner of a single map
    (before 2026-12-22 a single map ignored it, so "near" and "far" were the same experiment)."""
    far = (tiles - 1) * TILE_M
    if not drone_far:
        drone_spawn = DRONE_SPAWN
    elif tiles == 1:
        drone_spawn = DRONE_SPAWN_FAR
    else:
        drone_spawn = (DRONE_SPAWN[0] + far, DRONE_SPAWN[1] + far)
    bounds = (X0, X1 + far, Y0, Y1 + far)
    if tiles == 1:
        boxes, clutter, victims, covered = generate(level, seed, n_victims)
        return _finish(GenWorld(level, seed, n_victims, 1, drone_far, boxes, clutter, victims, covered, bounds,
                                CAR_SPAWN, drone_spawn))

    rng = np.random.default_rng([seed, level, n_victims, tiles, 4242])
    R1 = Raster()
    for attempt in range(max_tries):
        maps, boxes, clutter, cand, covered = {}, perimeter(*bounds), [], [], []
        for tx in range(tiles):
            for ty in range(tiles):
                b, c, v, cov = generate(level, seed * 100 + tx * tiles + ty + attempt * 100003, n_victims)
                maps[tx, ty] = R1.reachable(R1.free_for_car(b, c, True), CAR_SPAWN)     # reachable without pushing
                ox, oy = tx * TILE_M, ty * TILE_M
                boxes += [Box(f"t{tx}{ty}_{w.name}", w.x + ox, w.y + oy, w.sx, w.sy, w.kind)
                          for w in b if w.name not in ("wall_s", "wall_n", "wall_w", "wall_e")]
                clutter += [(k, x + ox, y + oy) for k, x, y in c]
                cand += [(i + tx * GRID_W, j + ty * GRID_H) for i, j in v]
                covered += [(i + tx * GRID_W, j + ty * GRID_H) for i, j in cov]

        def doors_between(a, b, vertical):
            """2 doorways where both sides are reachable without pushing (1 if 2 don't fit, None if none does)."""
            good = []
            for k in range(1, GRID_W - 1):
                along = (Y0 if vertical else X0) + (k + 0.5) * CELL
                pa = (X1 - 0.3, along) if vertical else (along, Y1 - 0.3)
                pb = (X0 + 0.3, along) if vertical else (along, Y0 + 0.3)
                if R1.at(maps[a], *pa) and R1.at(maps[b], *pb):
                    good.append(along)
            if not good:
                return None
            for _ in range(30):
                d = sorted(float(v) for v in rng.choice(good, min(2, len(good)), replace=False))
                if len(d) == 2 and d[1] - d[0] >= 1.6:
                    return d
            return [good[len(good) // 2]]

        failed = False
        for tx in range(tiles):
            for ty in range(tiles):
                ox, oy = tx * TILE_M, ty * TILE_M
                if tx + 1 < tiles:
                    d = doors_between((tx, ty), (tx + 1, ty), True)
                    failed |= d is None
                    if d:
                        boxes += wall_with_doors(f"between_v{tx}{ty}", "y", X1 + ox, Y0 + oy, Y1 + oy, [v + oy for v in d])
                if ty + 1 < tiles:
                    d = doors_between((tx, ty), (tx, ty + 1), False)
                    failed |= d is None
                    if d:
                        boxes += wall_with_doors(f"between_h{tx}{ty}", "x", Y1 + oy, X0 + ox, X1 + ox, [v + ox for v in d])
        if failed:
            continue
        w = _finish(GenWorld(level, seed, n_victims, tiles, drone_far, boxes, clutter, [], sorted(set(covered)),
                             bounds, CAR_SPAWN, drone_spawn))
        cand = [c for c in cand if not w.blocked[c]]
        if len(cand) < n_victims:
            continue
        w.victims = [cand[int(q)] for q in rng.choice(len(cand), n_victims, replace=False)]
        return w
    raise RuntimeError(f"no valid big map for level={level} tiles={tiles} seed={seed} N={n_victims}")


def _finish(w: GenWorld) -> GenWorld:
    """Fill in where the car can drive. Pushable boxes don't block (the car pushes them)."""
    R = Raster(w.bounds)
    reach = R.reachable(R.free_for_car(w.boxes, w.clutter, False), CAR_SPAWN)
    ok = R.cells(reach)
    w.blocked, w.edges = ~ok, R.links(reach, ok)
    return w


# ---------------------------------------------------------------- Gazebo
def _material(name):
    return ("<material><script><uri>file://media/materials/scripts/gazebo.material</uri>"
            f"<name>Gazebo/{name}</name></script></material>")


PUSH_MU = 0.05                 # friction of the pushable box


def _model(name, pose, geometry, color, static=True, mass=None, collide=True, inertia=None, mu=None):
    inertial = ""
    if mass:
        ixx, iyy, izz = inertia
        inertial = (f"<inertial><mass>{mass}</mass><inertia><ixx>{ixx:.5f}</ixx><iyy>{iyy:.5f}</iyy><izz>{izz:.5f}</izz>"
                    "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>")
    surface = "" if mu is None else f"<surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface>"
    col = f"<collision name='c'><geometry>{geometry}</geometry>{surface}</collision>" if collide else ""
    return (f"    <model name='{name}'><static>{'true' if static else 'false'}</static><pose>{pose}</pose><link name='link'>"
            f"{inertial}{col}<visual name='v'><geometry>{geometry}</geometry>{_material(color)}</visual></link></model>\n")


def sdf_box(b: Box):
    z0, z1 = {"wall": (0.0, WALL_H), "push": (0.0, 0.20), "roof": (0.28, 0.40)}[b.kind]
    geo = f"<box><size>{b.sx:.3f} {b.sy:.3f} {z1 - z0:.3f}</size></box>"
    pose = f"{b.x:.3f} {b.y:.3f} {(z0 + z1) / 2:.3f} 0 0 0"
    if b.kind == "push":
        m, h = 0.3, z1 - z0
        inertia = (m * (b.sy ** 2 + h * h) / 12, m * (b.sx ** 2 + h * h) / 12, m * (b.sx ** 2 + b.sy ** 2) / 12)
        return _model(b.name, pose, geo, "Wood", static=False, mass=m, inertia=inertia, mu=PUSH_MU)
    return _model(b.name, pose, geo, "Grey" if b.kind == "wall" else "DarkGrey")


def sdf_clutter(k, kind, x, y):
    r, h = (BARREL_R, 0.6) if kind == "barrel" else (CONE_R, 0.5)
    return _model(f"{kind}_{k}", f"{x:.3f} {y:.3f} {h / 2} 0 0 0",
                  f"<cylinder><radius>{r}</radius><length>{h}</length></cylinder>", "Blue" if kind == "barrel" else "Orange")


def sdf_disc(name, x, y):
    return _model(name, f"{x:.3f} {y:.3f} 0.005 0 0 0",
                  "<cylinder><radius>0.15</radius><length>0.01</length></cylinder>", "Red", collide=False)


def world_sdf(w: GenWorld) -> str:
    size = 20 + 2 * TILE_M * w.tiles
    body = "".join(sdf_box(b) for b in w.boxes)
    body += "".join(sdf_clutter(k, *c) for k, c in enumerate(w.clutter))
    body += "".join(sdf_disc(f"disc_{k}", *cell_center(i, j)) for k, (i, j) in enumerate(w.victims))
    ground = (f"<plane><normal>0 0 1</normal><size>{size} {size}</size></plane>")
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <world name="sar">
    <light type="directional" name="sun"><cast_shadows>false</cast_shadows><pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse><specular>0.2 0.2 0.2 1</specular><direction>-0.3 0.2 -0.9</direction></light>
    <physics type="ode"><max_step_size>0.001</max_step_size><real_time_update_rate>1000</real_time_update_rate></physics>
    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so"><ros><namespace>/gazebo</namespace></ros><update_rate>20</update_rate></plugin>
{_model("ground_plane", "0 0 0 0 0 0", ground, "White")}{body}  </world>
</sdf>
"""


def layout_dict(w: GenWorld) -> dict:
    return {
        "grid": {"origin_x": X0, "origin_y": Y0, "cell_size": CELL, "width": w.grid_w, "height": w.grid_h},
        "discs": [dict(zip(("x", "y"), cell_center(i, j)), cell=[int(i), int(j)]) for i, j in w.victims],
        "level": w.level, "seed": w.seed, "tiles": w.tiles, "drone_far": w.drone_far,
        "covered_cells": [list(map(int, c)) for c in w.covered],
        "car_spawn": list(w.car_spawn), "drone_spawn": list(w.drone_spawn),
        "blocked_cells": np.argwhere(w.blocked).tolist(),
        "edges": np.argwhere(w.edges).tolist(),              # [i, j, direction]: see grid_paths.ObstacleMap
    }


def obstacle_map_from_layout(layout: dict):
    """The ObstacleMap of a layout file; None for hand-made layouts without obstacle cells."""
    from voa.grid_paths import ObstacleMap
    if "blocked_cells" not in layout:
        return None
    W, H = layout["grid"]["width"], layout["grid"]["height"]
    blocked, edges = np.zeros((W, H), dtype=bool), np.zeros((W, H, 4), dtype=bool)
    if layout["blocked_cells"]:
        blocked[tuple(np.array(layout["blocked_cells"]).T)] = True
    edges[tuple(np.array(layout["edges"]).T)] = True
    return ObstacleMap(blocked, edges)


def save_preview(path, w: GenWorld):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    fig, ax = plt.subplots(figsize=(7, 7))
    for i, j in np.argwhere(w.blocked):
        ax.add_patch(Rectangle((X0 + i * CELL, Y0 + j * CELL), CELL, CELL, color="0.88"))
    for b in w.boxes:
        color, alpha = {"wall": ("0.3", 1), "push": ("peru", 1), "roof": ("tab:purple", 0.25)}[b.kind]
        ax.add_patch(Rectangle((b.x - b.sx / 2, b.y - b.sy / 2), b.sx, b.sy, color=color, alpha=alpha))
    for kind, x, y in w.clutter:
        ax.add_patch(Circle((x, y), BARREL_R if kind == "barrel" else CONE_R, color="tab:blue" if kind == "barrel" else "tab:orange"))
    for c in w.victims:
        ax.plot(*cell_center(*c), "r*", ms=11)
    ax.plot(*w.car_spawn, "bs", ms=8, label="car spawn")
    ax.plot(*w.drone_spawn, "k^", ms=9, label="drone spawn")
    ax.set(xlim=w.bounds[:2], ylim=w.bounds[2:], aspect="equal", title=world_stem(w.level, w.seed, w.n_victims, w.tiles, w.drone_far))
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def world_stem(level, seed, n_victims, tiles=1, drone_far=False):
    """File name of a generated world, without extension."""
    if tiles == 1 and not drone_far:
        return f"sar_L{level}_s{seed}_n{n_victims}"
    return f"sar_L{level}_t{tiles}{'_far' if drone_far else ''}_s{seed}_n{n_victims}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int, choices=(1, 2, 3), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-victims", type=int, default=5)
    ap.add_argument("--tiles", type=int, default=1, help="k = k x k maps")
    ap.add_argument("--drone-far", action="store_true", help="the drone starts far from the car")
    ap.add_argument("--preview", action="store_true", help="also save a PNG next to the layout")
    a = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    w = generate_world(a.level, a.seed, a.n_victims, a.tiles, a.drone_far)
    stem = world_stem(a.level, a.seed, a.n_victims, a.tiles, a.drone_far)
    wdir, ldir = os.path.join(root, "src/articubot_one/worlds/generated"), os.path.join(root, "voa/layouts/generated")
    os.makedirs(wdir, exist_ok=True)
    os.makedirs(ldir, exist_ok=True)
    with open(os.path.join(wdir, stem + ".world"), "w") as f:
        f.write(world_sdf(w))
    with open(os.path.join(ldir, stem + ".json"), "w") as f:
        json.dump(layout_dict(w), f)
    print(os.path.join(wdir, stem + ".world"))
    print(os.path.join(ldir, stem + ".json"))
    if a.preview:
        save_preview(os.path.join(ldir, stem + ".png"), w)
        print(os.path.join(ldir, stem + ".png"))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
