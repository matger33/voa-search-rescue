"""INSPECT: the drone goes down in front of a roof's opening and looks in (voa/roofs.py)."""

import numpy as np
import pytest

from voa.benchmark.episode import DroneLite
from voa.benchmark.truth_sim import TruthWorld
from voa.benchmark.worlds import make_config, make_world
from voa.drone_task_planner import INSPECT, DroneAction, DroneState, DroneTaskPlanner, DroneView
from voa.roofs import RoofSites, roof_sites


def roofed(cfg, seed=0, tiles=1):
    spec = make_world(3, tiles, seed, cfg.n_victims)
    covered = np.zeros((cfg.grid_w, cfg.grid_h), dtype=bool)
    covered[tuple(np.array(spec.covered).T)] = True
    return spec, covered


@pytest.mark.parametrize("tiles", [1, 2])
def test_sites_see_every_covered_cell_from_outside(tiles):
    cfg = make_config(tiles)
    for seed in range(15):
        spec, covered = roofed(cfg, seed, tiles)
        sites = RoofSites(cfg, covered, spec.obstacles)
        seen = np.zeros_like(covered)
        for s in sites.sites:
            assert not covered[s.cell] and spec.obstacles.is_free(s.cell)
            assert covered[s.xs, s.ys].all()
            assert np.all(np.diff(s.p_hit) < 0)                    # farther in = harder to see
            seen[s.xs, s.ys] = True
        assert (seen == covered).all()


def test_off_or_no_roofs_means_no_sites():
    cfg = make_config(1)
    spec, covered = roofed(cfg)
    assert roof_sites(cfg.replace(drone_can_look_under_roofs=False), covered, spec.obstacles) is None
    assert roof_sites(cfg, np.zeros_like(covered), spec.obstacles) is None


def planner_at_site(cfg, seed=0):
    spec, covered = roofed(cfg, seed)
    p = DroneTaskPlanner(cfg, seed=0)
    sites = roof_sites(cfg, covered, spec.obstacles)
    belief = np.full(covered.shape, cfg.n_victims / covered.size)
    view = DroneView(t=0, pos=np.array(sites.center(0)), belief=belief, covered=covered, blocked=spec.obstacles.blocked,
                     obstacle_map=spec.obstacles)
    p.sites, p._sites_of, p.covered, p.blocked = sites, covered, covered, spec.obstacles.blocked
    return p, view


def test_imagined_look_takes_its_ticks_and_finds_the_victim():
    cfg = make_config(1)
    p, view = planner_at_site(cfg)
    s = p.sites.sites[0]
    victim = np.array([[s.xs[0], s.ys[0]]])
    found = 0
    for _ in range(200):
        state = DroneState(victim, view.pos.copy(), view.belief.copy(), view.belief > cfg.poi_theta, 0)
        nxt, _, _, ticks = p.simulate_macro(state, DroneAction(INSPECT, 0))
        assert ticks == 2 + cfg.drone_look_ticks
        found += bool(nxt.found[s.xs[0], s.ys[0]])
    assert found > 150                                            # 3 looks at p = 0.78: at least 2 hits in 87%


def test_only_the_rest_of_the_world_left_to_search_is_under_the_roof():
    """Everything in the open was searched: the drone looks under the roofs instead of sweeping again."""
    cfg = make_config(1, drone_num_sims=400)
    p, view = planner_at_site(cfg)
    view.belief[~view.covered] = 1e-4
    assert p.decide(view).kind == INSPECT


class AlwaysInspect(DroneTaskPlanner):
    def decide(self, view):
        super().decide(view)
        return DroneAction(INSPECT, 0)


def test_the_benchmark_drone_goes_down_looks_and_finds_the_victim():
    """DroneLite + TruthWorld: 1 tick down, the looks, 1 tick up, camera off while low; the victim becomes a POI."""
    cfg = make_config(1, "tiny")
    spec, covered = roofed(cfg)
    sites = roof_sites(cfg, covered, spec.obstacles)
    victim = (int(sites.sites[0].xs[0]), int(sites.sites[0].ys[0]))
    world = TruthWorld(cfg, [victim], spec.car_start, sites.center(0), seed=0, obstacles=spec.obstacles, covered=covered)
    drone = DroneLite(cfg, AlwaysInspect(cfg, seed=0), True, spec.obstacles, covered)
    bc = {"est": np.array(spec.car_start), "rescued_cells": [], "dist_since_loc": 0.0, "belief": drone.belief.p}
    names = []
    for _ in range(2 * (2 + cfg.drone_look_ticks)):
        drone.maybe_decide(world, bc)
        drone.move(world, bc)
        drone.report_height(world)
        world.tick()
        seen = world.detect("drone")
        names.append(sorted(seen))
        drone.sense(world, seen, [])
    one = [["signal"]] + [["look", "signal"]] * cfg.drone_look_ticks + [["signal"]]
    assert names == one + one
    assert drone.n_decisions == 2
    assert drone.belief.p[victim] > cfg.poi_theta
