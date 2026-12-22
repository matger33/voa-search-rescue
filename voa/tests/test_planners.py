"""Belief, sensors, paths, and the two base planners."""

import numpy as np
import pytest

from voa.belief import bayes_update, combine, uncombine
from voa.car_planner import EXPLORE, GOTO, CarAction, CarPlanner, CarView
from voa.drone_task_planner import HELP_BOTH, HELP_LOC, SHARE_DATA, DroneTaskPlanner, DroneView, NeverHelp
from voa.grid_paths import ObstacleMap, follow
from voa.homing import homing_offset
from voa.samplers import sample_victims
from voa.sensors import SensorSuite

from .conftest import flat_belief, make_car_state, prior


def drone_view(cfg, belief=None, **kw):
    kw = {"t": 0, "pos": np.array([2.5, 2.5]), "car_pos": np.array([10.5, 10.5]), **kw}
    return DroneView(belief=flat_belief(cfg) if belief is None else belief, **kw)


# ---------------- belief ----------------
def test_uncombine_undoes_combine():
    a, b, q = 0.3, 0.8, 0.0125
    assert uncombine(combine(a, b, q), b, q) == pytest.approx(a)


def test_combining_with_the_prior_changes_nothing():
    assert combine(0.4, 0.0125, 0.0125) == pytest.approx(0.4)


def test_bayes_update():
    p = np.full((2, 2), 0.5)
    bayes_update(p, np.array([0]), np.array([1]), np.array([0.9]), np.array([0.1]))
    assert p[0, 1] == pytest.approx(0.9) and p[0, 0] == 0.5


# ---------------- sensors ----------------
def test_detection_rates_match_the_model(cfg):
    suite, rng = SensorSuite([cfg.drone_sensors[0]], 20, 20), np.random.default_rng(0)
    grid = np.zeros((20, 20), dtype=bool)
    grid[12, 10] = True
    hits = np.zeros((20, 20))
    for _ in range(4000):
        r = suite.sense((10, 10), grid, rng)
        hits[r.xs[r.z[0]], r.ys[r.z[0]]] += 1
    s = cfg.drone_sensors[0]
    assert hits[12, 10] / 4000 == pytest.approx(s.p_max * np.exp(-4 / (2 * s.falloff ** 2)), abs=0.03)
    assert hits[8, 10] / 4000 == pytest.approx(s.eps, abs=0.012) and hits[17, 10] == 0


def test_a_reading_rebuilt_from_cells_is_the_same(cfg):
    suite = SensorSuite([cfg.car_sensors[0]], 20, 20)
    grid = np.zeros((20, 20), dtype=bool)
    grid[1:4, 0:3] = True
    r = suite.sense((1, 1), grid, np.random.default_rng(1))
    again = suite.reading_from_cells((1, 1), list(zip(r.xs[r.z[0]], r.ys[r.z[0]])))
    assert all(np.array_equal(a, b) for a, b in zip(suite.likelihoods(r), suite.likelihoods(again)))


def test_sampled_worlds_follow_strong_beliefs(cfg):
    b = flat_belief(cfg)
    b[4, 7] = 0.95
    rng = np.random.default_rng(0)
    worlds = [sample_victims(b, 5, rng) for _ in range(300)]
    assert all(len({tuple(v) for v in w}) == 5 for w in worlds)
    assert np.mean([(4, 7) in {tuple(v) for v in w} for w in worlds]) > 0.85


# ---------------- paths ----------------
def test_open_map_is_a_straight_line():
    p, moved, arrived = follow((0.5, 0.5), (3.5, 4.5), 2.5, None)
    assert np.allclose(p, (2.0, 2.5)) and moved == 2.5 and not arrived


def test_no_corner_cutting_and_unreachable_is_given_up():
    blocked = np.zeros((6, 6), dtype=bool)
    blocked[3, :] = True
    m = ObstacleMap(blocked)
    assert follow((0.5, 0.5), (5.5, 0.5), 1.0, m)[1:] == (0.0, True)
    blocked = np.zeros((3, 3), dtype=bool)
    blocked[1, 0] = True
    assert ObstacleMap(blocked).distance_from((0, 0))[1, 1] == pytest.approx(2.0)      # not sqrt(2)


# ---------------- car ----------------
def test_goto_rescues_with_no_error_and_misses_when_lost(cfg):
    p = CarPlanner(cfg, seed=0)
    s = make_car_state(cfg, [(9, 5)])
    nxt, obs, reward, ticks = p.simulate_macro(s, CarAction(GOTO, (9, 5)), stop_on_candidate=False)
    assert obs.rescued and ticks == 4 and reward == -4
    lost = make_car_state(cfg, [(9, 5)], error=(0.0, 2.0))
    assert not p.simulate_macro(lost, CarAction(GOTO, (9, 5)), stop_on_candidate=False)[1].rescued


def test_loc_help_snaps_the_estimate_not_the_car(cfg):
    p = CarPlanner(cfg)
    s = make_car_state(cfg, [(9, 5)], error=(1.0, 1.0))
    h = p.apply_help(s, loc=True)
    assert np.allclose(h.true_pos, s.true_pos) and np.allclose(h.est_pos, s.true_pos)


def test_a_pending_help_arrives_at_its_tick(cfg):
    p = CarPlanner(cfg, seed=0)
    s = make_car_state(cfg, [(19, 19)], error=(1.0, 0.0))
    s.pending_help = (3, True, ((9, 9, 0.9),))
    nxt, _, _, ticks = p.simulate_macro(s, CarAction(GOTO, (15, 5)), stop_on_candidate=False)
    assert ticks == 3 and np.allclose(nxt.pose_error, 0) and nxt.pending_help is None and nxt.belief[9, 9] > 0.85


def test_car_goes_for_the_only_likely_cell(cfg):
    """One victim left and one likely cell: straight there (with more victims, few simulations are too noisy to say)."""
    b = np.full((20, 20), 1e-4)
    b[8, 15] = 0.98
    c = cfg.replace(car_num_sims=200, ucb_c=5.0)
    a = CarPlanner(c, seed=0).decide(CarView(t=0, pos=np.array([5.5, 5.5]), belief=b, n_remaining=1))
    assert a.kind == GOTO and a.target == (8, 15)


def test_explore_regions_cover_the_map(cfg):
    p = CarPlanner(cfg)
    pts = np.array([w for k in range(len(p.regions)) for w in p.macro_waypoints(CarAction(EXPLORE, k), (0, 0))])
    assert pts.min() >= 0 and pts.max() <= 20 and len(p.regions) == 9


def test_homing_ignores_nothing_when_nothing_is_seen():
    assert homing_offset([]) is None


# ---------------- drone ----------------
def test_threshold_rule(cfg):
    p = DroneTaskPlanner(cfg.replace(help_d0=1.0, help_n0=2))
    b = flat_belief(cfg)
    b[3, 3] = b[4, 4] = 0.9
    ask = lambda **kw: p.help_rule.decide(p, drone_view(cfg, **kw))
    assert ask() is None
    assert ask(car_dist_since_loc=150.0).kind == HELP_LOC
    assert ask(belief=b).kind == SHARE_DATA
    assert ask(belief=b, car_dist_since_loc=150.0).kind == HELP_BOTH
    assert ask(belief=b, sent_pois=[(3, 3)]) is None


def test_the_drone_searches_where_the_belief_is(cfg):
    b = np.full((20, 20), 1e-4)
    b[15:20, 15:20] = 0.2
    p = DroneTaskPlanner(cfg.replace(drone_num_sims=60), seed=0, help_rule=NeverHelp())
    a = p.decide(drone_view(cfg, belief=b, pos=np.array([12.5, 12.5])))
    assert a.target == p.region_of((17.5, 17.5))


def test_big_worlds_offer_the_best_regions_not_the_first_ones(cfg):
    big = cfg.replace(grid_w=60, grid_h=60, drone_num_sims=30)
    p = DroneTaskPlanner(big, seed=0, help_rule=NeverHelp())
    assert len(p.regions) == 144
    v = drone_view(big, pos=np.array([50.5, 50.5]))
    acts = p.root_actions(p.sample_state(v, 5))
    assert len(acts) == 16 and p.region_of((50.5, 50.5)) in {a.target for a in acts}


def test_the_drone_learns_nothing_about_covered_cells(cfg):
    roof = np.zeros((20, 20), dtype=bool)
    roof[2:6, 2:6] = True
    p = DroneTaskPlanner(cfg, seed=0, help_rule=NeverHelp())
    p.covered = roof
    s = p.sample_state(drone_view(cfg, covered=roof), 5)
    nxt = p.simulate_macro(s, p.greedy_action(s))[0]
    assert np.allclose(nxt.belief[roof], prior(cfg)) and not np.allclose(nxt.belief, prior(cfg))
