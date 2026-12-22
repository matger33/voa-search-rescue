"""The offline benchmark's truth, worlds, experiment files and runs."""

import json
import os

import numpy as np
import pytest
import yaml

from voa import make_world as mw
from voa.benchmark import experiment as ex
from voa.benchmark.episode import CarLite, run_episode
from voa.benchmark.results import paired
from voa.benchmark.run import run_all, run_task, save
from voa.benchmark.truth_sim import CAR_SENSE, TruthParams, TruthWorld
from voa.benchmark.worlds import CAR_START, make_config, make_world
from voa.config import SensorConfig
from voa.grid_paths import ObstacleMap

SURE = [SensorConfig("camera", range=1.0, p_max=1.0, falloff=1000.0, eps=0.0)]


def truth(cfg, victims=((10, 10), (3, 3)), car=(5.5, 5.5), drone=(5.5, 5.5), **kw):
    return TruthWorld(cfg, victims, car, drone, seed=0, **kw)


# ---------------- J ----------------
def test_j_adds_one_per_waiting_victim_per_tick(cfg):
    w = truth(cfg)
    w.tick()
    w.rescued[0] = True
    w.tick()
    assert w.J == 3


def test_done_at_t_max_or_when_everyone_is_rescued(cfg):
    w = truth(cfg.replace(t_max=2))
    assert not w.done()
    w.tick(), w.tick()
    assert w.done()
    w = truth(cfg)
    w.rescued[:] = True
    assert w.done()


# ---------------- motion ----------------
def test_car_moves_at_most_step_cells(cfg):
    w = truth(cfg)
    moved, arrived = w.move_car((9.5, 5.5), 1.0)
    assert moved == 1.0 and not arrived and np.allclose(w.car_true, (6.5, 5.5))


def test_true_car_drives_around_obstacles(cfg):
    blocked = np.zeros((20, 20), dtype=bool)
    blocked[7, 2:9] = True
    w = truth(cfg.replace(sigma_odo=0.0), obstacles=ObstacleMap(blocked))
    total = 0.0
    for _ in range(60):
        moved, arrived = w.move_car((9.5, 5.5), 1.0)
        total += moved
        assert not blocked[tuple(np.floor(w.car_true).astype(int))]
        if arrived:
            break
    assert np.allclose(w.car_true, (9.5, 5.5)) and total > 6


def test_no_drift_when_sigma_is_zero(cfg):
    w = truth(cfg.replace(sigma_odo=0.0))
    w.move_car((9.5, 5.5), 3.0)
    assert np.allclose(w.car_error, 0)


def test_real_drift_grows_the_error(cfg):
    ends = []
    for s in range(200):
        w = TruthWorld(cfg, [(1, 1)], (0.5, 5.5), (0, 0), seed=s)
        for _ in range(16):
            w.move_car((19.5, 5.5), 1.0)
            w.tick()
        ends.append(w.car_error)
    assert np.std(ends) == pytest.approx(cfg.sigma_odo * 4, rel=0.15)


def test_true_drift_can_differ_from_what_the_planners_assume(cfg):
    w = truth(cfg, params=TruthParams(sigma_odo=0.0))
    w.move_car((9.5, 5.5), 3.0)
    assert np.allclose(w.car_error, 0)


def test_drone_flies_straight_over_obstacles(cfg):
    w = truth(cfg, obstacles=ObstacleMap(np.eye(20, dtype=bool)))
    w.move_drone((8.5, 5.5), 3.0)
    assert np.allclose(w.drone_pos, (8.5, 5.5))


# ---------------- rescue, radio, help ----------------
def test_rescue_needs_the_true_position(cfg):
    w = truth(cfg, victims=[(8, 5)])
    w.car_error = np.array([3.0, 0.0])                # it THINKS it is on the victim
    assert w.check_rescue() is None
    w.car_true = np.array([8.2, 5.7])
    assert w.check_rescue() == (8, 5)


def test_a_victim_is_rescued_only_once(cfg):
    w = truth(cfg, victims=[(5, 5)])
    assert w.check_rescue() == (5, 5) and w.check_rescue() is None


def test_radio_uses_the_true_distance(cfg):
    w = truth(cfg, car=(5.5, 5.5), drone=(5.5, 9.4))
    w.car_error = np.array([10.0, 10.0])
    assert w.radio_ok()
    w.drone_pos = np.array([5.5, 9.6])
    assert not w.radio_ok()


def test_loc_help_zeroes_the_error_but_does_not_move_the_car(cfg):
    w = truth(cfg)
    w.car_error = np.array([1.0, -1.0])
    w.reset_car_error()
    assert np.allclose(w.car_est, (5.5, 5.5))


# ---------------- sensing ----------------
def test_detections_are_relative_offsets_within_range(cfg):
    w = truth(cfg)
    for _ in range(20):
        for name, hits in w.detect("drone").items():
            r = {c.name: c.range for c in cfg.drone_sensors}[name]
            assert all(np.hypot(*h) <= r for h in hits)
        w.tick()


def test_a_victim_under_the_camera_is_usually_seen(cfg):
    w = truth(cfg, victims=[(5, 5)])
    seen = 0
    for _ in range(100):
        seen += (0, 0) in w.detect("car")["camera"]
        w.tick()
    assert seen > 85


def test_a_rescued_victim_is_no_longer_detected(cfg):
    w = truth(cfg, victims=[(5, 5)], params=TruthParams(car_sensors=SURE))
    assert w.detect("car")["camera"] == [(0, 0)]
    w.check_rescue()
    assert w.detect("car")["camera"] == []


def test_the_drone_sees_nothing_under_a_roof_but_the_car_does(cfg):
    roof = np.zeros((20, 20), dtype=bool)
    roof[5, 5] = True
    w = truth(cfg, victims=[(5, 5)], covered=roof, params=TruthParams(car_sensors=SURE, drone_sensors=SURE))
    assert w.detect("drone")["camera"] == [] and w.detect("car")["camera"] == [(0, 0)]


def test_same_world_tick_and_stream_give_the_same_dice(cfg):
    a, b = truth(cfg), truth(cfg)
    b.dice(99).random(7)                               # another stream doesn't disturb this one
    assert a.dice(CAR_SENSE).random() == b.dice(CAR_SENSE).random()


def test_the_car_records_detections_around_its_estimate(cfg):
    w = truth(cfg)
    w.car_error = np.array([2.0, 0.0])
    car = CarLite(cfg, seed=0)
    car.sense(w, {"camera": [(1, 0)]})
    assert np.unravel_index(car.belief.p.argmax(), car.belief.p.shape) == (8, 5)      # est cell (7, 5) + (1, 0)


# ---------------- worlds ----------------
@pytest.mark.parametrize("level,tiles", [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3)])
def test_every_victim_is_reachable_by_the_car(level, tiles):
    for seed in range(5):
        w = make_world(level, tiles, seed, 5 * tiles)
        d = w.obstacles.distance_from(tuple(int(v) for v in CAR_START))
        assert len({tuple(v) for v in w.victims}) == 5 * tiles
        assert all(np.isfinite(d[i, j]) for i, j in w.victims)


def test_level_3_hides_victims_in_the_tunnel_cave_and_closed_room():
    w = mw.generate_world(3, 4, 5)
    assert sum(tuple(v) in set(w.covered) for v in w.victims) >= 2
    assert sum(b.kind == "push" for b in w.boxes) == 1


@pytest.mark.parametrize("level", [0, 3])
@pytest.mark.parametrize("tiles", [1, 3])
def test_a_far_drone_really_starts_far(level, tiles):
    near, far = make_world(level, tiles, 0, 5), make_world(level, tiles, 0, 5, drone_far=True)
    d = lambda w: np.hypot(*np.subtract(w.car_start, w.drone_start))
    assert d(far) > d(near) + 8
    assert all(0 <= c < 20 * tiles for c in far.drone_start)
    assert np.array_equal(near.victims, far.victims)


def test_layout_file_round_trip(tmp_path):
    w = mw.generate_world(3, 1, 5)
    p = tmp_path / "w.json"
    p.write_text(json.dumps(mw.layout_dict(w)))
    m = mw.obstacle_map_from_layout(json.loads(p.read_text()))
    assert np.array_equal(m.blocked, w.blocked) and np.array_equal(m.edges, w.edges)


# ---------------- experiment files ----------------
def minimal(**kw):
    return {"name": "x", "worlds": {"level": 0, "seeds": 1}, "models": {"a": {"policy": "never"}}, **kw}


def test_a_misspelled_name_suggests_the_right_one():
    with pytest.raises(ex.ExperimentError, match="help_d0"):
        ex.validate(minimal(models={"a": {"policy": "threshold", "help_do": 1}}))


def test_every_experiment_file_is_valid():
    d = os.path.join(os.path.dirname(ex.__file__), "..", "experiments")
    for f in os.listdir(d):
        assert ex.tasks(ex.load(os.path.join(d, f)))


def test_better_means_more_rescued_then_lower_j():
    r = lambda J, n: {"J": J, "rescued": n}
    p = paired({0: r(900, 5), 1: r(500, 4), 2: r(1, 1)}, {0: r(800, 4), 1: r(600, 4), 2: r(1, 1)})
    assert p[2:] == (2, 1, 0) and p[0] == 0


def test_run_and_save(tmp_path):
    exp = minimal(budget="tiny", config={"t_max": 15}, models={m: {"policy": m} for m in ("never", "threshold", "voa")})
    f = tmp_path / "x.yaml"
    f.write_text(yaml.safe_dump(exp))
    exp = ex.load(str(f))
    results, wall = run_all(ex.tasks(exp), jobs=1, progress=False)
    text = save(results, exp, str(f), str(tmp_path / "out"), wall, 1)
    assert "voa" in text and len(json.load(open(tmp_path / "out" / "episodes.json"))) == 3
    again = run_task(ex.tasks(exp)[2])
    assert again["J"] == [r for r in results if r["model"] == "voa"][0]["J"]


@pytest.mark.slow
def test_same_episode_twice_is_identical():
    cfg = make_config(1, "tiny", t_max=60)
    a, b = (run_episode(cfg, make_world(3, 1, 0, 5), "voa", record=True) for _ in range(2))
    assert a["J"] == b["J"] and a["trace"] == b["trace"]


def test_a_picture_of_a_saved_run(tmp_path):
    from voa.benchmark.visualize import picture
    exp = {"name": "x", "worlds": {"level": 3, "seeds": 1}, "budget": "tiny", "config": {"t_max": 15}, "models": {m: {"policy": m} for m in ("never", "threshold")}}
    f = tmp_path / "x.yaml"
    f.write_text(yaml.safe_dump(exp))
    exp = ex.load(str(f))
    results, wall = run_all(ex.tasks(exp), jobs=1, progress=False)
    save(results, exp, str(f), str(tmp_path / "out"), wall, 1)
    assert os.path.getsize(picture(str(tmp_path / "out"))) > 10000


@pytest.mark.parametrize("level,tiles", [(1, 2), (2, 2), (3, 2), (3, 3)])
def test_big_worlds_are_valid_and_repeatable(level, tiles):
    for seed in range(6):
        w, again = (mw.generate_world(level, seed, 10, tiles) for _ in range(2))
        assert mw.world_sdf(w) == mw.world_sdf(again) and w.victims == again.victims
        assert w.blocked.shape == (20 * tiles, 20 * tiles)
        assert len(set(w.victims)) == 10 and not any(w.blocked[v] for v in w.victims)
        for x, y in (w.car_spawn, w.drone_spawn):
            assert not w.blocked[mw.cell_of(x, y)]


def test_big_worlds_are_not_copies_of_one_floor_plan():
    """The four quarters of a world have different walls, and so do different worlds."""
    plans = set()
    for seed in range(6):
        w = mw.generate_world(2, seed, 10, 2)
        walls = [b for b in w.boxes if b.name.startswith("wall") and b.name[4].isdigit()]
        q = {(x, y): frozenset((round(b.x - 10 * x, 2), round(b.y - 10 * y, 2), round(b.sx, 2), round(b.sy, 2)) for b in walls
                               if (b.x > 4) == x and (b.y > 5) == y) for x in (False, True) for y in (False, True)}
        assert len(set(q.values())) == 4
        plans.add(frozenset((b.x, b.y) for b in walls))
    assert len(plans) == 6


def test_a_box_is_the_only_way_into_its_room():
    for seed in range(4):
        w = mw.generate_world(3, seed, 10, 2)
        assert sum(b.kind == "push" for b in w.boxes) >= 2
        R = mw.Raster(w.bounds)
        shut = R.cells(R.reachable(R.free_for_car(w.boxes, w.clutter, True), w.car_spawn))
        free = R.free_for_car(w.boxes, w.clutter, False)
        assert (free & ~R.reachable(free, w.car_spawn)).sum() * mw.RES ** 2 < 10              # no room is walled off
        assert (shut & w.blocked).sum() == 0 and (~w.blocked & ~shut).sum() > 10      # some cells need the box pushed
