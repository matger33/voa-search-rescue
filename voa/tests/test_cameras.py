"""Realistic cameras: field of view, heading, walls (voa/sensors.py, Config.realistic_cameras)."""

import numpy as np
import pytest

from voa.belief import bayes_update
from voa.benchmark.truth_sim import TruthWorld
from voa.car_planner import CarAction, CarPlanner, GOTO, heading_after
from voa.config import Config, SensorConfig
from voa.grid_paths import ObstacleMap
from voa.sensors import SensorSuite, sensor_config
from .conftest import make_car_state

CAM = sensor_config(Config().car_sensors, "camera")


def seen_cells(suite, cell, heading=0.0):
    s = suite.seen_from(cell, heading)[0] & suite.in_range[0]
    return {(cell[0] + int(i), cell[1] + int(j)) for i, j in zip(suite.di[s], suite.dj[s])}


def test_switch_gives_the_old_cameras_back_and_keeps_custom_ones():
    new, old = Config(), Config(realistic_cameras=False)
    assert sensor_config(new.car_sensors, "camera").range == 8 and sensor_config(old.car_sensors, "camera").range == 1
    assert new.replace(realistic_cameras=False) == old and old.replace(realistic_cameras=True) == new
    mine = [SensorConfig("camera", 2.0, 0.9, 1.0, 0.01)]
    assert Config(car_sensors=mine, realistic_cameras=False).replace(realistic_cameras=True).car_sensors == mine
    assert SensorSuite(old.car_sensors, 20, 20).seen_from((5, 5), 0.0) is None


@pytest.mark.parametrize("heading, ahead, behind", [(0.0, (14, 10), (6, 10)), (np.pi / 2, (10, 14), (10, 6)),
                                                    (np.pi, (6, 10), (14, 10)), (-np.pi / 2, (10, 6), (10, 14))])
def test_the_car_sees_forward_only(heading, ahead, behind):
    seen = seen_cells(SensorSuite([CAM], 20, 20), (10, 10), heading)
    assert ahead in seen and behind not in seen and (10, 10) in seen


def test_walls_hide_what_is_behind_them_from_the_car():
    blocked = np.zeros((20, 20), dtype=bool)
    blocked[13, 5:16] = True
    suite = SensorSuite([CAM], 20, 20)
    suite.set_walls(blocked)
    seen = seen_cells(suite, (10, 10))
    assert (12, 10) in seen and (14, 10) not in seen and (16, 11) not in seen


def test_the_drone_sees_over_a_wall_except_right_behind_it():
    blocked = np.zeros((20, 20), dtype=bool)
    blocked[14, :] = True
    suite = SensorSuite([sensor_config(Config().drone_sensors, "camera")], 20, 20)
    suite.set_walls(blocked)
    seen = seen_cells(suite, (10, 10))
    assert (15, 10) not in seen                                      # 5 cells away, the wall at 4/5 of the way
    blocked2 = np.zeros((20, 20), dtype=bool)
    blocked2[12, :] = True
    suite.set_walls(blocked2)
    assert (15, 10) in seen_cells(suite, (10, 10))                   # the wall at 2/5: it looks over it


def test_unseen_cells_give_no_evidence_and_match_the_truth():
    """The robot updates exactly the cells the true camera saw."""
    cfg = Config()
    blocked = np.zeros((20, 20), dtype=bool)
    blocked[13, 5:16] = True
    w = TruthWorld(cfg, [(16, 10)], (10.5, 10.5), (10.5, 10.5), seed=0, obstacles=ObstacleMap(blocked))
    hits = w.detect("car")["camera"]
    suite = SensorSuite([CAM], 20, 20)
    r = suite.reading_from_cells((10, 10), [(10 + i, 10 + j) for i, j in hits], w.seen["car", "camera"])
    p = np.full((20, 20), 0.5)
    bayes_update(p, r.xs, r.ys, *suite.likelihoods(r))
    assert p[16, 10] == 0.5 and p[6, 10] == 0.5 and p[12, 10] != 0.5


def test_heading_follows_the_drive_in_truth_and_imagination():
    assert heading_after((0, 0), (0, 1), 0.0) == pytest.approx(np.pi / 2)
    assert heading_after((0, 0), (0, 0.01), 1.0) == 1.0
    cfg = Config()
    w = TruthWorld(cfg, [(16, 10)], (10.5, 10.5), (0.5, 0.5), seed=0)
    w.move_car((10.5, 15.5), 1.0)
    w.tick()
    assert w.car_heading == pytest.approx(np.pi / 2)
    s = make_car_state(cfg, [(2, 2)], est=(10.5, 10.5))
    nxt, *_ = CarPlanner(cfg, seed=0).simulate_macro(s, CarAction(GOTO, (10, 14)), max_ticks=1)
    assert nxt.heading == pytest.approx(np.pi / 2)
