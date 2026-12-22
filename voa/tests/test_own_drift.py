"""The car models its own drift and broadcasts its pose uncertainty (Config.car_models_own_drift, 2026-12-16)."""

import math

import numpy as np
import pytest

from voa.benchmark.episode import CarLite, DroneLite, run_episode
from voa.benchmark.worlds import make_config, make_world
from voa.car_planner import CarPlanner, CarView, DriftForVOA, NoDrift, own_pose_std
from voa.drone_task_planner import DroneTaskPlanner, DroneView, car_error_std
from voa.voa_core import VOA_Core

from .conftest import flat_belief


def drone_view(cfg, dist=16.0, car_pose_std=None):
    return DroneView(t=0, pos=np.array([2.5, 2.5]), belief=flat_belief(cfg), car_pos=np.array([10.5, 10.5]),
                     car_dist_since_loc=dist, car_pose_std=car_pose_std)


# ---------------- the switch off = the old behavior ----------------
def test_off_by_default_the_car_trusts_its_estimate(cfg):
    assert cfg.car_models_own_drift is False
    assert own_pose_std(cfg, 100.0) == 0.0
    assert isinstance(CarPlanner(cfg).motion, NoDrift) and not isinstance(CarPlanner(cfg).motion, DriftForVOA)


def test_off_the_car_broadcasts_no_std(cfg):
    assert CarLite.broadcast.__qualname__  # sanity: the method exists
    car = CarLite(cfg, seed=0)
    car.dist_since_loc = 9.0

    class W:  # the smallest world the broadcast reads
        car_est = np.array([1.0, 1.0])
    assert car.broadcast(W())["pose_std"] is None


# ---------------- the switch on ----------------
def test_on_the_std_grows_with_the_square_root_of_distance(cfg):
    on = cfg.replace(car_models_own_drift=True, sigma_odo=0.1)
    assert own_pose_std(on, 0.0) == 0.0
    assert own_pose_std(on, 16.0) == pytest.approx(0.4)
    assert own_pose_std(on.replace(car_assumed_odometry_noise=0.2), 16.0) == pytest.approx(0.8)   # the car's own sigma


def test_on_the_car_imagines_itself_drifting(cfg):
    on = cfg.replace(car_models_own_drift=True, car_assumed_odometry_noise=0.3)
    motion = CarPlanner(on).motion
    assert isinstance(motion, DriftForVOA) and motion.sigma_odo == pytest.approx(0.3)


def test_on_the_car_broadcasts_its_std(cfg):
    on = cfg.replace(car_models_own_drift=True, sigma_odo=0.1)
    car = CarLite(on, seed=0)
    car.dist_since_loc = 25.0

    class W:
        car_est = np.array([1.0, 1.0])
    assert car.broadcast(W())["pose_std"] == pytest.approx(0.5)


# ---------------- the drone uses the car's report ----------------
def test_drone_uses_the_cars_report_when_there_is_one(cfg):
    assert car_error_std(drone_view(cfg, dist=16.0), 0.1) == pytest.approx(0.4)             # computed itself
    assert car_error_std(drone_view(cfg, dist=16.0, car_pose_std=1.5), 0.1) == pytest.approx(1.5)   # reported


def test_threshold_rule_drift_estimate_follows_the_report(cfg):
    planner = DroneTaskPlanner(cfg, seed=0)
    assert planner.drift_estimate(drone_view(cfg, dist=16.0, car_pose_std=0.0)) == 0.0
    assert planner.drift_estimate(drone_view(cfg, dist=16.0)) == pytest.approx(cfg.sigma_odo * 4)


def test_voa_sampler_draws_errors_with_the_reported_std(cfg):
    rng = np.random.default_rng(0)
    zero = VOA_Core.voa_sampler(drone_view(cfg, dist=100.0, car_pose_std=0.0), cfg, rng)
    assert all(np.allclose(w.pose_error, 0.0) for w in zero)
    wide = VOA_Core.voa_sampler(drone_view(cfg, dist=0.0, car_pose_std=3.0), cfg.replace(voa_sample_amount=400), rng)
    errs = np.array([w.pose_error for w in wide])
    assert errs.std() == pytest.approx(3.0, rel=0.15)


# ---------------- a whole episode ----------------
@pytest.mark.slow
def test_an_episode_runs_with_the_switch_on():
    cfg = make_config(tiles=1, n_victims=5, t_max=80, car_models_own_drift=True)
    r = run_episode(cfg, make_world(3, 1, 0, 5), "threshold")
    assert 0 < r["J"] <= 5 * 80
