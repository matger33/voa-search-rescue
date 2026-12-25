"""Single-step VOA: the sampler, the three estimators, and the decision (proposal, equation 6)."""

import random

import numpy as np
import pytest

from voa.config import Config
from voa.drone_task_planner import HELP_BOTH, HELP_LOC, SHARE_DATA, DroneTaskPlanner, DroneView, NeverHelp
from voa.single_step_voa_drone import SingleStepVoa, VoaValue, make_voa_evaluator, meeting_tick
from voa.voa_core import HelpOption, VOA_Core

from .conftest import flat_belief

METHODS = ["futures", "first_action", "full_information"]


def lost_view(cfg, **kw):
    """A car that drove 100 cells (error std 1 cell), and a drone near it that knows 2 victims."""
    b = flat_belief(cfg)
    b[4, 15] = b[15, 15] = 0.97
    return DroneView(**{**dict(t=20, pos=np.array([12.5, 12.5]), belief=b, car_pos=np.array([9.5, 9.5]),
                               car_dist_since_loc=100.0, car_belief=flat_belief(cfg)), **kw})


def voa(cfg, seed=0):
    return SingleStepVoa(DroneTaskPlanner(cfg, seed=seed, help_rule=NeverHelp()), cfg, seed=seed)


class Fixed:
    """An evaluator that returns what the test says."""

    def __init__(self, *values):
        self.values = values

    def evaluate(self, view, options):
        return [VoaValue(m, se, 20) for (m, se), _ in zip(self.values, options)]


# ---------------- sampler ----------------
def test_sent_pois_are_not_counted_twice(cfg):
    b = flat_belief(cfg)
    car = b.copy()
    car[5, 5] = 0.9                                                # only because the drone sent it
    own = VOA_Core.car_own_evidence(car, {(5, 5): 0.9}, b[0, 0])
    assert own[5, 5] == pytest.approx(b[0, 0])


def test_worlds_have_the_remaining_victims_outside_rescued_and_blocked_cells(cfg):
    blocked = np.zeros((20, 20), dtype=bool)
    blocked[:10] = True
    v = lost_view(cfg, blocked=blocked, rescued_cells=[(15, 15)])
    for w in VOA_Core.voa_sampler(v, cfg, np.random.default_rng(0)):
        assert len(w.victims) == 4 and w.victims[:, 0].min() >= 10 and (15, 15) not in {tuple(c) for c in w.victims}


# ---------------- estimators ----------------
@pytest.mark.parametrize("method", METHODS)
def test_help_that_tells_nothing_is_worth_nothing(cfg, method):
    """Same worlds and dice with and without: an empty help must give exactly 0."""
    c = cfg.replace(voa_value_method=method, voa_sample_amount=6, t_max=60, voa_first_action_num_sims=10,
                    voa_first_action_repeats=2)
    v = make_voa_evaluator(c, np.random.default_rng(0)).evaluate(lost_view(c), [HelpOption("NONE")])[0]
    assert v.mean == 0.0 and v.se == 0.0


@pytest.mark.parametrize("method", METHODS)
def test_telling_a_lost_car_everything_pays(cfg, method):
    c = cfg.replace(voa_value_method=method, voa_sample_amount=20, voa_first_action_num_sims=40)
    both = HelpOption(HELP_BOTH, ((4, 15, 0.97), (15, 15, 0.97)))
    v = make_voa_evaluator(c, np.random.default_rng(1)).evaluate(lost_view(c), [both])[0]
    assert v.mean > 0


def test_full_information_poi_never_hurts_and_loc_needs_marks(cfg):
    c = cfg.replace(voa_value_method="full_information")
    ev = make_voa_evaluator(c, np.random.default_rng(0))
    poi = HelpOption(SHARE_DATA, ((4, 15, 0.97), (15, 15, 0.97)))
    v = ev.evaluate(lost_view(c, car_dist_since_loc=0.0), [poi, HelpOption(HELP_LOC)])
    assert v[0].mean > 0 and v[1].mean == 0.0                     # not lost, nothing marked: LOC changes nothing


def test_first_action_leaves_the_global_dice_alone(cfg):
    c = cfg.replace(voa_value_method="first_action", voa_first_action_num_sims=5, voa_first_action_repeats=1)
    random.seed(3)
    expect = random.random()
    random.seed(3)
    make_voa_evaluator(c, np.random.default_rng(0)).evaluate(lost_view(c), [HelpOption(HELP_LOC)])
    assert random.random() == expect


# ---------------- the decision ----------------
def test_meeting_tick(cfg):
    v = lost_view(cfg, pos=np.array([9.5, 0.5]))                  # 9 cells away, radio 4, speed 3
    assert meeting_tick(v, cfg) == 20 + 2


def test_helps_only_when_the_cautious_voa_beats_the_loss_in_j(cfg):
    c = cfg.replace(drone_num_sims=10, voa_mu_default=10.0, voa_confidence_z=2.0)
    far = lost_view(c, belief=flat_belief(c), pos=np.array([0.5, 0.5]))      # no POIs: LOC is the only option
    for mean, se, loss, helps in [(50, 5, 3.0, True), (50, 15, 3.0, False), (50, 5, 5.0, False), (-5, 0, 0.0, False)]:
        p = voa(c)
        p.evaluator = Fixed((mean, se))
        p.drone_loss = lambda view, info, loss=loss: (loss, 0.0)            # in POIs: x 10 J
        assert p.decide(far).is_help == helps, (mean, se, loss)


def test_helping_is_not_free_before_the_first_poi(cfg):
    """The old default μ = 0 made L_H = 0 until the first POI: any help with a positive cautious VOA won."""
    assert Config().voa_mu_default is None
    c = cfg.replace(drone_num_sims=10)
    p = voa(c)
    mu = p.mu(lost_view(c, car_dist_since_loc=0.0))
    assert 1.0 < mu < c.t_max                                       # J saved by revealing one victim
    assert p.mu(lost_view(c, car_dist_since_loc=0.0)) == mu         # not measured again right away


def test_mu_becomes_the_running_average_and_is_never_negative(cfg):
    p = voa(cfg)
    p.update_mu([HelpOption(SHARE_DATA, ((1, 1, 0.9), (2, 2, 0.9)))], [VoaValue(60.0, 1.0, 20)])
    assert p.mu(None) == 30.0
    p.update_mu([HelpOption(SHARE_DATA, ((1, 1, 0.9),))], [VoaValue(-500.0, 1.0, 20)])
    assert p.mu(None) == 0.0


def test_cooldown(cfg):
    c = cfg.replace(drone_num_sims=5, voa_mu_default=0.0)
    p = voa(c)
    p.evaluator = Fixed((100, 0), (0, 0), (0, 0))
    assert p.decide(lost_view(c)).is_help
    assert not p.decide(lost_view(c, t=25)).is_help
    assert p.decide(lost_view(c, t=31)).is_help


def test_the_loss_counts_the_flight(cfg):
    """Farther from the car = more search lost."""
    c = cfg.replace(drone_num_sims=200, drone_ucb_c=1.0)
    p = voa(c)
    v = lost_view(c, belief=np.full((20, 20), 0.05), pos=np.array([0.5, 0.5]), car_pos=np.array([19.5, 19.5]))
    assert p.drone_loss(v, {"action_value": p.base.value(v)})[0] > 0
