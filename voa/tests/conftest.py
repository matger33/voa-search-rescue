"""Shared helpers for the voa tests.

Run (from dev_ws):   python3 -m pytest voa/tests            fast tests only (a few seconds)
                     python3 -m pytest voa/tests -m slow    the slow / statistical ones
                     python3 -m pytest voa/tests -v -s      see every test name and anything printed
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))   # so `import voa` works

from voa.car_planner import CarState  # noqa: E402
from voa.config import Config  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: statistical or POMCP tests (run with -m slow)")


def pytest_collection_modifyitems(config, items):
    """Skip slow tests unless asked for with -m slow."""
    if "slow" in (config.getoption("-m") or ""):
        return
    skip = pytest.mark.skip(reason="slow (run with -m slow)")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def cfg():
    return Config()


def prior(cfg):
    """The starting belief per cell: N / number of cells."""
    return cfg.n_victims / (cfg.grid_w * cfg.grid_h)


def flat_belief(cfg):
    return np.full((cfg.grid_w, cfg.grid_h), prior(cfg))


def make_car_state(cfg, victims, est=(5.5, 5.5), error=(0.0, 0.0), belief=None, t=0):
    """An imagined car at estimated position `est`, really at est - error."""
    victims = np.array(victims, dtype=int).reshape(-1, 2)
    error = np.asarray(error, dtype=float)
    return CarState(victims=victims, rescued=np.zeros(len(victims), dtype=bool),
                    true_pos=np.asarray(est, dtype=float) - error, pose_error=error.copy(),
                    belief=flat_belief(cfg) if belief is None else belief, t=t)
