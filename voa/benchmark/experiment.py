"""Experiment files: what to run, written down explicitly (YAML). See voa/experiments/example.yaml.

    name: obstacles_first_look          # results go to voa/results/<name>/<date-time>/
    description: free text
    worlds:
      level: 3                          # 0 = open, 1-3 = make_world.py levels      (a list = one table per value)
      tiles: 1                          # k = k x k maps of 10 x 10 m = 20k x 20k cells, k = 1..6      (list ok)
      drone_far: false                  # true = the drone starts in the far corner map              (list ok)
      seeds: 20                         # how many worlds
      first_seed: 0
      victims: 5
      ticks: 200                        # episode length per map side: t_max = ticks x tiles (default 200)
    truth:                              # the REAL world, if it differs from what the models assume
      sigma_odo: 0.1
    budget: fast                        # tiny | fast | full  (thinking budgets, see worlds.BUDGETS)
    baseline: never                     # ΔJ is measured against this model
    config:                             # changes for ALL models: exact Config field names (voa/config.py)
      t_max: 200
    models:                             # name: {policy: never | threshold | voa, <Config field>: value, ...}
      never:     {policy: never}
      voa_k50:   {policy: voa, voa_sample_amount: 50}

Every name is checked: a misspelled one is an error that suggests the closest valid name.
"""

import dataclasses
import difflib
import itertools
from typing import List

import yaml

from ..config import Config
from .policies import POLICIES
from .worlds import BUDGETS, MAX_TILES

TOP_KEYS = {"name", "description", "worlds", "truth", "budget", "baseline", "config", "models"}
WORLD_KEYS = {"level", "tiles", "drone_far", "seeds", "first_seed", "victims", "ticks"}
DEFAULT_TICKS = 200                                   # episode length per map side (worlds.make_config's default)
TRUTH_KEYS = {"sigma_odo"}
CONFIG_FIELDS = {f.name for f in dataclasses.fields(Config)}
NOT_SETTABLE = {"grid_w", "grid_h", "n_victims"}      # these come from `worlds`


class ExperimentError(ValueError):
    pass


def _check(keys, allowed, where):
    for k in keys:
        if k not in allowed:
            close = difflib.get_close_matches(str(k), sorted(allowed), n=3)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise ExperimentError(f"Unknown name '{k}' in {where}.{hint}\n  Valid names: {', '.join(sorted(allowed))}")


def _as_list(v):
    return list(v) if isinstance(v, (list, tuple)) else [v]


def load(path: str) -> dict:
    """Read, fill in defaults and check an experiment file."""
    with open(path) as f:
        exp = yaml.safe_load(f)
    if not isinstance(exp, dict):
        raise ExperimentError(f"{path} is not an experiment file (see voa/experiments/example.yaml)")
    validate(exp)
    return exp


def validate(exp: dict):
    """Fill in defaults, check every name and value. Raises ExperimentError."""
    _check(exp, TOP_KEYS, "the experiment file")
    for k in ("name", "worlds", "models"):
        if not exp.get(k):
            raise ExperimentError(f"'{k}' is missing")
    exp.setdefault("description", "")
    exp.setdefault("budget", "fast")
    for k in ("truth", "config"):
        exp[k] = exp.get(k) or {}
    w = exp["worlds"]
    _check(w, WORLD_KEYS, "worlds")
    _check(exp["truth"], TRUTH_KEYS, "truth")
    if exp["budget"] not in BUDGETS:
        raise ExperimentError(f"Unknown budget '{exp['budget']}'. Valid: {', '.join(BUDGETS)}")
    for lv in _as_list(w.get("level", 3)):
        if lv not in (0, 1, 2, 3):
            raise ExperimentError(f"worlds.level must be 0-3, got {lv}")
    for t in _as_list(w.get("tiles", 1)):
        if not isinstance(t, int) or not 1 <= t <= MAX_TILES:
            raise ExperimentError(f"worlds.tiles must be 1-{MAX_TILES}, got {t}")
    for f in _as_list(w.get("drone_far", False)):
        if not isinstance(f, bool):
            raise ExperimentError(f"worlds.drone_far must be true or false, got {f}")
    for k in ("seeds", "victims", "ticks"):
        if k in w and (not isinstance(w[k], int) or w[k] < 1):
            raise ExperimentError(f"worlds.{k} must be a whole number >= 1, got {w[k]}")
    _check_config(exp["config"], "config")
    for name, m in exp["models"].items():
        if not isinstance(m, dict) or m.get("policy") not in POLICIES:
            raise ExperimentError(f"model '{name}' needs a policy: {', '.join(POLICIES)}")
        _check_config({k: v for k, v in m.items() if k != "policy"}, f"model '{name}'")
    exp.setdefault("baseline", next(iter(exp["models"])))
    if exp["baseline"] not in exp["models"]:
        raise ExperimentError(f"baseline '{exp['baseline']}' is not one of the models: {', '.join(exp['models'])}")


def _check_config(fields: dict, where: str):
    _check(fields, CONFIG_FIELDS - NOT_SETTABLE, where)
    try:
        Config(**fields)
    except ValueError as e:
        raise ExperimentError(f"{where}: {e}") from e


def world_groups(exp: dict):
    """[(level, tiles, drone_far), ...]: one table per combination."""
    w = exp["worlds"]
    return list(itertools.product(_as_list(w.get("level", 3)), _as_list(w.get("tiles", 1)),
                                  _as_list(w.get("drone_far", False))))


def seeds(exp: dict, quick: bool = False) -> List[int]:
    w = exp["worlds"]
    n = int(w.get("seeds", 20))
    return [int(w.get("first_seed", 0)) + k for k in range(min(n, 2) if quick else n)]


def tasks(exp: dict, quick: bool = False) -> List[dict]:
    """One task (= one episode) per world group x seed x model."""
    out = []
    w = exp["worlds"]
    for (level, tiles, far), seed, (name, m) in itertools.product(world_groups(exp), seeds(exp, quick),
                                                                  exp["models"].items()):
        overrides = {**exp["config"], **{k: v for k, v in m.items() if k != "policy"}}
        overrides.setdefault("t_max", int(w.get("ticks", DEFAULT_TICKS)) * int(tiles))
        out.append({
            "model": name, "policy": m["policy"], "overrides": overrides,
            "level": int(level), "tiles": int(tiles), "drone_far": bool(far), "seed": seed,
            "victims": int(w.get("victims", 5)), "budget": exp["budget"], "truth_sigma": exp["truth"].get("sigma_odo"),
        })
    return out
