"""Is VOA's sampler calibrated? In real episodes, how often do its worlds say "a victim is here", and how often is one?

    python3 -m voa.benchmark.calibration voa/experiments/sampler_ab.yaml [--seeds 8]

Plays the experiment's "voa" models' worlds with the first voa model, and at every drone decision asks EACH model's
sampler for worlds. For the cells of sent POIs that nobody rescued yet it compares:
    predicted  = the fraction of sampled worlds with a victim in the cell
    actual     = 1 if a victim is really waiting there, else 0
A calibrated sampler has predicted = actual on average. brier = mean (predicted - actual)^2, lower is better.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import multiprocessing as mp

import numpy as np

from ..voa_core import VOA_Core
from . import episode, experiment as ex
from .worlds import make_config, make_world

SAMPLES = 200


def one_world(job):
    """[(model, predicted, actual), ...] of one episode."""
    tasks = job
    t0 = tasks[0]
    cfgs = {t["model"]: make_config(t["tiles"], t["budget"], t["victims"], **{**t["overrides"], "voa_sample_amount": SAMPLES})
            for t in tasks}
    rng, out = np.random.default_rng(t0["seed"]), []
    decide = episode.DroneLite.maybe_decide

    def spy(self, world, bc):
        before = self.n_decisions
        decide(self, world, bc)
        if self.n_decisions == before or not self.sent_pois or world.rescued.all():
            return
        view = self.view(world, bc)
        cells = [c for c in view.sent_pois if c not in set(map(tuple, view.rescued_cells))]
        for name, cfg in cfgs.items():
            count = np.zeros((cfg.grid_w, cfg.grid_h))
            for w in VOA_Core.voa_sampler(view, cfg, rng):
                count[w.victims[:, 0], w.victims[:, 1]] += 1
            out.extend((name, count[c] / SAMPLES, float(world.victim_grid[c])) for c in cells)

    episode.DroneLite.maybe_decide = spy
    try:
        cfg = make_config(t0["tiles"], t0["budget"], t0["victims"], **t0["overrides"])
        episode.run_episode(cfg, make_world(t0["level"], t0["tiles"], t0["seed"], t0["victims"], t0["drone_far"]), "voa")
    finally:
        episode.DroneLite.maybe_decide = decide
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment")
    ap.add_argument("--seeds", type=int, default=8)
    a = ap.parse_args(argv)
    tasks = [t for t in ex.tasks(ex.load(a.experiment)) if t["policy"] == "voa"]
    jobs = {}
    for t in tasks:
        jobs.setdefault((t["level"], t["tiles"], t["drone_far"], t["seed"]), []).append(t)
    jobs = [j for (_, _, _, s), j in sorted(jobs.items()) if s < min(k[3] for k in jobs) + a.seeds]
    with mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        rows = [r for out in pool.imap_unordered(one_world, jobs) for r in out]
    print(f"{'model':18s} {'POI checks':>10s} {'predicted':>10s} {'actual':>8s} {'brier':>8s}")
    for m in dict.fromkeys(t["model"] for t in tasks):
        p = np.array([(q, y) for name, q, y in rows if name == m]).reshape(-1, 2)
        if len(p):
            print(f"{m:18s} {len(p):10d} {p[:, 0].mean():10.3f} {p[:, 1].mean():8.3f} {((p[:, 0] - p[:, 1]) ** 2).mean():8.3f}")


if __name__ == "__main__":
    main()
