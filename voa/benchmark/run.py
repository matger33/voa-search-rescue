"""Run an experiment file and save the results.

    python3 -m voa.benchmark.run voa/experiments/my_test.yaml --quick   # 2 worlds only: check the file works
    python3 -m voa.benchmark.run voa/experiments/my_test.yaml           # the full run, on all cores but one

Saved in voa/results/<name>/<date-time>[-quick]/:
    experiment.yaml   the exact settings          summary.txt      the tables
    episodes.json     one record per episode      episodes.csv     the same, for a spreadsheet
    traces.json.gz    every episode's paths (for voa/benchmark/visualize.py)
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one thread per worker process: the processes are the parallelism

import argparse
import csv
import datetime
import gzip
import json
import multiprocessing as mp
import shutil
import time
import warnings

from . import experiment as ex
from .episode import run_episode
from .results import COLUMNS, summary
from .truth_sim import TruthParams
from .worlds import make_config, make_world

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def run_task(task: dict) -> dict:
    """One episode. Same task -> same result (budgets are in simulations, all dice are seeded)."""
    warnings.filterwarnings("ignore")
    cfg = make_config(task["tiles"], task["budget"], task["victims"], **task["overrides"])
    spec = make_world(task["level"], task["tiles"], task["seed"], task["victims"], task.get("drone_far", False))
    # record=True only watches (same J, same decisions, same time): it keeps the paths for visualize.py
    r = run_episode(cfg, spec, task["policy"], truth=TruthParams(sigma_odo=task["truth_sigma"]), record=True)
    r["model"] = task["model"]
    return r


TRACE_KEY = ("level", "tiles", "drone_far", "world", "model")       # which episode a saved trace belongs to


def _round(v, nd=3):
    """Positions to 1/1000 cell: plenty for a plot, and the file is half the size."""
    if isinstance(v, float):
        return round(v, nd)
    if isinstance(v, list):
        return [_round(x, nd) for x in v]
    return v


def save_traces(results, path: str):
    traces = [{**{k: r[k] for k in TRACE_KEY}, "trace": {k: _round(v) for k, v in r["trace"].items()}}
              for r in results if "trace" in r]
    with gzip.open(path, "wt") as f:
        json.dump(traces, f, separators=(",", ":"))


def run_all(tasks, jobs: int, progress: bool = True):
    """jobs = 1: one after the other in this process. jobs > 1: that many worker processes."""
    results, start = [], time.time()

    def report(r):
        results.append(r)
        if progress:
            print(f"  [{len(results):3d}/{len(tasks)}] L{r['level']} {r['grid']}x{r['grid']}"
                  f"{' far' if r['drone_far'] else ''} world {r['world']:3d} "
                  f"{r['model']:16s} J = {r['J']:6.0f}  rescued {r['rescued']}/{r['n_victims']}  "
                  f"helps {r['helps']:2d}  ({r['wall_s']:.0f} s)   elapsed {time.time() - start:.0f} s", flush=True)

    if jobs <= 1:
        for t in tasks:
            report(run_task(t))
    else:
        with mp.get_context("fork").Pool(jobs) as pool:
            for r in pool.imap_unordered(run_task, tasks):
                report(r)
    return results, time.time() - start


def save(results, exp: dict, exp_path: str, out_dir: str, wall_s: float, jobs: int) -> str:
    """Write everything into out_dir. Returns the summary text."""
    os.makedirs(out_dir, exist_ok=True)
    results = sorted(results, key=lambda r: (r["level"], r["tiles"], r["drone_far"], r["world"], r["model"]))
    shutil.copy(exp_path, os.path.join(out_dir, "experiment.yaml"))
    save_traces(results, os.path.join(out_dir, "traces.json.gz"))
    records = [{k: v for k, v in r.items() if k != "trace"} for r in results]
    with open(os.path.join(out_dir, "episodes.json"), "w") as f:
        json.dump(records, f, indent=1)
    with open(os.path.join(out_dir, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    text = summary(records, list(exp["models"]), exp["baseline"])
    text += f"\nTotal {wall_s:.0f} s wall, {sum(r['wall_s'] for r in records):.0f} s of episode time ({jobs} job(s))\n"
    with open(os.path.join(out_dir, "summary.txt"), "w") as f:
        f.write(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment")
    ap.add_argument("--quick", action="store_true", help="2 worlds per group only")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    exp = ex.load(a.experiment)
    tasks = ex.tasks(exp, a.quick)
    print(f"{exp['name']}: {len(tasks)} episodes, {a.jobs} job(s)", flush=True)
    results, wall = run_all(tasks, a.jobs)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + ("-quick" if a.quick else "")
    out_dir = os.path.join(RESULTS_DIR, exp["name"], stamp)
    print(save(results, exp, a.experiment, out_dir, wall, a.jobs))
    print(f"Saved to {os.path.relpath(out_dir)}", flush=True)


if __name__ == "__main__":
    main()
