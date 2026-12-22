"""See what happened in ONE world, side by side for several models of a saved run.

HOW TO RUN (from ~/dev_ws):
    # the world where the models differ most, all models of the latest saved run of this experiment:
    python3 -m voa.benchmark.visualize voa/experiments/voa_vs_rule.yaml
    # pick the world and the models:
    python3 -m voa.benchmark.visualize voa/experiments/voa_vs_rule.yaml --world 3 --models never,rule_d0.5,voa
    # a specific saved run (default: the latest non-quick run in voa/results/<experiment name>/):
    python3 -m voa.benchmark.visualize voa/experiments/voa_vs_rule.yaml --run voa/results/voa_vs_rule/<date-time>
    # experiments with several world groups: choose one (default: the first)
    python3 -m voa.benchmark.visualize voa/experiments/big_worlds.yaml --level 3 --tiles 2 --drone-far

Output: <run>/viz/world_<seed>_L<level>_t<tiles>[_far].png  (one column per model)
    top:    the grid. Grey = obstacles, light purple = under a roof. X = victim (green + rescue tick, red = missed).
            Car true path = solid blue, car ESTIMATED path = dashed light blue (the gap is the drift).
            Drone path = orange. Help markers on the car's true position: o LOC, s POI, D BOTH (+ tick).
            Small squares = POI cells the drone sent. Triangles = where the robots started.
    bottom: the timeline. Car position error (cells) over time, help ticks (vertical lines, colored by kind),
            rescue ticks (green triangles), victims still waiting (grey step, right axis).

How: runs save each episode's paths (<run>/traces.json.gz), so the picture is drawn from them in about a second.
With --replay (or no traces file) it re-plays that world for each model with recording on. Episodes are
deterministic, so the replay is the saved episode; it checks J against the saved run and warns if they differ
(e.g. the code changed since). The world itself (obstacles, victims) is always rebuilt from its seed.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import glob
import gzip
import json
import multiprocessing as mp
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from ..drone_task_planner import HELP_BOTH, HELP_LOC, SHARE_DATA  # noqa: E402
from . import experiment as ex  # noqa: E402
from .run import RESULTS_DIR, run_task  # noqa: E402
from .worlds import make_world  # noqa: E402

HELP_STYLE = {HELP_LOC: ("o", "tab:purple", "LOC"), SHARE_DATA: ("s", "tab:green", "POI"), HELP_BOTH: ("D", "tab:red", "BOTH")}


def latest_run(name: str) -> str:
    runs = sorted(d for d in glob.glob(os.path.join(RESULTS_DIR, name, "*")) if not d.endswith("-quick"))
    runs = runs or sorted(glob.glob(os.path.join(RESULTS_DIR, name, "*")))
    if not runs:
        raise FileNotFoundError(f"no saved run in voa/results/{name}/")
    return runs[-1]


def most_different_world(records) -> int:
    """The world where the models' J differ most."""
    by = {}
    for r in records:
        by.setdefault(r["world"], []).append(r["J"])
    return max(sorted(by), key=lambda w: max(by[w]) - min(by[w]))


def load_traces(run_dir: str, group, world: int) -> dict:
    """{model: trace} of one world from the run's traces file ({} if the run has none)."""
    path = os.path.join(run_dir, "traces.json.gz")
    if not os.path.exists(path):
        return {}
    with gzip.open(path, "rt") as f:
        return {t["model"]: t["trace"] for t in json.load(f)
                if (t["level"], t["tiles"], t["drone_far"], t["world"]) == (*group, world)}


def replay(exp: dict, group, world: int, models) -> dict:
    """{model: episode record with a trace}, by playing the episodes again."""
    level, tiles, far = group
    one = {**exp, "worlds": {**exp["worlds"], "level": level, "tiles": tiles, "drone_far": far, "seeds": 1, "first_seed": world}}
    tasks = [t for t in ex.tasks(one) if t["model"] in models]
    with mp.get_context("spawn").Pool(min(len(tasks), max(1, (os.cpu_count() or 2) - 1))) as pool:
        return {r["model"]: r for r in pool.imap_unordered(run_task, tasks)}


# ----------------------------------------------------------------------
def draw_map(ax, spec, size, trace, record, title):
    img = np.ones((size, size, 3))
    for i, j in spec.covered:
        img[j, i] = (0.88, 0.84, 0.95)
    if spec.obstacles is not None:
        img[spec.obstacles.blocked.T] = 0.45
    ax.imshow(img, origin="lower", extent=(0, size, 0, size), interpolation="nearest")
    line = lambda key: np.array(trace[key]).T
    ax.plot(*line("drone"), color="tab:orange", lw=0.9, alpha=0.7)
    ax.plot(*line("car_est"), color="lightskyblue", lw=1.1, ls="--")
    ax.plot(*line("car_true"), color="tab:blue", lw=1.8)
    small = 6 if size > 20 else 8
    for _, i, j in trace["pois"]:
        ax.plot(i + 0.5, j + 0.5, "s", ms=3, mfc="none", mec="tab:green", alpha=0.7)
    rescued = {(i, j): t for t, i, j in trace["rescues"]}
    for i, j in spec.victims:
        t = rescued.get((int(i), int(j)))
        color, text = ("tab:green", f"t{t}") if t is not None else ("tab:red", "missed")
        ax.plot(i + 0.5, j + 0.5, "X", ms=small + 4, color=color, mec="k", mew=0.8, zorder=5)
        ax.annotate(text, (i + 0.5, j + 0.5), xytext=(4, 5), textcoords="offset points", color=color, fontsize=7, weight="bold", zorder=6)
    for t, kind, x, y in trace["helps"]:
        m, c, _ = HELP_STYLE[kind]
        ax.plot(x, y, m, ms=small, color=c, mec="k", mew=0.7, zorder=5)
        ax.annotate(str(t), (x, y), xytext=(3, -8), textcoords="offset points", color=c, fontsize=6, zorder=6)
    ax.plot(*trace["car_true"][0], "^", ms=small, color="tab:blue", mec="k", zorder=5)
    ax.plot(*trace["drone"][0], "^", ms=small, color="tab:orange", mec="k", zorder=5)
    ax.set(xlim=(0, size), ylim=(0, size), xticks=[], yticks=[])
    ax.set_title(f"{title}\nJ = {record['J']:.0f}   rescued {record['rescued']}/{record['n_victims']}   helps {record['helps']} "
                 f"(L{record['helps_loc']}/P{record['helps_poi']}/B{record['helps_both']})", fontsize=9)


def draw_timeline(ax, trace, n_victims, t_max, max_err, right_label):
    err = trace["car_err"]
    for t, kind, _, _ in trace["helps"]:
        ax.axvline(t, color=HELP_STYLE[kind][1], lw=1, alpha=0.8)
    ax.plot(range(len(err)), err, color="tab:blue", lw=1.3)
    ax.plot([r[0] for r in trace["rescues"]], [max_err] * len(trace["rescues"]), "v", color="tab:green", mec="k", mew=0.6, clip_on=False)
    ax.set(xlim=(0, t_max), ylim=(0, max_err), xlabel="tick")
    ax2 = ax.twinx()
    ticks = [0] + [r[0] for r in trace["rescues"]] + [len(err) - 1]
    left = [n_victims - k for k in range(len(trace["rescues"]) + 1)]
    ax2.step(ticks, left + left[-1:], where="post", color="0.6", lw=1.1)
    ax2.set_ylim(0, n_victims + 0.2)
    ax2.tick_params(colors="0.5")
    if right_label:
        ax2.set_ylabel("victims waiting", color="0.5")


def draw(exp, run_dir, group, world, models, traces, records, path):
    level, tiles, far = group
    spec = make_world(level, tiles, world, int(exp["worlds"].get("victims", 5)), far)
    size, n = 20 * tiles, len(models)
    fig, axes = plt.subplots(2, n, figsize=(3.9 * n + 0.6, 5.9), gridspec_kw={"height_ratios": (3, 1.25)}, squeeze=False)
    t_max = max(len(traces[m]["car_err"]) for m in models) - 1
    max_err = 1.05 * max(0.5, max(max(traces[m]["car_err"]) for m in models))
    for k, m in enumerate(models):
        draw_map(axes[0, k], spec, size, traces[m], records[m], m)
        draw_timeline(axes[1, k], traces[m], len(spec.victims), t_max, max_err, k == n - 1)
    axes[1, 0].set_ylabel("car error (cells)")
    fig.suptitle(f"{exp['name']}: world {world}, level {level}, {size}x{size} cells{', drone far' if far else ''}   "
                 f"({os.path.basename(run_dir)})", fontsize=11)
    h = [Line2D([], [], color="tab:blue", label="car true"), Line2D([], [], color="lightskyblue", ls="--", label="car estimate"),
         Line2D([], [], color="tab:orange", label="drone"),
         Line2D([], [], color="tab:green", marker="X", ls="", mec="k", label="rescued (tick)"),
         Line2D([], [], color="tab:red", marker="X", ls="", mec="k", label="missed")]
    h += [Line2D([], [], color=c, marker=m, ls="", mec="k", label=f"help {t}") for m, c, t in HELP_STYLE.values()]
    fig.legend(handles=h, loc="lower center", ncol=min(len(h), 4 * n), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.04 if n > 1 else 0.08, 1, 0.97))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def picture(run_dir: str, world=None, models=None, group=None, force_replay=False, log=print) -> str:
    """Draw one world of a saved run (also used by the GUI). Returns the picture's path."""
    exp = ex.load(os.path.join(run_dir, "experiment.yaml"))
    with open(os.path.join(run_dir, "episodes.json")) as f:
        records = json.load(f)
    group = group or ex.world_groups(exp)[0]
    records = [r for r in records if (r["level"], r["tiles"], r["drone_far"]) == tuple(group)]
    if not records:
        raise ValueError(f"the run has no worlds with level, tiles, drone far = {tuple(group)}")
    models = list(models or exp["models"])
    for m in models:
        if m not in exp["models"]:
            raise ValueError(f"unknown model '{m}'. Models: {', '.join(exp['models'])}")
    if world is None:
        world = most_different_world([r for r in records if r["model"] in models])
    recs = {r["model"]: r for r in records if r["world"] == world}
    if not recs:
        raise ValueError(f"world {world} is not in this run")
    traces = {} if force_replay else load_traces(run_dir, group, world)
    missing = [m for m in models if m not in traces]
    if missing:
        log(f"Re-playing world {world} for {', '.join(missing)} ...")
        for m, r in replay(exp, group, world, missing).items():
            if r["J"] != recs[m]["J"]:
                log(f"WARNING: {m}: the replay gave J = {r['J']:.0f}, the saved run {recs[m]['J']:.0f} (did the code change since?)")
            traces[m], recs[m] = r["trace"], r
    level, tiles, far = group
    path = os.path.join(run_dir, "viz", f"world_{world}_L{level}_t{tiles}{'_far' if far else ''}.png")
    draw(exp, run_dir, group, world, models, traces, recs, path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", help="the experiment file of the saved run")
    ap.add_argument("--run", help="saved run folder (default: the latest non-quick one)")
    ap.add_argument("--world", type=int, help="world seed (default: where the models' J differ most)")
    ap.add_argument("--models", help="comma separated (default: all models of the experiment)")
    ap.add_argument("--level", type=int)
    ap.add_argument("--tiles", type=int)
    ap.add_argument("--drone-far", action="store_true")
    ap.add_argument("--replay", action="store_true", help="play the episodes again even if their paths were saved")
    a = ap.parse_args(argv)
    try:
        run_dir = a.run or latest_run(ex.load(a.experiment)["name"])
        groups = ex.world_groups(ex.load(os.path.join(run_dir, "experiment.yaml")))
        match = [g for g in groups if a.level in (None, g[0]) and a.tiles in (None, g[1]) and (g[2] or not a.drone_far)]
        if not match:
            sys.exit(f"No such world group in this run. It has (level, tiles, drone far): {groups}")
        print(picture(run_dir, a.world, a.models.split(",") if a.models else None, match[0], a.replay))
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
