#!/usr/bin/env python3
"""Draw Gazebo episodes (the logs run_fleet.py saves), side by side: the map with the paths, the car's position error,
helps and rescues.

    python3 -m voa.gazebo_picture                                       # the latest episode
    python3 -m voa.gazebo_picture "Rule 0.5=voa/logs/episode_A.json" "VOA=voa/logs/episode_B.json" --out picture.png"""

import argparse
import glob
import json
import os

import numpy as np

from voa import make_world as mw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELPS = {"HELP_LOC": ("o", "tab:purple", "help: location"), "SHARE_DATA": ("s", "tab:green", "help: victims' places"),
         "HELP_BOTH": ("D", "tab:red", "help: both")}


def draw(episodes, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    n = len(episodes)
    fig, axes = plt.subplots(2, n, figsize=(6 * n, 8.4), gridspec_kw={"height_ratios": (3.4, 1)}, squeeze=False)
    errors = []
    for k, (title, log) in enumerate(episodes):
        ax, tl = axes[0, k], axes[1, k]
        p = np.array([[np.nan if v is None else v for v in row] for row in log["path"]], dtype=float)
        t, car, est, drone = p[:, 0], p[:, 1:3], p[:, 3:5], p[:, 5:7]
        L = log["layout"]
        w = mw.generate_world(L["level"], L["seed"], len(log["victims"]), L["tiles"], L["drone_far"])
        cells = lambda x, y: ((x - mw.X0) / mw.CELL, (y - mw.Y0) / mw.CELL)
        for b in w.boxes:
            color, alpha = {"wall": ("0.3", 1), "push": ("peru", 0.9), "roof": ("tab:purple", 0.18)}[b.kind]
            ax.add_patch(Rectangle(cells(b.x - b.sx / 2, b.y - b.sy / 2), b.sx / mw.CELL, b.sy / mw.CELL, color=color, alpha=alpha, lw=0))
        for kind, x, y in w.clutter:
            ax.add_patch(Circle(cells(x, y), (mw.BARREL_R if kind == "barrel" else mw.CONE_R) / mw.CELL, color="0.55"))
        ax.plot(*drone.T, color="tab:orange", lw=0.9, alpha=0.65, label="drone")
        ax.plot(*est.T, color="skyblue", lw=1.2, ls="--", label="where the car thinks it is")
        ax.plot(*car.T, color="tab:blue", lw=2.4, label="car (true)")
        ax.plot(*car[0], "^", color="tab:blue", mec="k", ms=10)
        ax.plot(*drone[0], "^", color="tab:orange", mec="k", ms=10)
        rescued = {(int(i), int(j)): at for i, j, at in log["rescued"]}
        for v in map(tuple, log["victims"]):
            ok = v in rescued
            ax.plot(v[0] + .5, v[1] + .5, "X", color="tab:green" if ok else "tab:red", mec="k", ms=13, zorder=6)
            right = v[0] > 0.8 * w.grid_w
            ax.annotate(f"t={rescued[v]:.0f}" if ok else "missed", (v[0] + .5, v[1] + .5), (-10 if right else 10, 4), textcoords="offset points",
                        ha="right" if right else "left", color="darkgreen" if ok else "tab:red", weight="bold", zorder=7,
                        bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
        err = np.linalg.norm(est - car, axis=1)
        errors.append(np.nanmax(err))
        tl.plot(t, err, color="tab:blue")
        for h in log["helps"]:
            m, c, _ = HELPS[h["kind"]]
            i = int(np.argmin(abs(t - h["tick"])))
            ax.plot(*car[i], m, color=c, mec="k", ms=9, zorder=5)
            tl.axvline(h["tick"], color=c, lw=1.6)
        for at in rescued.values():
            tl.plot(at, 1.0, "v", color="tab:green", mec="k", ms=8, transform=tl.get_xaxis_transform(), clip_on=False)
        ax.set(xlim=(-.2, w.grid_w + .2), ylim=(-.2, w.grid_h + .2), aspect="equal", xticks=[], yticks=[])
        ax.set_title(f"{title}\nJ = {log['J']:.0f}   rescued {len(rescued)}/{len(log['victims'])}   helps {len(log['helps'])}", fontsize=13)
        tl.set(xlim=(0, max(200, t[-1])), xlabel="tick (2 s)", ylabel="car error (cells)" if k == 0 else "")
    for tl in axes[1]:
        tl.set_ylim(0, max(errors) * 1.08)
    h, lab = axes[0, 0].get_legend_handles_labels()
    for m, c, name in HELPS.values():
        h.append(plt.Line2D([], [], marker=m, color=c, mec="k", ls=""))
        lab.append(name)
    fig.legend(h, lab, loc="lower center", ncol=6 if n > 1 else 3, frameon=False)
    fig.tight_layout(rect=(0, .05 if n > 1 else .08, 1, 1))
    fig.savefig(out, dpi=110)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episodes", nargs="*", help="log.json or title=log.json")
    ap.add_argument("--out")
    a = ap.parse_args()
    names = a.episodes or sorted(glob.glob(os.path.join(ROOT, "voa", "logs", "episode_*.json")))[-1:]
    if not names:
        raise SystemExit("No Gazebo episodes yet: run python3 run_fleet.py")
    eps = []
    for s in names:
        title, _, path = s.rpartition("=")
        with open(path) as f:
            eps.append((title or os.path.basename(path)[:-5], json.load(f)))
    print(draw(eps, a.out or names[-1].rpartition("=")[2][:-5] + ".png"))


if __name__ == "__main__":
    main()
