"""The tables of a run.

ΔJ is paired: the same worlds, model minus reference, averaged.
± is the standard error of the per-world difference. Negative ΔJ = victims waited less = better.
better/same/worse (the proposal's rule): more victims rescued, or, with equal rescues, a lower J.
"""

import math
from collections import defaultdict

import numpy as np

COLUMNS = ["model", "policy", "level", "tiles", "drone_far", "world", "J", "rescued", "n_victims", "t_end", "helps",
           "helps_loc", "helps_poi", "helps_both", "max_car_error", "car_decisions", "drone_decisions", "drone_ms", "wall_s"]


def paired(a: dict, b: dict):
    """{world: record} of two models -> (mean ΔJ = a - b, its standard error, a better, same, a worse)."""
    ws = sorted(set(a) & set(b))
    d = np.array([a[w]["J"] - b[w]["J"] for w in ws])
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    # rank by (rescued, -J)
    keys = [((a[w]["rescued"], -a[w]["J"]), (b[w]["rescued"], -b[w]["J"])) for w in ws]
    return float(d.mean()), float(se), sum(x > y for x, y in keys), sum(x == y for x, y in keys), sum(x < y for x, y in keys)


def summary(records, models, baseline: str) -> str:
    """One table per world group (level, size, drone near / far)."""
    groups = defaultdict(lambda: defaultdict(dict))
    for r in records:
        groups[(r["level"], r["tiles"], bool(r.get("drone_far", False)))][r["model"]][r["world"]] = r
    out = []
    for (level, tiles, far) in sorted(groups):
        g = groups[(level, tiles, far)]
        ms = [m for m in models if m in g]
        n = len(next(iter(g.values())))
        start = "drone starts far from the car" if far else "drone starts next to the car"
        out.append(f"\nLevel {level}, {20 * tiles}x{20 * tiles} cells ({tiles}x{tiles} maps), {start}, {n} worlds")
        out.append(f"  {'model':18s} {'mean J':>7s} {'ΔJ vs ' + baseline:>22s}  better/same/worse  rescued  helps/ep"
                   f"  LOC/POI/BOTH  ms/decision  s/episode")
        for m in ms:
            rs = list(g[m].values())
            mean = lambda k: float(np.mean([r.get(k, float("nan")) for r in rs]))
            delta, wins = "—", ""
            if m != baseline and baseline in g:
                p = paired(g[m], g[baseline])
                delta, wins = f"{p[0]:+8.1f} ± {p[1]:6.1f}", f"{p[2]}/{p[3]}/{p[4]}"
            kinds = "/".join(str(sum(r[k] for r in rs)) for k in ("helps_loc", "helps_poi", "helps_both"))
            out.append(f"  {m:18s} {mean('J'):7.1f} {delta:>22s}  {wins:>17s}  {mean('rescued'):7.2f}  {mean('helps'):8.1f}"
                       f"  {kinds:>12s}  {mean('drone_ms'):11.0f}  {mean('wall_s'):9.1f}")
        if len(ms) > 2:
            out.append("  model vs model (ΔJ = first - second; better/same/worse for the first):")
            rest = [m for m in ms if m != baseline]
            for k, a in enumerate(rest):
                for b in rest[k + 1:]:
                    p = paired(g[a], g[b])
                    out.append(f"    {a + ' vs ' + b:34s} {p[0]:+8.1f} ± {p[1]:6.1f}   {p[2]}/{p[3]}/{p[4]}")
    return "\n".join(out) + "\n"
