"""Compare models from two (or more) saved runs, world by world.

    python3 -m voa.benchmark.compare voa/results/exp_a/20261203-101500 voa/results/exp_b/20261203-110000
    python3 -m voa.benchmark.compare <run> <run> --baseline exp_a:never

Models are named "<experiment name>:<model>". The runs must have played the SAME worlds (level, size, seeds,
victims) in the SAME true world (truth); otherwise the comparison isn't paired and it refuses.
Different budgets are allowed (they're part of the model) but are pointed out.
"""

import argparse
import json
import os
import sys

import yaml

from .results import summary


def load_run(path):
    with open(os.path.join(path, "experiment.yaml")) as f:
        exp = yaml.safe_load(f)
    with open(os.path.join(path, "episodes.json")) as f:
        records = json.load(f)
    return exp, records


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders (voa/results/<name>/<date-time>)")
    ap.add_argument("--baseline", help='e.g. "exp_a:never" (default: the first run\'s baseline)')
    a = ap.parse_args(argv)
    runs = [load_run(p) for p in a.runs]

    def worlds(records):
        return sorted({(r["level"], r["tiles"], r.get("drone_far", False), r["world"], r["n_victims"]) for r in records})

    first = runs[0]
    records, models = [], []
    for path, (exp, recs) in zip(a.runs, runs):
        if worlds(recs) != worlds(first[1]):
            sys.exit(f"{path} played other worlds than {a.runs[0]}: not a paired comparison")
        if (exp.get("truth") or {}) != (first[0].get("truth") or {}):
            sys.exit(f"{path} has another true world (truth) than {a.runs[0]}: not comparable")
        if exp.get("budget", "fast") != first[0].get("budget", "fast"):
            print(f"Note: {path} ran with budget '{exp.get('budget')}', the first run with '{first[0].get('budget')}'")
        for r in recs:
            records.append({**r, "model": f"{exp['name']}:{r['model']}"})
        for m in exp["models"]:
            if f"{exp['name']}:{m}" not in models:
                models.append(f"{exp['name']}:{m}")
    base = a.baseline or f"{first[0]['name']}:{first[0].get('baseline') or next(iter(first[0]['models']))}"
    if base not in models:
        sys.exit(f"Unknown baseline '{base}'. Models: {', '.join(models)}")
    print(summary(records, models, base))


if __name__ == "__main__":
    main()
