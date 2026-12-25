#!/usr/bin/env python3
"""The benchmark's desktop window: create and run a test, look at past tests.

    cd ~/dev_ws && python3 -m voa.gui        (or double-click "VOA benchmark" on the desktop)

It only edits experiment files, starts voa.benchmark.run (or run_fleet.py for a live Gazebo run) and shows the results: everything it does can also be done
from the terminal (voa/benchmark/Run_Tests&Visualize.md)."""

import ast
import copy
import dataclasses
import json
import os
import queue
import random
import re
import signal
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml  # noqa: E402

from voa.benchmark import experiment as ex  # noqa: E402
from voa.benchmark.policies import POLICIES  # noqa: E402
from voa.benchmark.worlds import BUDGETS  # noqa: E402
from voa.config import Config  # noqa: E402

EXPERIMENTS = os.path.join(ROOT, "voa", "experiments")
RESULTS = os.path.join(ROOT, "voa", "results")
SHARED = "⚙ All models (shared config)"
NEW_TEST = "(new test)"
GAZEBO_FIXED = {"origin_x", "origin_y", "cell_size"}         # Gazebo's worlds are built with the defaults
EPISODE_S = {"never": 21, "threshold": 21, "voa": 42}       # one 1 x 1 episode, fast budget, 7 at a time


# ====================================================================== logic (no window; tested in tests/test_gui.py)
def new_test() -> dict:
    return {"name": "my_test", "description": "", "budget": "fast", "baseline": "never", "truth": {}, "config": {},
            "worlds": {"level": 3, "tiles": 1, "drone_far": False, "seeds": 40, "first_seed": 0, "victims": 5},
            "models": {"never": {"policy": "never"}, "rule_d0.5": {"policy": "threshold", "help_d0": 0.5, "help_n0": 2},
                       "voa": {"policy": "voa"}}}


def config_docs() -> dict:
    """{field: (section, explanation)} read from the comments in config.py."""
    out, section, above = {}, "", []
    path = os.path.join(ROOT, "voa", "config.py")
    lines = open(path, encoding="utf-8").read().splitlines()
    start = lines.index("class Config:")
    last = None
    for line in lines[start + 1:]:
        s = line.strip()
        if s.startswith("def "):
            break
        if m := re.match(r"# --- (.*?) ---", s):
            section, above, last = m[1], [], None
        elif m := re.match(r"    (\w+): [^=]+ = [^#]*(?:# (.*))?$", line):
            out[m[1]] = (section, " ".join(above + ([m[2]] if m[2] else [])))
            above, last = [], m[1]
        elif s.startswith("#"):
            if line.startswith("     ") and last:                    # an indented comment continues the field above
                out[last] = (out[last][0], out[last][1] + " " + s[1:].strip())
            else:
                above.append(s[1:].strip())
                last = None
        else:
            above, last = [], None
    return {k: v for k, v in out.items() if k in ex.CONFIG_FIELDS - ex.NOT_SETTABLE and not k.endswith("_sensors")}


def used_by(field: str, policy: str) -> bool:
    """Does a model with this policy use the parameter? (the others are shown in grey)"""
    if field.startswith("voa_"):
        return policy == "voa"
    if field in ("help_n0", "help_d0"):
        return policy == "threshold"
    if field in ("r_comm", "car_keep_plan_on_small_help", "car_replan_min_loc_jump", "car_replan_min_poi_rise"):
        return policy != "never"
    return field != "drone_help_policy"                          # the model's policy decides that


def default_of(exp: dict, field: str, model: str):
    """(value a model gets if it doesn't set the field, where it comes from)."""
    if model != SHARED and field in exp["config"]:
        return exp["config"][field], "(shared)"
    if field == "t_max":
        return f"{exp['worlds'].get('ticks', ex.DEFAULT_TICKS)} x tiles", "(episode length)"
    if field in BUDGETS[exp["budget"]]:
        return BUDGETS[exp["budget"]][field], "(budget)"
    v = getattr(Config(), field)
    return getattr(v, "value", v), ""


def parse_value(field: str, text: str):
    """The typed value of a parameter. Raises ValueError with a readable message."""
    text = text.strip()
    default = getattr(Config(), field)
    if text.lower() in ("none", "null", ""):
        if dataclasses.is_dataclass(Config) and "Optional" in str(Config.__dataclass_fields__[field].type):
            return None
        raise ValueError(f"{field} needs a value")
    if isinstance(default, bool):
        if text.lower() in ("true", "yes", "1", "on"):
            return True
        if text.lower() in ("false", "no", "0", "off"):
            return False
        raise ValueError(f"{field} must be true or false")
    if isinstance(default, str):
        return text
    try:
        v = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        raise ValueError(f"{field} must be a number") from None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{field} must be a number")
    if isinstance(default, int) and not isinstance(v, int):
        raise ValueError(f"{field} must be a whole number")
    return v if isinstance(default, int) else float(v)


def clean(exp: dict) -> dict:
    """The experiment as it is saved: no empty extras. Raises ExperimentError if something is wrong."""
    e = copy.deepcopy(exp)
    if not re.fullmatch(r"[\w.-]+", e["name"] or ""):
        raise ex.ExperimentError("The name may only have letters, digits, _ - and . (it becomes a file name)")
    e["worlds"] = {k: v for k, v in e["worlds"].items() if v is not None}
    if e["worlds"].get("ticks") == ex.DEFAULT_TICKS:
        del e["worlds"]["ticks"]
    ex.validate(copy.deepcopy(e))
    return {k: e[k] for k in ("name", "description", "worlds", "truth", "budget", "baseline", "config", "models") if e.get(k) or k in ("description",)}


def to_yaml(exp: dict) -> str:
    return (f"# Made with the test GUI (python3 -m voa.gui). Run it from the terminal with:\n"
            f"#     python3 -m voa.benchmark.run voa/experiments/{exp['name']}.yaml\n\n"
            + yaml.safe_dump(exp, sort_keys=False, default_flow_style=None, width=1000, allow_unicode=True))


def size_and_time(exp: dict, quick=False):
    """(number of episodes, rough seconds)."""
    e = copy.deepcopy(exp)
    ex.validate(e)
    tasks = ex.tasks(e, quick)
    # an episode grows with its length (x tiles) and with the map (x ~2 per extra tile: more cells and routes)
    s = sum(EPISODE_S[t["policy"]] * t["tiles"] * (1 + 1.5 * (t["tiles"] - 1)) * t["overrides"]["t_max"] / (200 * t["tiles"])
            for t in tasks)
    return len(tasks), s / max(1, min(len(tasks), (os.cpu_count() or 2) - 1))


def list_runs():
    """[(experiment, [run, ...newest first])]"""
    if not os.path.isdir(RESULTS):
        return []
    out = []
    for name in sorted(os.listdir(RESULTS)):
        d = os.path.join(RESULTS, name)
        if os.path.isdir(d):
            runs = [r for r in sorted(os.listdir(d), reverse=True) if os.path.exists(os.path.join(d, r, "episodes.json"))]
            if runs:
                out.append((name, runs))
    return out


def worlds_of(records, group, biggest_first=False):
    """[(world, "world 3   never 806   voa 540")] of a world group."""
    by = {}
    for r in records:
        if (r["level"], r["tiles"], r["drone_far"]) == tuple(group):
            by.setdefault(r["world"], {})[r["model"]] = r["J"]
    keys = sorted(by, key=(lambda w: min(by[w].values()) - max(by[w].values())) if biggest_first else None)
    return [(w, f"world {w}   " + "   ".join(f"{m} {j:.0f}" for m, j in by[w].items())) for w in keys]


def live_command(exp: dict, group, world: int, model: str, gazebo=True, rviz=True) -> list:
    """run_fleet.py with the same world and the same settings as the benchmark's episode. Raises ExperimentError."""
    e = copy.deepcopy(exp)
    level, tiles, far = group
    e["worlds"].update(level=level, tiles=tiles, drone_far=far, seeds=1, first_seed=int(world))
    ex.validate(e)
    task = next(t for t in ex.tasks(e) if t["model"] == model)
    cmd = [sys.executable, "-u", os.path.join(ROOT, "run_fleet.py"), "--level", str(level), "--tiles", str(tiles), "--seed", str(world),
           "--n-victims", str(task["victims"]), "--help-policy", task["policy"]]
    cmd += (["--drone-far"] if far else []) + ([] if gazebo else ["--headless"]) + (["--rviz"] if rviz else [])
    if task["truth_sigma"] is not None:
        cmd += ["--truth-sigma", str(task["truth_sigma"])]
    if fixed := GAZEBO_FIXED & set(task["overrides"]):
        raise ex.ExperimentError(f"{', '.join(sorted(fixed))} can't be changed in Gazebo: its worlds are built with the defaults")
    for k, v in {**BUDGETS[task["budget"]], **task["overrides"]}.items():
        cmd += ["--set", f"{k}={json.dumps(v)}"]
    return cmd


def group_name(group) -> str:
    level, tiles, far = group
    return f"level {level}, {tiles}x{tiles} maps{', drone far' if far else ''}"


def human(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


# ====================================================================== the window
def main():
    import tkinter as tk
    from tkinter import messagebox, simpledialog, ttk

    docs = config_docs()

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("VOA benchmark")
            self.geometry("1280x860")
            self.option_add("*Font", "TkDefaultFont 10")
            ttk.Style(self).theme_use("clam")
            self.proc = None
            self.protocol("WM_DELETE_WINDOW", self.quit_app)
            self.show(Home)

        def show(self, screen, *args):
            if not self.stop_run():
                return
            for w in self.winfo_children():
                w.destroy()
            f = screen(self, *args)
            f.pack(fill="both", expand=True)
            self.screen = f

        def stop_run(self) -> bool:
            """Ask, then stop a running test. False = the user wants to keep it."""
            if self.proc is None or self.proc.poll() is not None:
                return True
            if not messagebox.askyesno("Still running", "Stop it? Nothing is saved from a stopped run."):
                return False
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc = None
            return True

        def quit_app(self):
            if self.stop_run():
                self.destroy()

    def header(parent, title):
        f = ttk.Frame(parent)
        ttk.Button(f, text="← Back", command=lambda: parent.master.show(Home)).pack(side="left")
        ttk.Label(f, text=title, font=("TkDefaultFont", 15, "bold")).pack(side="left", padx=12)
        f.pack(fill="x", padx=10, pady=8)
        return f

    class Home(ttk.Frame):
        def __init__(self, app):
            super().__init__(app)
            box = ttk.Frame(self)
            box.place(relx=0.5, rely=0.42, anchor="center")
            ttk.Label(box, text="VOA benchmark", font=("TkDefaultFont", 26, "bold")).pack(pady=(0, 6))
            ttk.Label(box, text="Compare drone help policies on the same simulated worlds").pack(pady=(0, 24))
            ttk.Button(box, text="Create & run a test", width=34, command=lambda: app.show(Create)).pack(ipady=12, pady=6)
            ttk.Button(box, text="View past tests", width=34, command=lambda: app.show(Past)).pack(ipady=12, pady=6)
            ttk.Button(box, text="Watch a live run in Gazebo", width=34, command=lambda: app.show(Live)).pack(ipady=12, pady=6)

    class ParamTable:
        """The table of config.py parameters of one model. Needs self.exp, current() (the model), store() (its settings),
        policy_changed() and form_changed()."""
        hidden = frozenset()

        def build_table(self, p):
            top = ttk.Frame(p)
            top.pack(fill="x")
            ttk.Label(top, text="Policy").pack(side="left")
            self.policy = ttk.Combobox(top, state="readonly", values=list(POLICIES), width=12)
            self.policy.pack(side="left", padx=4)
            self.policy.bind("<<ComboboxSelected>>", self.policy_changed)
            ttk.Label(top, text="Find").pack(side="left", padx=(16, 4))
            self.find, self.only = tk.StringVar(), tk.BooleanVar()
            self.find.trace_add("write", lambda *_: self.show_params())
            ttk.Entry(top, textvariable=self.find, width=20).pack(side="left")
            ttk.Checkbutton(top, text="only changed", variable=self.only, command=self.show_params).pack(side="left", padx=8)
            ttk.Button(top, text="Reset to default", command=self.reset).pack(side="right")
            f = ttk.Frame(p)
            f.pack(fill="both", expand=True, pady=6)
            self.tree = ttk.Treeview(f, columns=("value", "default"), selectmode="browse")
            for c, t, w in (("#0", "Parameter", 300), ("value", "Value", 170), ("default", "Default", 210)):
                self.tree.heading(c, text=t)
                self.tree.column(c, width=w)
            sb = ttk.Scrollbar(f, command=self.tree.yview)
            self.tree.configure(yscrollcommand=sb.set)
            sb.pack(side="right", fill="y")
            self.tree.pack(side="left", fill="both", expand=True)
            self.tree.tag_configure("changed", foreground="#1a56b0", font=("TkDefaultFont", 10, "bold"))
            self.tree.tag_configure("unused", foreground="gray60")
            self.tree.tag_configure("section", font=("TkDefaultFont", 10, "bold"))
            self.tree.bind("<Double-1>", self.edit)
            self.tree.bind("<<TreeviewSelect>>", self.explain)
            self.help = tk.Message(p, width=720, text="", anchor="w", justify="left")
            self.help.pack(fill="x")

        def show_params(self):
            m, st = self.current(), self.store()
            policy = None if m == SHARED else st["policy"]
            self.policy.config(state="disabled" if m == SHARED else "readonly")
            self.policy.set(policy or "")
            self.tree.delete(*self.tree.get_children())
            for f, (section, _) in docs.items():
                if f in self.hidden or self.find.get().lower() not in f.lower() or (self.only.get() and f not in st):
                    continue
                if not self.tree.exists("§" + section):
                    self.tree.insert("", "end", "§" + section, text=section, open=True, tags=("section",))
                d, src = default_of(self.exp, f, m)
                tag = "changed" if f in st else "" if policy is None or used_by(f, policy) else "unused"
                self.tree.insert("§" + section, "end", f, text=f, values=(st.get(f, d), f"{d} {src}"), tags=(tag,))

        def explain(self, _=None):
            s = self.tree.selection()
            self.help.config(text=f"{s[0]}: {docs[s[0]][1]}" if s and s[0] in docs else "")

        def edit(self, event):
            f = self.tree.identify_row(event.y)
            if f not in docs:
                return
            x, y, w, h = self.tree.bbox(f, "value")
            e = ttk.Entry(self.tree)
            e.insert(0, self.tree.set(f, "value"))
            e.select_range(0, "end")
            e.place(x=x, y=y, width=w, height=h)
            e.focus()

            def keep(_):
                try:
                    v = parse_value(f, e.get())
                    Config(**{f: v})
                except ValueError as err:
                    return messagebox.showerror("Not a valid value", str(err))
                self.store()[f] = v
                e.destroy()
                self.after_edit(f)
            e.bind("<Return>", keep)
            e.bind("<Escape>", lambda _: e.destroy())
            e.bind("<FocusOut>", lambda _: e.destroy())
            return "break"

        def after_edit(self, f):
            self.show_params()
            if self.tree.exists(f):
                self.tree.see(f)
                self.tree.selection_set(f)
            self.form_changed()

        def reset(self):
            s = self.tree.selection()
            if s and s[0] in docs:
                self.store().pop(s[0], None)
                self.after_edit(s[0])

    # ------------------------------------------------------------------ create & run
    class Create(ParamTable, ttk.Frame):
        def __init__(self, app, exp=None):
            super().__init__(app)
            self.app, self.exp, self.vars = app, exp or new_test(), {}
            h = header(self, "Create & run a test")
            ttk.Label(h, text="Start from:").pack(side="left", padx=(30, 4))
            self.source = ttk.Combobox(h, state="readonly", width=34,
                                       values=[NEW_TEST] + sorted(f[:-5] for f in os.listdir(EXPERIMENTS) if f.endswith(".yaml")))
            self.source.pack(side="left")
            self.source.bind("<<ComboboxSelected>>", self.load)
            body = ttk.Frame(self)
            body.pack(fill="both", expand=True, padx=10)
            self.left = ttk.Frame(body)
            self.left.pack(side="left", fill="y")
            right = ttk.Frame(body)
            right.pack(side="left", fill="both", expand=True, padx=(12, 0))
            self.build_form()
            self.build_models(right)
            foot = ttk.Frame(self)
            foot.pack(fill="x", padx=10, pady=8)
            ttk.Button(foot, text="▶ Run", command=lambda: self.run(False)).pack(side="right", padx=4)
            ttk.Button(foot, text="Quick check (2 worlds)", command=lambda: self.run(True)).pack(side="right", padx=4)
            ttk.Button(foot, text="Save experiment file only", command=self.save).pack(side="right", padx=4)
            ttk.Button(foot, text="Watch live in Gazebo", command=self.live).pack(side="right", padx=4)
            self.info = ttk.Label(foot, foreground="#1a56b0")
            self.info.pack(side="left")
            self.fill()

        def build_form(self):
            def row(parent, r, label, key, kind="entry", values=()):
                ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", pady=2)
                var = tk.StringVar()
                w = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=20) if kind == "combo" else ttk.Entry(parent, textvariable=var, width=23)
                w.grid(row=r, column=1, sticky="w", pady=2, padx=4)
                var.trace_add("write", lambda *_: self.form_changed())
                self.vars[key] = var
                return w
            t = ttk.LabelFrame(self.left, text="Test", padding=8)
            t.pack(fill="x", pady=4)
            row(t, 0, "Name", "name")
            row(t, 1, "Description", "description")
            row(t, 2, "Budget", "budget", "combo", list(BUDGETS))
            self.base_box = row(t, 3, "Compare against", "baseline", "combo")
            w = ttk.LabelFrame(self.left, text="Worlds", padding=8)
            w.pack(fill="x", pady=4)
            for r, (label, key) in enumerate([("Level (0-3)", "level"), ("Maps per side (1-6)", "tiles"), ("Drone starts far", "drone_far"),
                                              ("How many worlds", "seeds"), ("First world", "first_seed"), ("Victims", "victims"), ("Episode length (ticks)", "ticks")]):
                row(w, r, label, key)
            ttk.Label(w, text="Several values: separate with commas, like 1, 3", foreground="gray40").grid(row=8, column=0, columnspan=2, sticky="w")
            r = ttk.LabelFrame(self.left, text="Real world", padding=8)
            r.pack(fill="x", pady=4)
            row(r, 0, "Car's real drift (σ)", "sigma_odo")
            ttk.Label(r, text="Empty = what the models assume", foreground="gray40").grid(row=1, column=0, columnspan=2, sticky="w")

        def build_models(self, parent):
            m = ttk.LabelFrame(parent, text="Models", padding=8)
            m.pack(fill="x", pady=4)
            self.models = tk.Listbox(m, height=7, exportselection=False)
            self.models.pack(side="left", fill="both", expand=True)
            self.models.bind("<<ListboxSelect>>", lambda _: self.show_params())
            b = ttk.Frame(m)
            b.pack(side="left", padx=8)
            for text, cmd in (("+ Add", self.add), ("Duplicate", self.duplicate), ("Rename", self.rename), ("Remove", self.remove)):
                ttk.Button(b, text=text, command=cmd).pack(fill="x", pady=1)
            p = ttk.LabelFrame(parent, text="Parameters (double-click a value to change it)", padding=8)
            p.pack(fill="both", expand=True, pady=4)
            self.build_table(p)

        # ---- the form <-> self.exp
        def fill(self):
            self.filling = True
            e, w = self.exp, self.exp["worlds"]
            text = lambda v: ", ".join(str(x).lower() if isinstance(x, bool) else str(x) for x in ex._as_list(v))
            for k in ("name", "description", "budget"):
                self.vars[k].set(e.get(k, ""))
            for k, d in (("level", 3), ("tiles", 1), ("drone_far", False), ("seeds", 20), ("first_seed", 0), ("victims", 5), ("ticks", ex.DEFAULT_TICKS)):
                self.vars[k].set(text(w.get(k, d)))
            s = (e.get("truth") or {}).get("sigma_odo")
            self.vars["sigma_odo"].set("" if s is None else s)
            self.filling = False
            self.fill_models(0)

        def fill_models(self, select):
            names = list(self.exp["models"])
            self.models.delete(0, "end")
            for n in names + [SHARED]:
                self.models.insert("end", n if n == SHARED else f"{n}   ({self.exp['models'][n]['policy']})")
            self.models.selection_set(min(select, len(names)))
            self.base_box["values"] = names
            if self.exp.get("baseline") not in names:
                self.exp["baseline"] = names[0]
            self.filling = True
            self.vars["baseline"].set(self.exp["baseline"])
            self.filling = False
            self.show_params()
            self.form_changed()

        def form_changed(self):
            if getattr(self, "filling", True):
                return
            try:
                self.read_form()
                n, s = size_and_time(clean(self.exp))
                self.info.config(text=f"{n} episodes, roughly {human(s)}", foreground="#1a56b0")
            except (ValueError, KeyError) as err:
                self.info.config(text=str(err).splitlines()[0], foreground="#b00020")

        def read_form(self):
            e, get = self.exp, lambda k: self.vars[k].get().strip()
            for k in ("name", "description", "budget", "baseline"):
                e[k] = get(k)

            def values(k, kind):
                out = []
                for p in get(k).split(","):
                    p = p.strip().lower()
                    if kind is bool and p in ("true", "yes", "false", "no"):
                        out.append(p in ("true", "yes"))
                    elif kind is int and re.fullmatch(r"\d+", p):
                        out.append(int(p))
                    else:
                        raise ValueError(f"{k}: '{p}' should be " + ("true or false" if kind is bool else "a whole number"))
                return out if len(out) > 1 else out[0]
            for k in ("level", "tiles", "seeds", "first_seed", "victims", "ticks"):
                e["worlds"][k] = values(k, int)
            e["worlds"]["drone_far"] = values("drone_far", bool)
            s = get("sigma_odo")
            e["truth"] = {"sigma_odo": float(s)} if s else {}

        def load(self, _=None):
            name = self.source.get()
            if name == NEW_TEST:
                self.exp = new_test()
            else:
                try:
                    self.exp = ex.load(os.path.join(EXPERIMENTS, name + ".yaml"))
                except ValueError as err:
                    messagebox.showerror("Can't read the file", str(err))
                    return
            self.fill()

        # ---- models
        def current(self):
            i = (self.models.curselection() or (0,))[0]
            names = list(self.exp["models"])
            return names[i] if i < len(names) else SHARED

        def ask_name(self, title, start):
            name = simpledialog.askstring(title, "Model name:", initialvalue=start, parent=self)
            if name and name in self.exp["models"] and name != start:
                messagebox.showerror(title, f"There is already a model '{name}'")
                return None
            return name

        def add(self):
            if name := self.ask_name("Add a model", "voa_2"):
                if name in self.exp["models"]:
                    return messagebox.showerror("Add a model", f"There is already a model '{name}'")
                self.exp["models"][name] = {"policy": "voa"}
                self.fill_models(len(self.exp["models"]) - 1)

        def duplicate(self):
            m = self.current()
            if m == SHARED:
                return
            name, k = m + "_2", 2
            while name in self.exp["models"]:
                k += 1
                name = f"{m}_{k}"
            self.exp["models"][name] = dict(self.exp["models"][m])
            self.fill_models(len(self.exp["models"]) - 1)

        def rename(self):
            m = self.current()
            if m != SHARED and (name := self.ask_name("Rename", m)):
                self.exp["models"] = {name if k == m else k: v for k, v in self.exp["models"].items()}
                if self.exp["baseline"] == m:
                    self.exp["baseline"] = name
                self.fill_models(list(self.exp["models"]).index(name))

        def remove(self):
            m = self.current()
            if m != SHARED and len(self.exp["models"]) > 1:
                del self.exp["models"][m]
                self.fill_models(0)

        def policy_changed(self, _):
            m = self.current()
            if m != SHARED:
                self.exp["models"][m]["policy"] = self.policy.get()
                self.fill_models(list(self.exp["models"]).index(m))

        def store(self):
            m = self.current()
            return self.exp["config"] if m == SHARED else self.exp["models"][m]

        # ---- save, run
        def save(self, quiet=False):
            """Returns the experiment file's path, or None."""
            try:
                self.read_form()
                exp = clean(self.exp)
            except ValueError as err:
                messagebox.showerror("Please fix", str(err))
                return None
            path = os.path.join(EXPERIMENTS, exp["name"] + ".yaml")
            if os.path.exists(path):
                with open(path) as f:
                    old = yaml.safe_load(f)
                try:
                    same = ex.tasks(ex.load(path)) == ex.tasks({**copy.deepcopy(exp), "truth": exp.get("truth", {}), "config": exp.get("config", {})})
                except (ValueError, KeyError):
                    same = old == exp
                if same:
                    if not quiet:
                        messagebox.showinfo("Already saved", os.path.relpath(path, ROOT))
                    return path
                if not messagebox.askyesno("Replace it?", f"{exp['name']}.yaml already has other settings. Replace them?"):
                    return None
            with open(path, "w") as f:
                f.write(to_yaml(exp))
            if not quiet:
                messagebox.showinfo("Saved", os.path.relpath(path, ROOT))
            return path

        def run(self, quick):
            if path := self.save(quiet=True):
                self.app.show(Running, path, quick)

        def live(self):
            try:
                self.read_form()
                exp = clean(self.exp)
            except ValueError as err:
                return messagebox.showerror("Please fix", str(err))
            m = self.current()
            self.app.show(Live, {**self.exp, **exp}, None, None, None if m == SHARED else m)

    class Running(ttk.Frame):
        def __init__(self, app, path, quick):
            super().__init__(app)
            self.app, self.start, self.out_dir = app, time.time(), None
            h = header(self, f"Running {os.path.basename(path)[:-5]}" + (" (quick check)" if quick else ""))
            self.stop = ttk.Button(h, text="■ Stop", command=self.cancel)
            self.stop.pack(side="right")
            self.label = ttk.Label(self, text="starting ...", font=("TkDefaultFont", 12))
            self.label.pack(anchor="w", padx=12)
            self.bar = ttk.Progressbar(self, maximum=1)
            self.bar.pack(fill="x", padx=12, pady=6)
            self.text = tk.Text(self, font="TkFixedFont", wrap="none")
            self.text.pack(fill="both", expand=True, padx=12, pady=(0, 8))
            self.view = ttk.Button(self, text="View the results →", command=lambda: app.show(Past, self.out_dir), state="disabled")
            self.view.pack(pady=(0, 10))
            cmd = [sys.executable, "-u", "-m", "voa.benchmark.run", path] + (["--quick"] if quick else [])
            app.proc = self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            self.lines = queue.Queue()
            threading.Thread(target=lambda: [self.lines.put(x) for x in self.proc.stdout], daemon=True).start()
            self.done = self.total = 0
            self.poll()

        def poll(self):
            if not self.winfo_exists():
                return
            while not self.lines.empty():
                line = self.lines.get()
                self.text.insert("end", line)
                self.text.see("end")
                if m := re.match(r"\s*\[\s*(\d+)/(\d+)\]", line):
                    self.done, self.total = int(m[1]), int(m[2])
                elif m := re.search(r": (\d+) episodes", line):
                    self.total = int(m[1])
                elif m := re.match(r"Saved to (.*)", line):
                    self.out_dir = os.path.join(ROOT, m[1].strip())
            t = time.time() - self.start
            if self.proc.poll() is None or not self.lines.empty():
                left = f", about {human(t / self.done * (self.total - self.done))} left" if self.done else ""
                self.label.config(text=f"{self.done} / {self.total or '?'} episodes finished   ({human(t)}{left})")
                self.bar["value"] = self.done / self.total if self.total else 0
                self.after(300, self.poll)
            else:
                self.stop.config(state="disabled")
                ok = self.proc.returncode == 0 and self.out_dir
                self.bar["value"] = 1 if ok else self.bar["value"]
                self.label.config(text=f"Finished in {human(t)}" if ok else "Stopped: nothing was saved" if self.proc.returncode and self.proc.returncode < 0 else "It failed: see the output below")
                self.view.config(state="normal" if ok else "disabled")

        def cancel(self):
            if self.proc.poll() is None:
                os.killpg(self.proc.pid, signal.SIGTERM)

    # ------------------------------------------------------------------ past tests
    class Past(ttk.Frame):
        def __init__(self, app, open_run=None):
            super().__init__(app)
            self.app, self.run_dir, self.photo = app, None, None
            h = header(self, "Past tests")
            ttk.Button(h, text="⟳ Refresh", command=self.refresh).pack(side="left")
            self.again = ttk.Button(h, text="Edit & run this test again", state="disabled", command=self.edit_again)
            self.again.pack(side="right", padx=4)
            self.folder = ttk.Button(h, text="Open folder", state="disabled", command=lambda: self.open_file(self.run_dir))
            self.folder.pack(side="right")
            body = ttk.PanedWindow(self, orient="horizontal")
            body.pack(fill="both", expand=True, padx=10, pady=(0, 10))
            self.tree = ttk.Treeview(body, show="tree", selectmode="browse")
            self.tree.column("#0", width=290)
            self.tree.tag_configure("quick", foreground="gray55")
            self.tree.bind("<<TreeviewSelect>>", self.select)
            body.add(self.tree)
            self.tabs = ttk.Notebook(body)
            body.add(self.tabs, weight=1)
            self.build_pictures()
            self.summary, self.file = (tk.Text(self.tabs, font="TkFixedFont", wrap="none") for _ in range(2))
            self.tabs.add(self.summary, text="Summary table")
            self.tabs.add(self.file, text="Experiment file")
            self.refresh()
            if open_run and self.tree.exists(open_run):
                self.tree.see(open_run)
                self.tree.selection_set(open_run)

        def build_pictures(self):
            p = ttk.Frame(self.tabs)
            self.tabs.add(p, text="Pictures")
            top = ttk.Frame(p)
            top.pack(fill="x", pady=4)
            ttk.Button(top, text="◀", width=3, command=lambda: self.step(-1)).pack(side="left")
            self.pics = ttk.Combobox(top, state="readonly", width=36)
            self.pics.pack(side="left", padx=4)
            self.pics.bind("<<ComboboxSelected>>", lambda _: self.show_picture())
            ttk.Button(top, text="▶", width=3, command=lambda: self.step(1)).pack(side="left")
            ttk.Button(top, text="Open full size", command=lambda: self.pics.get() and self.open_file(self.pic_path())).pack(side="left", padx=8)
            self.canvas = tk.Label(p, background="white")
            self.canvas.pack(fill="both", expand=True)
            self.canvas.bind("<Double-1>", lambda _: self.pics.get() and self.open_file(self.pic_path()))
            self.canvas.bind("<Configure>", lambda _: self.show_picture())
            d = ttk.LabelFrame(p, text="Draw a world of this run", padding=6)
            d.pack(fill="x", pady=4)
            self.group = ttk.Combobox(d, state="readonly", width=28)
            self.group.grid(row=0, column=0, padx=2)
            self.group.bind("<<ComboboxSelected>>", lambda _: self.fill_worlds())
            self.world = ttk.Combobox(d, state="readonly", width=50)
            self.world.grid(row=0, column=1, padx=2)
            self.biggest = tk.BooleanVar()
            ttk.Checkbutton(d, text="biggest difference first", variable=self.biggest, command=self.fill_worlds).grid(row=0, column=2, padx=6)
            self.which = tk.Listbox(d, selectmode="multiple", height=3, exportselection=False, width=30)
            self.which.grid(row=1, column=0, pady=4)
            self.draw_b = ttk.Button(d, text="Draw", command=self.draw)
            self.draw_b.grid(row=1, column=1, sticky="w", padx=2)
            self.live_b = ttk.Button(d, text="Watch live in Gazebo", command=self.live, state="disabled")
            self.live_b.grid(row=1, column=1, sticky="w", padx=110)
            self.hint = ttk.Label(d, foreground="gray40")
            self.hint.grid(row=1, column=1, columnspan=2, sticky="w", padx=290)

        def refresh(self):
            self.tree.delete(*self.tree.get_children())
            for name, runs in list_runs():
                self.tree.insert("", "end", "§" + name, text=name, open=True)
                for r in runs:
                    d = os.path.join(RESULTS, name, r)
                    viz = os.path.join(d, "viz")
                    n = len(os.listdir(viz)) if os.path.isdir(viz) else 0
                    quick = r.endswith("-quick")
                    label = f"{r[:4]}-{r[4:6]}-{r[6:8]} {r[9:11]}:{r[11:13]}" + (" (quick)" if quick else "") + (f"   🖼 {n}" if n else "")
                    self.tree.insert("§" + name, "end", d, text=label, tags=("quick",) if quick else ())

        def select(self, _):
            s = self.tree.selection()
            if not s or s[0].startswith("§"):
                return
            self.run_dir = s[0]
            self.exp = ex.load(os.path.join(self.run_dir, "experiment.yaml"))
            with open(os.path.join(self.run_dir, "episodes.json")) as f:
                self.records = json.load(f)
            for t, name in ((self.summary, "summary.txt"), (self.file, "experiment.yaml")):
                t.delete("1.0", "end")
                with open(os.path.join(self.run_dir, name)) as f:
                    t.insert("1.0", f.read())
            for b in (self.again, self.folder, self.live_b):
                b.config(state="normal")
            self.groups = ex.world_groups(self.exp)
            self.group["values"] = [group_name(g) for g in self.groups]
            self.group.current(0)
            self.which.delete(0, "end")
            for m in self.exp["models"]:
                self.which.insert("end", m)
            self.which.selection_set(0, "end")
            fast = os.path.exists(os.path.join(self.run_dir, "traces.json.gz"))
            self.hint.config(text="about a second" if fast else "this run has no saved paths: replays the world, 30-60 s")
            self.fill_worlds()
            self.fill_pictures()

        def fill_worlds(self):
            if self.run_dir:
                self.worlds = worlds_of(self.records, self.groups[self.group.current()], self.biggest.get())
                self.world["values"] = ["auto (the biggest difference)"] + [t for _, t in self.worlds]
                self.world.current(0)

        def fill_pictures(self, show=None):
            viz = os.path.join(self.run_dir, "viz")
            names = sorted(f for f in os.listdir(viz) if f.endswith(".png")) if os.path.isdir(viz) else []
            self.pics["values"] = names
            self.pics.set(show or (names[0] if names else ""))
            self.show_picture()

        def pic_path(self):
            return os.path.join(self.run_dir, "viz", self.pics.get())

        def step(self, k):
            n = len(self.pics["values"])
            if n:
                self.pics.current((self.pics.current() + k) % n)
                self.show_picture()

        def show_picture(self):
            if not self.pics.get():
                self.photo = None
                self.canvas.config(image="", text="No pictures yet: draw one below" if self.run_dir else "Choose a run on the left")
                return
            from PIL import Image, ImageTk
            img = Image.open(self.pic_path())
            img.thumbnail((max(200, self.canvas.winfo_width() - 4), max(200, self.canvas.winfo_height() - 4)))
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.config(image=self.photo, text="")

        def draw(self):
            if not self.run_dir:
                return
            models = [self.which.get(i) for i in self.which.curselection()]
            if not models:
                return messagebox.showinfo("Draw", "Choose at least one model")
            lv, tiles, far = self.groups[self.group.current()]
            i = self.world.current()
            cmd = [sys.executable, "-m", "voa.benchmark.visualize", os.path.join(self.run_dir, "experiment.yaml"), "--run", self.run_dir,
                   "--level", str(lv), "--tiles", str(tiles), "--models", ",".join(models)] + (["--drone-far"] if far else [])
            if i > 0:
                cmd += ["--world", str(self.worlds[i - 1][0])]
            self.draw_b.config(state="disabled", text="Drawing ...")
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            run_dir = self.run_dir
            answer = queue.Queue()
            threading.Thread(target=lambda: answer.put(p.communicate()), daemon=True).start()

            def check():
                if not self.winfo_exists():
                    return
                if answer.empty():
                    self.after(200, check)
                    return
                out, err = answer.get()
                self.draw_b.config(state="normal", text="Draw")
                if p.returncode:
                    messagebox.showerror("Can't draw it", err[-800:])
                elif run_dir == self.run_dir:
                    self.fill_pictures(os.path.basename(out.strip().splitlines()[-1]))
            check()

        def live(self):
            """The chosen world with the first chosen model (auto = the world where the models differ most)."""
            i, chosen = self.world.current(), self.which.curselection()
            group = self.groups[self.group.current()]
            world = self.worlds[i - 1][0] if i > 0 else worlds_of(self.records, group, True)[0][0]
            voa = [m for m, v in self.exp["models"].items() if v["policy"] == "voa"]
            model = self.which.get(chosen[0]) if len(chosen) == 1 else (voa or list(self.exp["models"]))[0]
            self.app.show(Live, copy.deepcopy(self.exp), group, world, model)

        def edit_again(self):
            self.app.show(Create, copy.deepcopy(self.exp))

        @staticmethod
        def open_file(path):
            subprocess.Popen(["xdg-open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # ------------------------------------------------------------------ one episode, live in Gazebo
    class Live(ParamTable, ttk.Frame):
        HERE = "(the test you came from)"
        hidden = GAZEBO_FIXED

        def __init__(self, app, exp=None, group=None, world=None, model=None):
            super().__init__(app)
            self.app, self.proc, self.lines, self.vars = app, None, queue.Queue(), {}
            self.boxes = {}
            self.given, self.filling = exp, True
            header(self, "Watch a live run in Gazebo")
            top = ttk.Frame(self)
            top.pack(fill="both", expand=True, padx=12)
            left = ttk.Frame(top)
            left.pack(side="left", fill="y")
            files = sorted(n[:-5] for n in os.listdir(EXPERIMENTS) if n.endswith(".yaml"))
            f = ttk.LabelFrame(left, text="World", padding=8)
            f.pack(fill="x", pady=4)
            self.source = ttk.Combobox(f, state="readonly", width=24, values=([self.HERE] if exp else []) + [NEW_TEST] + files)
            self.source.current(0)
            self.source.bind("<<ComboboxSelected>>", lambda _: self.fill())
            self.row(f, 0, "Start from", self.source)
            self.row(f, 1, "Level", self.box(f, "level", ["0: open area", "1: a few obstacles", "2: rooms and clutter", "3: also roofs and boxes"]))
            self.row(f, 2, "Size", self.box(f, "tiles", [f"{k}x{k}: {10 * k} x {10 * k} m" for k in range(1, 7)]))
            w = ttk.Frame(f)
            ttk.Entry(w, textvariable=self.var("world"), width=9).pack(side="left")
            ttk.Button(w, text="Random", command=lambda: self.vars["world"].set(random.randrange(10000))).pack(side="left", padx=6)
            self.row(f, 3, "World number", w)
            for r, (label, key) in enumerate((("Victims", "victims"), ("Episode length (ticks)", "ticks"), ("Car's real drift (σ)", "sigma_odo")), 4):
                self.row(f, r, label, ttk.Entry(f, textvariable=self.var(key), width=9))
            self.far = tk.BooleanVar()
            ttk.Checkbutton(f, text="The drone starts far from the car", variable=self.far).grid(row=7, column=0, columnspan=2, sticky="w")
            ttk.Label(f, foreground="gray40", justify="left", text="The length is multiplied by the size (2x2: twice).\nEmpty drift = what the robots assume.\n"
                                                                    "Same settings and number = the benchmark's world.").grid(row=8, column=0, columnspan=2, sticky="w", pady=(4, 0))
            f = ttk.LabelFrame(left, text="Run", padding=8)
            f.pack(fill="x", pady=4)
            self.model = self.box(f, "model", [])
            self.row(f, 0, "Model", self.model)
            self.row(f, 1, "Budget", self.box(f, "budget", list(BUDGETS)))
            self.gazebo, self.rviz = tk.BooleanVar(value=True), tk.BooleanVar(value=True)
            ttk.Checkbutton(f, text="Gazebo window", variable=self.gazebo).grid(row=2, column=0, columnspan=2, sticky="w")
            ttk.Checkbutton(f, text="RViz: SLAM map, decisions, drone camera", variable=self.rviz).grid(row=3, column=0, columnspan=2, sticky="w")
            p = ttk.LabelFrame(top, text="Parameters of this model (double-click a value to change it; only for this run)", padding=8)
            p.pack(side="left", fill="both", expand=True, padx=(12, 0), pady=4)
            self.build_table(p)
            b = ttk.Frame(self)
            b.pack(fill="x", padx=12, pady=6)
            self.start_b = ttk.Button(b, text="▶ Start", command=self.start)
            self.start_b.pack(side="left")
            self.stop_b = ttk.Button(b, text="■ Stop", command=self.stop, state="disabled")
            self.stop_b.pack(side="left", padx=6)
            self.label = ttk.Label(b, text="", font=("TkDefaultFont", 12))
            self.label.pack(side="left", padx=12)
            self.text = tk.Text(self, font="TkFixedFont", wrap="none", height=11)
            self.text.pack(fill="x", padx=12, pady=(0, 10))
            self.fill(group, world, model)

        @staticmethod
        def row(parent, r, label, widget):
            ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", pady=2, padx=(0, 8))
            widget.grid(row=r, column=1, sticky="w", pady=2)

        def var(self, key):
            self.vars[key] = v = tk.StringVar()
            v.trace_add("write", lambda *_: self.form_changed())
            return v

        def box(self, parent, key, values):
            self.boxes[key] = values
            return ttk.Combobox(parent, textvariable=self.var(key), values=values, state="readonly", width=24)

        def fill(self, group=None, world=None, model=None):
            name = self.source.get()
            try:
                exp = copy.deepcopy(self.given) if name == self.HERE else new_test() if name == NEW_TEST else ex.load(os.path.join(EXPERIMENTS, name + ".yaml"))
                ex.validate(exp)
            except ValueError as err:
                return messagebox.showerror("Can't read the test", str(err))
            self.filling, self.exp = True, exp
            level, tiles, far = group or ex.world_groups(exp)[0]
            w, v = exp["worlds"], self.vars
            v["level"].set(next(t for t in self.boxes["level"] if t.startswith(f"{level}:")))
            v["tiles"].set(next(t for t in self.boxes["tiles"] if t.startswith(f"{tiles}x")))
            self.far.set(far)
            v["world"].set(ex.seeds(exp)[0] if world is None else world)
            v["victims"].set(w.get("victims", 5))
            v["ticks"].set(w.get("ticks", ex.DEFAULT_TICKS))
            sigma = exp["truth"].get("sigma_odo")
            v["sigma_odo"].set("" if sigma is None else sigma)
            v["budget"].set(exp["budget"])
            models = list(exp["models"])
            self.model["values"] = models
            v["model"].set(model or next((m for m in models if exp["models"][m]["policy"] == "voa"), models[0]))
            self.filling = False
            self.form_changed()

        def current(self):
            return self.vars["model"].get()

        def store(self):
            return self.exp["models"][self.current()]

        def policy_changed(self, _):
            self.store()["policy"] = self.policy.get()
            self.show_params()

        def read_form(self):
            """The form -> self.exp. Returns (group, world number)."""
            w, v = self.exp["worlds"], {k: x.get().strip() for k, x in self.vars.items()}
            for k, label in (("world", "World number"), ("victims", "Victims"), ("ticks", "Episode length")):
                if not v[k].isdigit():
                    raise ValueError(f"{label} must be a whole number")
            w.update(victims=int(v["victims"]), ticks=int(v["ticks"]))
            self.exp["budget"] = v["budget"]
            try:
                self.exp["truth"] = {"sigma_odo": float(v["sigma_odo"])} if v["sigma_odo"] else {}
            except ValueError:
                raise ValueError("The real drift must be a number, or empty") from None
            return (int(v["level"][0]), int(v["tiles"][0]), self.far.get()), int(v["world"])

        def form_changed(self):
            if self.filling:
                return
            try:
                (_, tiles, _), _ = self.read_form()
                t_max = self.store().get("t_max", self.exp["config"].get("t_max", self.exp["worlds"]["ticks"] * tiles))
                text, color = f"Up to {human(t_max * Config().tick_s)} of simulated time", "#1a56b0"
            except ValueError as err:
                text, color = str(err), "#b00020"
            if self.proc is None or self.proc.poll() is not None:
                self.label.config(text=text, foreground=color)
            self.show_params()

        def start(self):
            if not (self.gazebo.get() or self.rviz.get()):
                return messagebox.showerror("Please fix", "Choose at least one window to watch")
            try:
                group, world = self.read_form()
                cmd = live_command(self.exp, group, world, self.current(), self.gazebo.get(), self.rviz.get())
            except ValueError as err:
                return messagebox.showerror("Please fix", str(err))
            self.text.delete("1.0", "end")
            self.result, self.stopping = None, False
            self.proc = self.app.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True)
            out, lines = self.proc.stdout, self.lines
            threading.Thread(target=lambda: [lines.put(x) for x in out], daemon=True).start()
            self.start_b.config(state="disabled")
            self.stop_b.config(state="normal")
            self.label.config(text="Starting: the windows open within about 20 seconds", foreground="black")
            self.poll()

        def poll(self):
            if not self.winfo_exists():
                return
            running = self.proc.poll() is None
            while not self.lines.empty():
                line = self.lines.get()
                self.text.insert("end", line)
                self.text.see("end")
                if m := re.search(r"EPISODE FINISHED: (.*?)\. Log", line):
                    self.result = m[1]
                    self.label.config(text=f"Finished: {m[1]}." + ("  Stop closes the windows" if self.rviz.get() else ""))
                elif m := re.search(r"\[drone_executor\]: tick (\d+): (\S+)", line):
                    self.label.config(text=f"Running: tick {m[1]}")
            if running:
                self.after(300, self.poll)
                return
            self.start_b.config(state="normal")
            self.stop_b.config(state="disabled")
            self.label.config(text=f"Finished: {self.result}" if self.result else "Stopped" if self.stopping else "It stopped early: see the output below")

        def stop(self):
            if self.proc.poll() is None:
                self.stopping = True
                self.stop_b.config(state="disabled")
                self.label.config(text="Closing Gazebo ...")
                os.killpg(self.proc.pid, signal.SIGTERM)

    # --screenshot: for checking the window without a person (tests/test_gui.py)
    app = App()
    if "--screens" in sys.argv:
        out = sys.argv[sys.argv.index("--screens") + 1]
        runs = [os.path.join(RESULTS, n, r) for n, rs in list_runs() for r in rs]
        example = os.path.join(EXPERIMENTS, "example.yaml")
        for name, args in (("home", (Home,)), ("create", (Create,)), ("past", (Past, runs[0] if runs else None)), ("live", (Live,)), ("running", (Running, example, True))):
            app.show(*args)
            for _ in range(8 if name != "running" else 2400):
                app.update()
                time.sleep(0.05)
                if name == "past" and _ == 3 and runs:
                    app.screen.draw()                              # a picture, as with the button
                if name == "running" and str(app.screen.view["state"]) == "normal":
                    break
            if name == "past" and runs:
                end = time.time() + 20
                while time.time() < end and str(app.screen.draw_b["state"]) == "disabled":
                    app.update()
                    time.sleep(0.05)
                app.update()
            subprocess.run(["import", "-window", "root", os.path.join(out, f"{name}.png")])
        if app.proc and app.proc.poll() is None:
            os.killpg(app.proc.pid, signal.SIGTERM)
        if "--live" in sys.argv:                                   # also start a live episode, look at it and stop it
            app.proc = None
            app.show(Past, next((r for r in runs if not r.endswith("-quick")), None))
            app.update()
            app.screen.live()
            if "--size" in sys.argv:                               # not a world of the test: another size and parameter
                k = int(sys.argv[sys.argv.index("--size") + 1])
                app.screen.vars["level"].set(app.screen.boxes["level"][2])
                app.screen.vars["tiles"].set(app.screen.boxes["tiles"][k - 1])
                app.screen.vars["victims"].set(8)
                app.screen.store()["voa_sample_amount"] = 10
                app.screen.form_changed()
            app.screen.start()
            seen, end = None, time.time() + 120
            while time.time() < end and app.screen.proc.poll() is None and not (seen and time.time() > seen + 25):
                app.update()
                time.sleep(0.05)
                if seen is None and app.screen.label["text"].startswith("Running"):
                    seen = time.time()
            subprocess.run(["import", "-window", "root", os.path.join(out, "live_running.png")])
            app.screen.stop()
            while app.screen.proc.poll() is None or str(app.screen.start_b["state"]) == "disabled":
                app.update()
                time.sleep(0.05)
            subprocess.run(["import", "-window", "root", os.path.join(out, "live_stopped.png")])
        app.destroy()
        return
    app.mainloop()


if __name__ == "__main__":
    main()
