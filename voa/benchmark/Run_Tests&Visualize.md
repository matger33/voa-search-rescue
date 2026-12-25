# Running and visualizing benchmark tests

The offline benchmark plays the car and the drone in a plain-Python world, with no ROS or Gazebo. It compares drone policies (no help, a threshold rule, or VOA) on the same worlds.

A test has two steps:

1. **Run** an experiment. This plays many worlds and saves the numbers.
2. **Visualize** any world from that saved run.

You can do both in a desktop window (the GUI, next section) or from the terminal (sections 1 to 4). They use the same files and give the same results.

Run every terminal command from `~/dev_ws`.

---

## The GUI

**To open it,** double-click **VOA benchmark** on the desktop. It is also in the applications menu under Development. From a terminal:

```bash
cd ~/dev_ws && python3 -m voa.gui          # or, from any folder: python3 ~/dev_ws/voa/gui.py
```

The home screen has three buttons: **Create & run a test**, **View past tests** and **Watch a live run in Gazebo**. Every screen has a **← Back** button that returns to the home screen.

### Create & run a test

1. **Start from:** choose `(new test)` or any saved experiment file.
   - A new test compares `never`, `rule_d0.5` and `voa` on 40 level-3 worlds, like our earlier runs.
   - A saved file loads exactly as written. Pressing Run repeats that run.
2. **Test, Worlds, Real world:** the same settings as an experiment file (section 1). The blue text below them shows how many episodes the test has and roughly how long it will take.
   - **Episode length** is how many ticks each episode lasts, 200 by default. A victim not rescued by then costs the full length in J. In a k×k world the length is multiplied by k, as before. A length other than 200 is saved as `ticks:` in the file.
3. **Models:** the list on the left. Use **+ Add**, **Duplicate**, **Rename** and **Remove** to have as many models as you need.
   - `⚙ All models (shared config)` sets a value for every model at once (the `config:` section).
4. **Parameters:** click a model to see all its `config.py` parameters, grouped, with a **Value** and a **Default** column.
   - Double-click a value to change it. Press Enter to keep the change, or Esc to cancel.
   - Changed values turn **blue and bold**. **Reset to default** removes the change.
   - Selecting a parameter shows its explanation from `config.py` below the table.
   - **Find** filters the table by name. **only changed** shows only the values you changed.
   - Grey rows are parameters this model's policy doesn't use. For example, the VOA settings do nothing for a `threshold` model.
   - `t_max` in the table follows **Episode length** unless you set it there. A `t_max` set in the table wins.
   - Defaults marked `(budget)` come from the chosen budget. A default marked `(shared)` comes from the shared config.
5. **Run:** press **Quick check (2 worlds)** to test that the settings work, or **▶ Run** for the full test.
   - The test is saved first as `voa/experiments/<name>.yaml`, so it can also be run from the terminal. If a file with that name already has different settings, the GUI asks before overwriting it.
   - **Save experiment file only** saves the file without running it.

**While a test runs,** the screen shows **N / total episodes finished**, a progress bar, the elapsed time, a rough estimate of the time left, and the live output.
- At the end the summary table appears in the output. **View the results →** opens the run.
- **■ Stop** cancels the run. Results are saved only at the end, so a stopped run saves nothing.
- Leaving with Back or closing the window during a run asks first, then stops the run.

### Watch a live run in Gazebo

Plays one world in Gazebo, with the same robots' logic as the benchmark. Three ways in:
- **Home → Watch a live run in Gazebo.**
- **Create & run a test → Watch live in Gazebo.** Starts from the test on the screen and the selected model.
- **View past tests → Watch live in Gazebo.** Starts from the chosen world. If exactly one model is selected it plays that one, otherwise the first `voa` model.

They only fill in the form. You can change everything before starting:
- **World:** level 0-3, size 1x1 to 6x6, world number (**Random** picks one), victims, episode length, the car's real drift, and whether the drone starts far away. With the same settings and number, it is the benchmark's world.
- **Run:** the model, the budget, and which windows to open.
- **Parameters:** the same table as in Create, for this model. Changes apply only to this run and aren't saved to the test.

Press **▶ Start**. The windows open within about 20 seconds, and an episode takes up to about 7 minutes (the blue text shows the limit for your settings). In big worlds the drone thinks longer about each decision: in a 4x4 world 6-12 s. **■ Stop** closes everything.
Run the GUI from the machine's desktop: the windows need a screen.

The RViz window shows:
- **The map** that SLAM builds from the car's lidar, with the car's route (green), the drone's plan (black) and both paths (car blue, drone orange).
- **Beliefs:** blue squares are where the car thinks victims are. Orange squares are the drone's finds that it hasn't shared yet.
- **The truth, for you only:** red discs are victims, green ones are rescued. The light blue ring is where the car *thinks* it is.
- **The orange circle** is the radio range. A purple ring marks a help that reached the car.
- **VOA decision:** the last decision and why. The drone helps only if VOA minus 2 standard errors (thick tick) is above L_H (red line).
- **What each camera sees now:** the light blue cells (car, forward) and light orange cells (drone, all around it). Walls cut them off.
- **Drone camera:** the ground below, or the view under a roof while the drone is down. It is only for watching: detections are simulated by the sensor model.

J will differ from the benchmark's J for the same world: the driving, the timing and the random detections aren't the same.
From the terminal: `python3 run_fleet.py --seed 3 --help-policy voa --rviz` (benchmark settings can be passed with `--set FIELD=VALUE`).

### View past tests

- **Left:** the folders of `voa/results/`, one per experiment, with the runs inside them newest first. Quick runs are grey and marked `(quick)`. 🖼 N means the run has N pictures. **⟳ Refresh** reloads the list.
- **Click a run** to open it. It has three tabs:
  - **Pictures:**
    - **◀ ▶** or the list choose a saved picture. Double-click the picture or press **Open full size** to see it at full resolution. Section 3 explains how to read the picture.
    - **Draw a world of this run:** choose the world group, the world and the models, then press **Draw**.
    - The world list shows each model's J, so you can find interesting worlds. Sort it by **biggest difference** to put the worlds where the models differ most first. `auto` picks that world for you.
    - Drawing takes about a second, because the run saved every episode's paths. Without the paths file, drawing replays the world instead, which takes about 30 to 60 s. The hint next to **Draw** says which applies. The new picture appears and is saved in `<run>/viz/`.
  - **Summary table:** the run's `summary.txt`.
  - **Experiment file:** the exact settings that produced the run.
- **Open folder** opens the run's folder in the file manager.
- **Edit & run this test again** loads the run's settings into the create screen.

### If the desktop icon stops working

The launcher is `~/Desktop/voa-benchmark.desktop`, with a copy in `~/.local/share/applications/`. If you edit it, XFCE stops trusting it. Right-click it and choose **Allow Launching** to trust it again.

---

## 1. Write an experiment file

An experiment is a YAML file in `voa/experiments/`. Copy an existing one:

```bash
cp voa/experiments/voa_vs_rule.yaml voa/experiments/my_test.yaml
```

```yaml
name: my_test                 # results go to voa/results/my_test/<date-time>/
description: what this checks
worlds:
  level: 3                    # 0 = open, 1-3 = obstacle levels          (a list = one table per value)
  tiles: 1                    # k = 10k x 10k m, 1-6                   (list ok)
  drone_far: false            # true = the drone starts far from the car (list ok)
  seeds: 40                   # how many worlds
  first_seed: 0
  victims: 5
  ticks: 200                  # episode length per map side
truth: {sigma_odo: 0.1}       # the REAL drift, if it differs from what the models assume
budget: fast                  # tiny | fast | full
baseline: never               # differences are measured against this model
config: {}                    # changes for ALL models (any field of voa/config.py)
models:
  never: {policy: never}
  rule:  {policy: threshold, help_d0: 0.5}
  voa:   {policy: voa, voa_sample_amount: 30}
```

A misspelled name is an error that suggests the right one.

## 2. Run it

```bash
python3 -m voa.benchmark.run voa/experiments/my_test.yaml --quick    # 2 worlds: does it work?
python3 -m voa.benchmark.run voa/experiments/my_test.yaml            # everything
```

A long run that survives closing your computer: `nohup python3 -m voa.benchmark.run ... > /tmp/my_test.log 2>&1 &`

In the table, ΔJ is paired (same worlds), ± is its standard error, and negative = victims waited less = better. *better/same/worse* counts worlds by victims rescued, then by J.

## 3. Look at a world

```bash
python3 -m voa.benchmark.visualize voa/experiments/my_test.yaml                          # where the models differ most
python3 -m voa.benchmark.visualize voa/experiments/my_test.yaml --world 3 --models never,voa
```

Top: the map, the car's true (solid) and estimated (dashed) path, the drone (orange), helps (circle LOC, square POI, diamond BOTH) and victims (green = rescued, with the tick). Bottom: the car's position error, helps and rescues over time.

## 4. More

```bash
python3 -m voa.benchmark.compare voa/results/a/<run> voa/results/b/<run>     # models of two runs on the same worlds
python3 -m voa.benchmark.calibration voa/experiments/sampler_ab.yaml         # is VOA's sampler calibrated?
python3 -m pytest voa/tests                                                  # fast tests; add -m slow for the slow ones
```
