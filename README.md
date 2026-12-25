# VOA search and rescue

A drone searches for victims and decides when it is worth interrupting its search to help a rescue car that is losing track of its position. MSc research project (Technion): value of assistance (VOA) as a layer in the helper's planner.

| What | Where |
|---|---|
| Planners, VOA, world generator | `voa/` (design: `voa/DESIGN.md`) |
| Offline benchmark and its window | `voa/benchmark/`, `python3 -m voa.gui` (guide: `voa/benchmark/Run_Tests&Visualize.md`) |
| Gazebo: one whole episode | `run_fleet.py` (topics: `INTERFACES.md`) |
| Robots, worlds, ROS nodes | `src/articubot_one/` |
| Plan and notes | `Project_Plan.md`, `Project_Notes.md` |

## Setup (Ubuntu 22.04, ROS 2 Humble)

```bash
sudo apt install ros-humble-gazebo-ros-pkgs ros-humble-navigation2 ros-humble-nav2-bringup ros-humble-slam-toolbox ros-humble-xacro python3-colcon-common-extensions python3-pil.imagetk
pip install pomdp-py==1.3.5.1 pytest matplotlib pyyaml
```

`colcon build` is needed only for the older `start_all.sh` demo; the benchmark and `run_fleet.py` run from the sources.

## Try it

```bash
python3 -m pytest voa/tests                                          # seconds
python3 -m voa.benchmark.run voa/experiments/example.yaml            # about a minute
python3 run_fleet.py --help-policy voa --rviz                        # Gazebo + SLAM map, VOA decisions, drone camera; up to 7 minutes
```
