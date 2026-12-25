#!/usr/bin/env python3
"""Run ONE whole episode in Gazebo: the world, both robots, SLAM, Nav2, the referee, the detectors and the executors.

    python3 run_fleet.py                                          # level 3, seed 0, the threshold rule
    python3 run_fleet.py --level 3 --seed 7 --help-policy voa
    python3 run_fleet.py --tiles 2 --drone-far --n-victims 9      # a big world
    python3 run_fleet.py --help-policy voa --rviz                 # watch it: SLAM map, VOA decisions, drone camera
    python3 run_fleet.py --headless                               # no Gazebo window
    python3 run_fleet.py --set help_d0=0.5 --set r_comm=6         # change any Config field (voa/config.py)

Ctrl-C stops everything it started. The result: the referee's last line, and voa/logs/episode_<time>.json.
Output of every process: /tmp/voa_fleet/<name>.log. Same (level, seed, N) as the benchmark = the same world."""

import argparse
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
OUT = pathlib.Path("/tmp/voa_fleet")
PKG = ROOT / "src" / "articubot_one"
SETUP = "source /opt/ros/humble/setup.bash; [ -f %s/install/setup.bash ] && source %s/install/setup.bash; " % (ROOT, ROOT)
NAV2_WAIT_S, NAV2_TRIES = 20, 5         # it normally needs about 2 s
DRONE_Z = 0.9                 # above the walls (0.6 m): it flies over obstacles, as in the planners' imagination
procs = []


def start(name, cmd, env=None):
    log = open(OUT / f"{name}.log", "w")
    p = subprocess.Popen(["bash", "-c", SETUP + "exec " + cmd], stdout=log, stderr=subprocess.STDOUT,
                         start_new_session=True, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL), env={**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})})
    procs.append((name, p))
    return p


def stop(which):
    for sig, wait in ((signal.SIGINT, 6), (signal.SIGKILL, 1)):
        alive = [p for p in which if group_alive(p)]
        for p in alive:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        end = time.time() + wait
        while time.time() < end and any(group_alive(p) for p in alive):
            time.sleep(0.2)


def stop_all():
    for sig in (signal.SIGINT, signal.SIGTERM):                   # a second Ctrl-C must not leave Gazebo behind
        signal.signal(sig, signal.SIG_IGN)
    stop([p for _, p in reversed(procs)])


def start_nav2(params):
    """Start Nav2 and wait until it is active. Its lifecycle manager waits forever if one answer between Nav2's nodes
    gets lost while they start (seen on a busy machine: both robots just stood still), so then it is started again."""
    for k in range(NAV2_TRIES):
        p = start("nav2", f"ros2 launch nav2_bringup navigation_launch.py use_sim_time:=true params_file:={params}")
        end = time.time() + NAV2_WAIT_S
        while time.time() < end and p.poll() is None:
            if "Managed nodes are active" in (OUT / "nav2.log").read_text(errors="replace"):
                return
            time.sleep(0.3)
        print(f"    Nav2 got stuck while starting ({k + 1}/{NAV2_TRIES})" + (": starting it again" if k + 1 < NAV2_TRIES else ""), flush=True)
        (OUT / "nav2.log").rename(OUT / f"nav2_stuck{k + 1}.log")
        procs.remove(("nav2", p))
        stop([p])
    sys.exit(f"Nav2 didn't start: see {OUT}/nav2_stuck{NAV2_TRIES}.log")


def group_alive(p):
    p.poll()
    try:
        os.killpg(p.pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def urdf(xacro_file, cameras):
    """The robot's URDF. If not `cameras`, the camera sensors are left out: nothing uses the pictures (detections are
    simulated) and rendering them is slow."""
    r = subprocess.run(["bash", "-c", SETUP + f"xacro {PKG}/description/{xacro_file}"], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stderr)
    text = re.sub(r"<!--.*?-->", "", r.stdout, flags=re.S)
    if not cameras:
        text = re.sub(r'<sensor name="[^"]*" type="(camera|depth)">.*?</sensor>', "", text, flags=re.S)
    return text


def nav2_params(cfg):
    """Nav2's default parameters with our changes: the global costmap has the world's fixed size and is filled by the
    lidar (goals beyond the explored area are allowed), and goals are precise enough to stand in a 0.5 m cell."""
    import yaml
    p = yaml.safe_load(open("/opt/ros/humble/share/nav2_bringup/params/nav2_params.yaml"))
    g = p["global_costmap"]["global_costmap"]["ros__parameters"]
    g.pop("static_layer", None)
    margin = 1.0
    g.update(plugins=["obstacle_layer", "inflation_layer"], rolling_window=False, track_unknown_space=True, robot_radius=0.2,
             width=int(cfg.grid_w * cfg.cell_size + 2 * margin), height=int(cfg.grid_h * cfg.cell_size + 2 * margin),
             origin_x=cfg.origin_x - margin, origin_y=cfg.origin_y - margin)
    local = p["local_costmap"]["local_costmap"]["ros__parameters"]
    local["robot_radius"] = 0.2
    for c, r in ((g, 8.0), (local, 3.0)):
        layer = c.get("obstacle_layer") or c.get("voxel_layer")
        layer["scan"].update(obstacle_max_range=r, raytrace_max_range=r + 0.5)
        c["inflation_layer"].update(inflation_radius=0.4, cost_scaling_factor=6.0)
    ctl = p["controller_server"]["ros__parameters"]
    goal = ctl["general_goal_checker"]
    goal.update(xy_goal_tolerance=0.1, yaw_goal_tolerance=6.3)
    # Turn towards the path, then drive at a constant speed: what the planner assumes (1 cell per tick).
    ctl["FollowPath"] = {
        "plugin": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
        "desired_linear_vel": 0.26, "lookahead_dist": 0.35, "min_lookahead_dist": 0.25, "max_lookahead_dist": 0.5,
        "use_velocity_scaled_lookahead_dist": False, "transform_tolerance": 0.2,
        "min_approach_linear_velocity": 0.1, "approach_velocity_scaling_dist": 0.25,
        "use_collision_detection": True, "max_allowed_time_to_collision_up_to_carrot": 0.6,
        "use_regulated_linear_velocity_scaling": False, "use_cost_regulated_linear_velocity_scaling": False,
        "use_rotate_to_heading": True, "rotate_to_heading_min_angle": 0.6, "rotate_to_heading_angular_vel": 1.5,
        "max_angular_accel": 3.2, "allow_reversing": False, "max_robot_pose_search_dist": 10.0}
    ctl["progress_checker"].update(required_movement_radius=0.2, movement_time_allowance=8.0)
    planner = p["planner_server"]["ros__parameters"]["GridBased"]
    planner.update(tolerance=0.3, allow_unknown=True)
    path = OUT / "nav2_params.yaml"
    path.write_text(yaml.safe_dump(p))
    return path


def rviz_config(cfg):
    """config/fleet.rviz, looking at the whole world from above."""
    import yaml
    c = yaml.safe_load((PKG / "config" / "fleet.rviz").read_text())
    size = max(cfg.grid_w, cfg.grid_h) * cfg.cell_size
    view = c["Visualization Manager"]["Views"]["Current"]
    view["Distance"] = 1.45 * size
    view["Focal Point"] = {"X": cfg.origin_x + cfg.grid_w * cfg.cell_size / 2, "Y": cfg.origin_y + cfg.grid_h * cfg.cell_size / 2, "Z": 0.0}
    path = OUT / "fleet.rviz"
    path.write_text(yaml.safe_dump(c))
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", type=int, choices=(0, 1, 2, 3), default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-victims", type=int, default=5)
    ap.add_argument("--tiles", type=int, choices=range(1, 7), default=1, help="k = a world of 10k x 10k m")
    ap.add_argument("--drone-far", action="store_true")
    ap.add_argument("--help-policy", choices=("never", "threshold", "voa"), default="threshold")
    ap.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE", help="change a Config field")
    ap.add_argument("--headless", action="store_true", help="no Gazebo window")
    ap.add_argument("--truth-sigma", type=float, default=-1.0, help="the car's real drift (default: sigma_odo, what the planners assume)")
    ap.add_argument("--rviz", action="store_true", help="also show RViz: the SLAM map, the drone's decisions and its camera")
    ap.add_argument("--cameras", action="store_true", help="simulate both robots' cameras (slow; --rviz turns on only the drone's)")
    a = ap.parse_args()

    def interrupted(*_):
        raise KeyboardInterrupt
    for sig in (signal.SIGINT, signal.SIGTERM):                   # also when started in the background (nohup ... &)
        signal.signal(sig, interrupted)
    if (a.rviz or not a.headless) and not os.environ.get("DISPLAY"):
        sys.exit("No screen: run it from a terminal on the machine's desktop, or with --headless and without --rviz")
    if subprocess.run(["pgrep", "-x", "gzserver"], capture_output=True).returncode == 0:
        sys.exit("Gazebo is already running: stop the other episode first")

    import yaml
    from voa import make_world as mw
    from voa.benchmark.worlds import gazebo_world
    from voa.config import Config
    changes = {}
    for s in a.set:
        k, _, v = s.partition("=")
        try:
            changes[k] = json.loads(v)
        except ValueError:
            changes[k] = v                                        # a word
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)

    # The world and its layout
    w = gazebo_world(a.level, a.tiles, a.seed, a.n_victims, a.drone_far)
    (OUT / "sar.world").write_text(mw.world_sdf(w))
    layout = OUT / "layout.json"
    layout.write_text(json.dumps(mw.layout_dict(w)))
    cfg = Config.from_layout(str(layout), **changes)              # fails here on a misspelled field

    code = 1
    try:
        print("1/4 Gazebo")
        env = {"GAZEBO_MODEL_DATABASE_URI": ""}
        plugins = "-s libgazebo_ros_init.so -s libgazebo_ros_factory.so"
        start("gzserver", f"gzserver {OUT}/sar.world {plugins}", env)
        for name, xacro, (x, y), z in (("car", "robot.urdf.xacro", w.car_spawn, 0.05), ("drone", "drone.xacro", w.drone_spawn, DRONE_Z)):
            f = OUT / f"{name}.urdf"
            f.write_text(urdf(xacro, a.cameras or (a.rviz and name == "drone")))
            ns = "" if name == "car" else "-r __ns:=/drone "
            params = OUT / f"{name}_rsp.yaml"
            params.write_text(yaml.safe_dump({"/**": {"ros__parameters": {"use_sim_time": True, "robot_description": f.read_text()}}}))
            start(f"{name}_state", f"ros2 run robot_state_publisher robot_state_publisher --ros-args {ns}--params-file {params}")
            spawn = start(f"{name}_spawn", f"ros2 run gazebo_ros spawn_entity.py -file {f} -entity {name} -x {x} -y {y} -z {z} -timeout 90")
            if spawn.wait() != 0:
                sys.exit(f"could not spawn the {name}: see {OUT}/{name}_spawn.log")
        print("2/4 SLAM and Nav2")
        start("slam", "ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true")
        start_nav2(nav2_params(cfg))
        if not a.headless:                                        # after Nav2: drawing takes most of the CPU
            start("gzclient", "gzclient", env)
        print("3/4 The fleet")
        common = f"--ros-args -p layout:={layout} -p seed:={a.seed} -p config:='{json.dumps(json.dumps(changes))}'"
        if a.rviz:
            start("viz", f"python3 {PKG}/scripts/viz.py {common}")
            start("rviz", f"ros2 run rviz2 rviz2 -d {rviz_config(cfg)} --ros-args -p use_sim_time:=true")
        start("referee", f"python3 {PKG}/scripts/referee.py {common}")
        start("fake_detector", f"python3 {PKG}/scripts/fake_detector.py {common}")
        start("car_executor", f"python3 {PKG}/scripts/car_executor.py {common} -p truth_sigma:={a.truth_sigma}")
        start("drone_executor", f"python3 {PKG}/scripts/drone_executor.py {common} -p help_policy:={a.help_policy}")
        print(f"4/4 Running ({a.help_policy}, up to {cfg.t_max * cfg.tick_s / 60:.0f} minutes of simulated time). Ctrl-C to stop.")
        seen = {"drone_executor": 0, "referee": 0}
        while True:
            time.sleep(1)
            for name in seen:
                text = (OUT / f"{name}.log").read_text()
                new = text[seen[name]:text.rfind("\n") + 1]
                for line in new.splitlines():
                    print("  " + re.sub(r"^\[INFO\] \[[\d.]+\] ", "", line), flush=True)
                seen[name] += len(new)
            if "EPISODE FINISHED" in text:
                code = 0
                if a.rviz:                                        # leave the last picture on the screen
                    print("Close RViz or press Ctrl-C to end", flush=True)
                    next(p for n, p in procs if n == "rviz").wait()
                break
            dead = [n for n, p in procs if p.poll() is not None and not n.endswith("_spawn") and n not in ("gzclient", "viz", "rviz")]
            if dead:
                print(f"{', '.join(dead)} stopped: see {OUT}/{dead[0]}.log")
                break
    except KeyboardInterrupt:
        print("stopping")
    finally:
        stop_all()
    sys.exit(code)


if __name__ == "__main__":
    main()
