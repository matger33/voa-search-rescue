#!/usr/bin/env python3
"""The car: CarLite (belief, POMCP decisions, help, rescues; the same code as the benchmark) driven by Nav2.

  in   /odom, /car/<sensor>_detections, /fleet/robot_status, /fleet/rescue, /car/help
  out  /car/ready, /car/broadcast {"est", "rescued_cells", "dist_since_loc", "heading", "belief", "pose_std"}, /car/belief (RViz)
  action  /navigate_to_pose

Drift is injected here: estimate = true position (/odom) + error; the error grows by sigma_odo * sqrt(cells driven)
per axis (parameter truth_sigma: another real drift than the one the planners assume), and every goal is sent shifted by the error, so the car really ends up off by it."""

from types import SimpleNamespace

import numpy as np
from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient

from fleet_common import FleetNode, run, seen_offsets

from voa.benchmark.episode import CarLite

GOAL_TIMEOUT_S = 60.0


class RosCarWorld:
    """What CarLite reads from the benchmark's TruthWorld, filled from ROS."""

    def __init__(self):
        self.t = 0
        self.car_true = None
        self.car_heading = 0.0             # radians: where the camera looks
        self.car_error = np.zeros(2)

    @property
    def car_est(self):
        return self.car_true + self.car_error

    def reset_car_error(self):
        self.car_error = np.zeros(2)


class CarExecutor(FleetNode):

    def __init__(self):
        super().__init__("car_executor")
        self.world = RosCarWorld()
        self.car = CarLite(self.cfg, self.seed + 1, self.obstacles)
        self.declare_parameter("truth_sigma", -1.0)
        sigma = self.get_parameter("truth_sigma").value
        self.sigma = self.cfg.sigma_odo if sigma < 0 else sigma
        self.rng = np.random.default_rng([self.seed, 1])
        self.started = self.finished = False
        self.goal = None                   # the true point Nav2 is driving to (cells)
        self.goal_id = 0                   # answers for older goals are ignored
        self.nav_handle = None
        self.goal_time = 0.0
        self.nav = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.belief_pub = self.create_publisher(OccupancyGrid, "/car/belief", 1)
        self.listen_pose("/odom", self.odom)
        for s in self.cfg.car_sensors:
            self.listen(f"/car/{s.name}_detections", lambda m, name=s.name: self.sense(name, m))
        self.listen("/fleet/robot_status", self.status)
        self.listen("/fleet/rescue", lambda m: self.car.on_rescue(self.world, tuple(m["cell"])))
        self.listen("/car/help", self.help)
        self.create_timer(0.1, self.step)
        self.create_timer(0.5, self.broadcast)

    # ---------------- in ----------------
    def odom(self, pos, yaw):
        w = self.world
        w.car_heading = yaw
        if w.car_true is not None and self.started:
            moved = float(np.hypot(*(pos - w.car_true)))
            if moved < 0.02:                                      # wait until it really moved: noise isn't driving
                return
            w.car_error = w.car_error + self.rng.normal(0.0, self.sigma * np.sqrt(moved), 2)
            self.car.dist_since_loc += moved
        w.car_true = pos

    def status(self, m):
        self.world.t = int(m["tick"])
        self.started = m["started"]
        if m["finished"] and not self.finished:
            self.finished = True
            self.cancel()

    def sense(self, name, m):
        """Detections are placed around where the car THOUGHT it was when they were made (true position then + error)."""
        if self.world.car_true is None:
            return
        at = np.array(m["at"])
        then = SimpleNamespace(car_true=at, car_error=self.world.car_error, car_est=at + self.world.car_error,
                               seen={("car", name): seen_offsets(m)})
        self.car.sense(then, {name: [tuple(c) for c in m["cells"]]})

    def help(self, m):
        self.car.on_help(self.world, loc=m["loc"], pois=[(int(i), int(j), p) for i, j, p in m["pois"]])

    # ---------------- decide and drive ----------------
    def step(self):
        if self.world.car_true is None or self.finished:
            return
        if not self.started:
            if self.nav.server_is_ready():
                self.send("/car/ready", {})
            return
        n = self.car.n_decisions
        self.car.maybe_decide(self.world)
        if self.car.n_decisions > n:
            info = self.car.planner.last_info
            self.get_logger().info(f"tick {self.world.t}: {self.car.action} ({info.get('num_sims')} sims), "
                                   f"error {np.hypot(*self.world.car_error):.2f} cells")
        self.drive()

    def drive(self):
        """Keep Nav2 on the current target (CarLite.move, with Nav2 as the motion)."""
        car = self.car
        if car.homing_aim is None and car.aim is None:
            if not car.waypoints:
                if self.goal is None:
                    car.needs_decision = True
                    return
            else:
                car.aim_wp = car.waypoints.pop(0)
                car.aim = np.asarray(car.aim_wp, dtype=float) - self.world.car_error
        target = car.homing_aim if car.homing_aim is not None else car.aim
        if target is None:
            return
        if self.goal is None or not np.allclose(self.goal, target):
            self.send_goal(target)
        elif np.hypot(*(self.world.car_true - target)) < 0.3 or self.now_s() - self.goal_time > GOAL_TIMEOUT_S:
            self.arrived()

    def send_goal(self, target):
        self.goal, self.goal_time = np.array(target, dtype=float), self.now_s()
        self.goal_id += 1
        i = self.goal_id
        cx, cy = np.clip(target, 0.5, [self.cfg.grid_w - 0.5, self.cfg.grid_h - 0.5])
        x, y = self.cfg.to_meters(cx, cy)
        d = target - self.world.car_true
        yaw = float(np.arctan2(d[1], d[0]))
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = float(x), float(y)
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = float(np.sin(yaw / 2)), float(np.cos(yaw / 2))
        self.nav.send_goal_async(g).add_done_callback(lambda f: self.accepted(f.result(), i))

    def accepted(self, handle, i):
        if not handle.accepted:
            if i == self.goal_id:
                self.arrived()                                    # Nav2 refuses it: give it up
            return
        if i != self.goal_id:
            handle.cancel_goal_async()
            return
        self.nav_handle = handle
        handle.get_result_async().add_done_callback(lambda f: self.done(f.result().status, i))

    def done(self, status, i):
        if i == self.goal_id:
            if status != GoalStatus.STATUS_SUCCEEDED:
                self.get_logger().info(f"Nav2 gave up on {np.round(self.goal, 1)}")
            self.arrived()

    def arrived(self):
        """The current target is over (reached, or given up like an unreachable aim in the benchmark)."""
        if self.car.homing_aim is not None:
            self.car.homing_aim = None
        else:
            self.car.aim = None
        self.goal = None
        if not self.car.waypoints and self.car.aim is None:
            self.car.needs_decision = True

    def cancel(self):
        self.goal_id += 1
        if self.nav_handle is not None:
            self.nav_handle.cancel_goal_async()

    # ---------------- out ----------------
    def broadcast(self):
        if self.world.car_true is None:
            return
        m = self.car.broadcast(self.world)
        self.send("/car/broadcast", {**m, "est": m["est"].tolist(), "belief": np.round(m["belief"], 5).tolist()})
        g = OccupancyGrid()
        g.header.frame_id = "map"
        g.header.stamp = self.get_clock().now().to_msg()
        g.info.resolution, g.info.width, g.info.height = self.cfg.cell_size, self.cfg.grid_w, self.cfg.grid_h
        g.info.origin.position.x, g.info.origin.position.y = self.cfg.origin_x, self.cfg.origin_y
        g.info.origin.orientation.w = 1.0
        g.data = (self.car.belief.p.T * 100).astype(int).ravel().tolist()
        self.belief_pub.publish(g)


if __name__ == "__main__":
    run(CarExecutor)
