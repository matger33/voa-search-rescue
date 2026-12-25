#!/usr/bin/env python3
"""The drone: DroneLite (belief, search, help decisions; the same code as the benchmark), flown by /drone/cmd_vel.

  in   /drone/odom, /drone/<sensor>_detections, /fleet/robot_status, /car/broadcast, /drone/help_ack
  out  /drone/cmd_vel, /drone/help_request, /drone/decision (every decision, for viz.py)

It flies above the obstacles (run_fleet.py spawns it higher than the walls), straight to its waypoints.
Decisions run in a thread, so it keeps flying while it thinks; detections wait until the decision is made.
Parameter help_policy: never | threshold | voa."""

import threading
from types import SimpleNamespace

import numpy as np
from geometry_msgs.msg import Twist
from std_msgs.msg import String

from fleet_common import FleetNode, run

from voa.benchmark.episode import DroneLite, PARKED_TIMEOUT_TICKS
from voa.benchmark.policies import make_drone_planner
from voa.drone_task_planner import HELP_BOTH, SHARE_DATA


class RosDroneWorld:
    def __init__(self):
        self.t = 0
        self.drone_pos = None


class DroneExecutor(FleetNode):

    def __init__(self):
        super().__init__("drone_executor")
        self.declare_parameter("help_policy", "threshold")
        self.policy = policy = self.get_parameter("help_policy").value
        self.world = RosDroneWorld()
        self.drone = DroneLite(self.cfg, make_drone_planner(self.cfg, policy, self.seed + 2), True, self.obstacles, self.covered)
        self.yaw = 0.0
        self.bc = None                     # the car's last broadcast
        self.started = self.finished = False
        self.thinking = False
        self.waypoints = []                # what it flies while it thinks
        self.waiting = []                  # detections that arrived while it was thinking
        self.asked = None                  # (time, POIs) of an unanswered help request
        self.parked_since = None
        self.speed = self.cfg.drone_speed / self.cfg.tick_s                 # cells per second
        self.cmd = self.create_publisher(Twist, "/drone/cmd_vel", 10)
        self._pubs["/drone/decision"] = self.create_publisher(String, "/drone/decision", 10)     # here, because think() is a thread
        self.listen_pose("/drone/odom", self.odom)
        for s in self.cfg.drone_sensors:
            self.listen(f"/drone/{s.name}_detections", lambda m, name=s.name: self.waiting.append((np.array(m["at"]), {name: [tuple(c) for c in m["cells"]]})))
        self.listen("/fleet/robot_status", self.status)
        self.listen("/car/broadcast", self.broadcast)
        self.listen("/drone/help_ack", self.ack)
        self.create_timer(0.05, self.step)
        self.get_logger().info(f"help policy: {policy}")

    def odom(self, pos, yaw):
        self.world.drone_pos, self.yaw = pos, yaw

    def status(self, m):
        self.world.t, self.started, self.finished = int(m["tick"]), m["started"], m["finished"]

    def broadcast(self, m):
        self.bc = {**m, "est": np.array(m["est"]), "belief": np.array(m["belief"]), "rescued_cells": [tuple(c) for c in m["rescued_cells"]]}

    # ----------------
    def step(self):
        if self.world.drone_pos is None or self.bc is None or not self.started or self.finished:
            self.fly(None)
            return
        d = self.drone
        if not self.thinking:
            while self.waiting:
                at, seen = self.waiting.pop(0)
                d.sense(SimpleNamespace(drone_pos=at), seen, self.bc["rescued_cells"])     # from where it was then
            helping = d.action is not None and d.action.is_help
            due = d.needs_decision or (not helping and self.world.t - d.last_decision_t >= self.cfg.drone_macro_ticks)
            if due:
                self.waypoints, self.thinking = list(d.waypoints), True
                threading.Thread(target=self.think, args=(self.bc,), daemon=True).start()
        helping = not self.thinking and d.action is not None and d.action.is_help
        if helping:
            self.fly(self.bc["est"])
            self.try_help()
            return
        wps = self.waypoints if self.thinking else d.waypoints
        while wps and np.hypot(*(np.asarray(wps[0]) - self.world.drone_pos)) < 0.3:
            wps.pop(0)
        if not wps and not self.thinking:
            d.needs_decision = True
        self.fly(np.asarray(wps[0]) if wps else None)

    def think(self, bc):
        d = self.drone
        try:
            d.maybe_decide(self.world, bc)
            info = d.planner.last_info
            self.get_logger().info(f"tick {self.world.t}: {d.action} in {d.decision_s[-1]:.2f} s"
                                   + (f"  VOA {[(k, n, round(v), round(se)) for k, n, v, se in info['voa']]} vs L_H {info.get('base_utility', 0):.0f}"
                                      if info.get("voa") else ""))
            self.report(bc, info)
        except Exception as e:                                    # a crash in a thread would be silent
            self.get_logger().error(f"decision failed: {e!r}")
            d.needs_decision = True
        self.parked_since = None
        self.thinking = False

    def report(self, bc, info):
        """The decision and its reasons, for RViz."""
        d, a = self.drone, self.drone.action
        view = d.view(self.world, bc)
        base = getattr(d.planner, "base", d.planner)
        self.send("/drone/decision", {
            "tick": self.world.t, "policy": self.policy, "kind": a.kind, "target": a.target, "seconds": float(d.decision_s[-1]),
            "waypoints": [[float(x), float(y)] for x, y in d.waypoints], "pois": [[int(i), int(j)] for i, j in d.planner.unsent_pois(view)],
            "drift": float(base.drift_estimate(view)), "cooldown": bool(info.get("cooldown", False)),
            "voa": [[k, int(n), float(v), float(se)] for k, n, v, se in info.get("voa") or []],
            "l_h": float(info.get("base_utility", 0.0)), "flight_cost": float(info.get("flight_cost", 0.0)),
            "margin": self.cfg.voa_margin_to_choose, "z": self.cfg.voa_confidence_z})

    def try_help(self):
        """Ask the referee's radio twice a second; give up if parked at the car's broadcast position for too long."""
        d, now = self.drone, self.now_s()
        if np.hypot(*(self.bc["est"] - self.world.drone_pos)) < 0.5:
            self.parked_since = self.parked_since or now
            if now - self.parked_since > PARKED_TIMEOUT_TICKS * self.cfg.tick_s:
                d.action, d.needs_decision, self.asked = None, True, None
                return
        if self.asked is not None and now - self.asked[0] < 0.5:
            return
        kind = d.action.kind
        cells = d.planner.unsent_pois(d.view(self.world, self.bc)) if kind in (SHARE_DATA, HELP_BOTH) else []
        pois = [[i, j, float(d.belief.p[i, j])] for i, j in cells]
        self.asked = (now, pois)
        self.send("/drone/help_request", {"kind": kind, "pois": pois})

    def ack(self, m):
        if not m["delivered"] or self.asked is None:
            return
        d = self.drone
        for i, j, p in self.asked[1]:
            d.sent_pois.add((i, j))
            d.sent_poi_p[(i, j)] = p
        if d.action is not None and d.action.kind != SHARE_DATA:
            self.bc["dist_since_loc"] = 0.0                       # until the car's next broadcast says so
        d.action, d.needs_decision, self.asked = None, True, None

    def fly(self, target):
        """Straight to target (cells) at the drone's speed; None = hover (the plugin keeps the last command)."""
        t = Twist()
        if target is not None:
            v = target - self.world.drone_pos
            n = float(np.hypot(*v))
            if n > 0.05:
                v = v / n * min(self.speed, 2.0 * n) * self.cfg.cell_size
                c, s = np.cos(self.yaw), np.sin(self.yaw)         # the plugin takes velocities in the body frame
                t.linear.x, t.linear.y = float(c * v[0] + s * v[1]), float(-s * v[0] + c * v[1])
        self.cmd.publish(t)


if __name__ == "__main__":
    run(DroneExecutor)
