#!/usr/bin/env python3
"""The referee: the only node (with fake_detector.py) that knows the truth.

  in   /odom, /drone/odom       true poses from Gazebo
       /car/ready               the car's Nav2 is up: the episode starts
       /drone/help_request      {"kind": SHARE_DATA | HELP_LOC | HELP_BOTH, "pois": [[i, j, p], ...]}
  out  /fleet/robot_status      10 Hz: {"tick", "started", "finished", "J", "rescued", "car", "car_yaw", "drone"} (car, drone: true cells)
       /fleet/rescue            {"cell": [i, j], "tick"}
       /car/help                {"loc": bool, "pois": [...]}: only if the TRUE distance is within r_comm
       /drone/help_ack          {"delivered": bool}

Rescue: the car's true cell is a waiting victim's cell; the disc disappears from Gazebo.
At the end it prints J and writes everything to voa/logs/episode_<time>.json."""

import datetime
import json

import numpy as np
from gazebo_msgs.srv import DeleteEntity

from fleet_common import ROOT, FleetNode, run

from voa.drone_task_planner import HELP_BOTH, HELP_LOC


class Referee(FleetNode):

    def __init__(self):
        super().__init__("referee")
        self.victims = [tuple(d["cell"]) for d in self.layout["discs"]]
        self.rescued_at = {}                      # cell -> time in ticks (continuous)
        self.car = self.drone = None
        self.t0 = None
        self.finished = False
        self.car_yaw = 0.0
        self.log = {"layout": {k: self.layout.get(k) for k in ("level", "seed", "tiles", "drone_far")}, "helps": [], "path": []}
        self.listen_pose("/odom", self.car_odom)
        self.listen_pose("/drone/odom", lambda p, yaw: setattr(self, "drone", p))
        self.listen("/car/ready", self.start)
        self.listen("/drone/help_request", self.help)
        self.listen("/car/broadcast", lambda m: setattr(self, "est", m["est"]))
        self.est = None
        self.delete = self.create_client(DeleteEntity, "/delete_entity")
        self.create_timer(0.1, self.step)
        self.create_timer(self.cfg.tick_s, self.record)

    def car_odom(self, pos, yaw):
        self.car, self.car_yaw = pos, yaw

    def start(self, _):
        if self.t0 is None and self.car is not None and self.drone is not None:
            self.t0 = self.now_s()
            self.get_logger().info(f"Episode started: {len(self.victims)} victims, {self.cfg.t_max} ticks of {self.cfg.tick_s} s")

    def ticks(self) -> float:
        return 0.0 if self.t0 is None else (self.now_s() - self.t0) / self.cfg.tick_s

    def J(self) -> float:
        now = min(self.ticks(), self.cfg.t_max)
        return sum(self.rescued_at.values()) + now * (len(self.victims) - len(self.rescued_at))

    def step(self):
        if self.car is None or self.drone is None:
            return
        if self.t0 is not None and not self.finished:
            cell = tuple(int(v) for v in np.floor(self.car))
            if cell in self.victims and cell not in self.rescued_at:
                self.rescued_at[cell] = self.ticks()
                self.get_logger().info(f"RESCUED {cell} at tick {self.ticks():.0f} ({len(self.rescued_at)}/{len(self.victims)})")
                self.send("/fleet/rescue", {"cell": cell, "tick": self.ticks()})
                self.delete.call_async(DeleteEntity.Request(name=f"disc_{self.victims.index(cell)}"))
            if self.ticks() >= self.cfg.t_max or len(self.rescued_at) == len(self.victims):
                self.finish()
        self.send("/fleet/robot_status", {
            "tick": self.ticks(), "started": self.t0 is not None, "finished": self.finished, "J": self.J(),
            "rescued": list(self.rescued_at), "car": self.car.tolist(), "car_yaw": self.car_yaw, "drone": self.drone.tolist()})

    def help(self, m):
        ok = self.t0 is not None and not self.finished and float(np.hypot(*(self.car - self.drone))) <= self.cfg.r_comm
        if ok:
            self.send("/car/help", {"loc": m["kind"] in (HELP_LOC, HELP_BOTH), "pois": m["pois"]})
            error = None if self.est is None else float(np.hypot(*(np.array(self.est) - self.car)))
            self.log["helps"].append({"tick": self.ticks(), "kind": m["kind"], "pois": m["pois"], "car_error": error})
            self.get_logger().info(f"HELP {m['kind']} with {len(m['pois'])} POIs at tick {self.ticks():.0f} (car error {error} cells)")
        self.send("/drone/help_ack", {"delivered": ok})

    def record(self):
        if self.t0 is not None and not self.finished:
            self.log["path"].append([round(self.ticks(), 2), *np.round(self.car, 2).tolist(), *(np.round(self.est, 2).tolist() if self.est else [None, None]),
                                     *np.round(self.drone, 2).tolist()])

    def finish(self):
        J, self.finished = self.J(), True
        self.log.update(J=J, rescued=[[*c, t] for c, t in self.rescued_at.items()], victims=self.victims, ticks=self.ticks())
        d = ROOT / "voa" / "logs"
        d.mkdir(exist_ok=True)
        p = d / f"episode_{datetime.datetime.now():%Y%m%d-%H%M%S}.json"
        p.write_text(json.dumps(self.log))
        self.get_logger().info(f"EPISODE FINISHED: J = {J:.0f}, rescued {len(self.rescued_at)}/{len(self.victims)}, "
                               f"{len(self.log['helps'])} helps. Log: {p}")


if __name__ == "__main__":
    run(Referee)
