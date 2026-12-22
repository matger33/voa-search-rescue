#!/usr/bin/env python3
"""Fake detections: the probabilistic sensor model on the true poses, once per tick (benchmark/truth_sim.py's detect).

  in   /fleet/robot_status
  out  /car/<sensor>_detections, /drone/<sensor>_detections   {"cells": [[di, dj], ...], "tick", "at"}: offsets from the
       robot's cell, and where the robot was then (like a stamped pose: it moves while the message is on its way)
Replace this node to use a real detector: same topics."""

import numpy as np

from fleet_common import FleetNode, run

from voa.benchmark.truth_sim import TruthWorld


class FakeDetector(FleetNode):

    def __init__(self):
        super().__init__("fake_detector")
        victims = [d["cell"] for d in self.layout["discs"]]
        self.world = TruthWorld(self.cfg, victims, (0, 0), (0, 0), self.seed, obstacles=self.obstacles, covered=self.covered)
        self.last = 0
        self.listen("/fleet/robot_status", self.status)

    def status(self, m):
        tick = int(m["tick"])
        if not m["started"] or m["finished"] or tick <= self.last:
            return
        self.last = tick
        w = self.world
        w.t, w.car_true, w.drone_pos = tick, np.array(m["car"]), np.array(m["drone"])
        for i, j in m["rescued"]:
            w.victim_grid[i, j] = False
        for robot in ("car", "drone"):
            for name, cells in w.detect(robot).items():
                self.send(f"/{robot}/{name}_detections", {"cells": cells, "tick": tick, "at": m[robot]})


if __name__ == "__main__":
    run(FakeDetector)
