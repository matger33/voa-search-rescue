#!/usr/bin/env python3
"""What RViz shows of a live episode (run_fleet.py --rviz). It only listens: the robots never read its topics.

  in   /fleet/robot_status, /car/broadcast, /drone/decision, /car/help, /drone/look, the drone's two cameras
  out  /viz/markers    MarkerArray on the SLAM map: victims, beliefs, POIs, paths, radio range, where the drone is going
       /viz/decision   Image: the drone's last decision, with the VOA of every kind of help
       /viz/drone_camera  Image: what the drone looks at: the ground, or under a roof while it is down (INSPECT)
       TF map -> drone/odom (Gazebo's drone odometry is its true pose, so the two are the same)

The markers show the TRUTH too (victims, the car's real position), which the robots don't know."""

import numpy as np
from geometry_msgs.msg import Point, TransformStamped
from PIL import Image as Picture
from PIL import ImageDraw, ImageFont
from sensor_msgs.msg import Image
from std_msgs.msg import ColorRGBA
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from fleet_common import FleetNode, run

from voa.roofs import roof_sites
from voa.sensors import SensorSuite, sensor_config

RED, GREEN, BLUE, SKY = (0.9, 0.1, 0.1), (0.1, 0.7, 0.2), (0.12, 0.4, 0.9), (0.3, 0.75, 1.0)
ORANGE, PURPLE, BLACK = (1.0, 0.55, 0.0), (0.6, 0.2, 0.8), (0.1, 0.1, 0.1)
HELP_NAMES = {"HELP_LOC": "Position fix", "SHARE_DATA": "Share victims", "HELP_BOTH": "Both"}
BELIEF_MIN = 0.1                              # the car's belief is drawn from this probability up
HELP_FLASH_TICKS = 4
W, H = 760, 560                               # the decision panel (pixels)


def action_text(kind, target, n_pois) -> str:
    if kind == "EXPLORE":
        return f"Searching region {target}"
    if kind == "INSPECT":
        return f"Looking under a roof (opening {target})"
    return "Going to help: " + HELP_NAMES.get(kind, kind).lower() + (f" ({n_pois})" if n_pois else "")


def draw_panel(status, decision, history, cfg, car_error, n_helps, policy_text) -> Picture.Image:
    """The drone's decision as a picture. A help wins if its VOA minus z standard errors beats L_H, what it costs."""
    img = Picture.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    font = {s: ImageFont.truetype("DejaVuSans.ttf", s) for s in (15, 17, 26)}
    bold = {s: ImageFont.truetype("DejaVuSans-Bold.ttf", s) for s in (17, 26)}
    tick = 0 if status is None else min(int(status["tick"]), cfg.t_max)
    J, saved = (0, 0) if status is None else (status["J"], len(status["rescued"]))
    d.rectangle((0, 0, W, 40), fill="#22303c")
    d.text((14, 9), f"tick {tick}/{cfg.t_max}     J {J:.0f}     rescued {saved}/{cfg.n_victims}     helps {n_helps}", font=bold[17], fill="white")
    if status is not None and status["finished"]:
        d.text((14, 54), "Episode finished", font=bold[26], fill="#127a2b")
    elif decision is None:
        d.text((14, 54), "Waiting for the first decision", font=bold[26], fill="#555555")
    else:
        helping = decision["kind"] in HELP_NAMES
        d.text((14, 54), action_text(decision["kind"], decision["target"], len(decision["pois"]) if decision["kind"] != "HELP_LOC" else 0),
               font=bold[26], fill="#7a2bbf" if helping else "#c26a00")
        d.text((14, 90), f"decided at tick {decision['tick']} in {decision['seconds']:.1f} s"
               + (f"     car's position error {car_error:.1f} cells" if car_error is not None else ""), font=font[15], fill="#444444")
    y = 126
    options = (decision or {}).get("voa") or []
    if options:
        z, l_h = decision["z"], decision["l_h"] + decision["margin"] + decision["flight_cost"]
        lo = min([0.0, l_h] + [v - z * se for _, _, v, se in options])
        hi = max([1.0, l_h] + [v + z * se for _, _, v, se in options])
        x0, x1 = 190, W - 190
        px = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
        d.text((14, y), "Value of assistance: J saved if the drone helps now", font=bold[17], fill="black")
        y += 32
        top = y
        for kind, n, v, se in options:
            sure = v - z * se
            won = decision["kind"] == kind
            color = "#7a2bbf" if won else "#9db4c8"
            d.text((14, y + 6), HELP_NAMES.get(kind, kind) + (f" ({n})" if n else ""), font=bold[17] if won else font[17], fill="black")
            d.rectangle((min(px(0), px(v)), y + 4, max(px(0), px(v)), y + 28), fill=color)
            d.line((px(v - z * se), y + 16, px(v + z * se), y + 16), fill="black", width=2)
            d.line((px(sure), y + 7, px(sure), y + 25), fill="black", width=4)
            d.text((x1 + 14, y + 6), f"{sure:.0f} {'>' if sure > l_h else '<' if sure < l_h else '='} {l_h:.0f}" + ("  helps" if won else ""),
                   font=bold[17] if won else font[17], fill="#7a2bbf" if won else "#444444")
            y += 40
        d.line((px(0), top, px(0), y), fill="#888888", width=1)
        for k in range(top, y, 8):
            d.line((px(l_h), k, px(l_h), k + 4), fill="#c00000", width=3)
        d.text((14, y + 4), f"Bar: VOA.  Thick tick: VOA - {z:g} standard errors.  Red: L_H, what helping costs the search.", font=font[15], fill="#444444")
        y += 34
    else:
        d.text((14, y), policy_text(decision), font=font[17], fill="#444444")
        y += 50
    d.line((14, y, W - 14, y), fill="#cccccc")
    y += 8
    for line in list(history)[-max(1, (H - 62 - y) // 21):][::-1]:
        d.text((14, y), line, font=font[15], fill="#7a2bbf" if "help" in line else "#444444")
        y += 21
    x = 14
    for color, text in ((RED, "victim"), (GREEN, "rescued"), (BLUE, "car, its belief"), (SKY, "car's estimate"), (ORANGE, "drone, its finds"), (BLACK, "its plan"), (PURPLE, "help")):
        d.rectangle((x, H - 24, x + 12, H - 12), fill=tuple(int(255 * c) for c in color))
        d.text((x + 17, H - 27), text, font=font[15], fill="black")
        x += 34 + int(d.textlength(text, font=font[15]))
    return img


class Viz(FleetNode):

    def __init__(self):
        super().__init__("viz")
        self.victims = [tuple(v["cell"]) for v in self.layout["discs"]]
        self.state = self.car = self.decision = None
        self.history, self.trails = [], {"car": [], "drone": []}
        self.help_at, self.n_helps = None, 0
        self.look = {"low": False, "site": None}
        self.sites = roof_sites(self.cfg, self.covered, self.obstacles)
        self.suites = {}                          # each robot's camera: what it sees now
        for robot, cfgs in (("car", self.cfg.car_sensors), ("drone", self.cfg.drone_sensors)):
            if any(c.name == "camera" for c in cfgs):
                self.suites[robot] = SensorSuite([sensor_config(cfgs, "camera")], self.cfg.grid_w, self.cfg.grid_h)
                self.suites[robot].set_walls(None if self.obstacles is None or self.obstacles.open else self.obstacles.blocked)
        self.view = self.create_publisher(Image, "/viz/drone_camera", 1)
        self.create_subscription(Image, "/drone/camera/image_raw", lambda m: None if self.look["low"] else self.view.publish(m), 1)
        self.create_subscription(Image, "/drone/front_camera/image_raw", lambda m: self.view.publish(m) if self.look["low"] else None, 1)
        self.listen("/drone/look", lambda m: setattr(self, "look", m))
        self.markers = self.create_publisher(MarkerArray, "/viz/markers", 1)
        self.panel = self.create_publisher(Image, "/viz/decision", 1)
        self.listen("/fleet/robot_status", self.status)
        self.listen("/car/broadcast", lambda m: setattr(self, "car", m))
        self.listen("/drone/decision", self.decided)
        self.listen("/car/help", self.helped)
        self.tf = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = "map", "drone/odom"
        t.transform.rotation.w = 1.0
        self.tf.sendTransform(t)
        self.create_timer(0.2, self.draw_markers)
        self.create_timer(0.5, self.draw_decision)

    # ---------------- in ----------------
    def status(self, m):
        self.state = m
        for robot, trail in self.trails.items():
            if not trail or np.hypot(*np.subtract(trail[-1], m[robot])) > 0.2:
                trail.append(m[robot])

    def decided(self, m):
        self.decision = m
        self.history.append(f"tick {m['tick']}: " + action_text(m["kind"], m["target"], len(m["pois"]) if m["kind"] != "HELP_LOC" else 0))

    def helped(self, m):
        if self.state is not None:
            self.n_helps += 1
            self.help_at = (self.state["tick"], self.state["car"], len(m["pois"]))
            self.history.append(f"tick {int(self.state['tick'])}: the help reached the car")

    # ---------------- the map ----------------
    def point(self, cx, cy, z=0.0):
        x, y = self.cfg.to_meters(cx, cy)
        return Point(x=float(x), y=float(y), z=float(z))

    def marker(self, name, kind, color, alpha=1.0, size=(1.0, 1.0, 1.0), points=(), at=None, colors=(), text=""):
        m = Marker()
        m.header.frame_id, m.ns, m.type, m.text = "map", name, kind, text
        m.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=float(alpha))
        m.scale.x, m.scale.y, m.scale.z = (float(v) for v in size)
        m.pose.orientation.w = 1.0
        if at is not None:
            m.pose.position = at
        m.points, m.colors = list(points), list(colors)
        if at is None and not m.points:
            m.action = Marker.DELETE
        return m

    def cells(self, name, cells, color, alpha=0.9, z=0.03, size=0.4):
        s = size * self.cfg.cell_size
        return self.marker(name, Marker.CUBE_LIST, color, alpha, (s, s, 0.02), [self.point(i + 0.5, j + 0.5, z) for i, j in cells])

    def ring(self, name, center, radius, color, alpha, width):
        a = np.linspace(0, 2 * np.pi, 49)
        return self.marker(name, Marker.LINE_STRIP, color, alpha, (width, 1, 1),
                           [self.point(center[0] + radius * np.cos(t), center[1] + radius * np.sin(t), 0.06) for t in a])

    def seen_now(self, robot):
        """The cells the robot's camera sees now."""
        if robot not in self.suites or (robot == "drone" and self.look["low"]):
            k = self.look["site"]
            return [] if robot == "car" or k is None else list(zip(self.sites.sites[k].xs, self.sites.sites[k].ys))
        suite = self.suites[robot]
        cell = tuple(int(np.clip(np.floor(v), 0, n - 1)) for v, n in zip(self.state[robot], (self.cfg.grid_w, self.cfg.grid_h)))
        seen = suite.seen_from(cell, self.state["car_yaw"] if robot == "car" else 0.0)
        xs, ys, idx = suite._cells_around(cell)
        ok = suite.in_range[0, idx] if seen is None else (seen[0] & suite.in_range[0])[idx]
        if robot == "drone" and self.covered is not None:
            ok = ok & ~self.covered[xs, ys]
        return list(zip(xs[ok], ys[ok]))

    def draw_markers(self):
        if self.state is None:
            return
        s, out = self.state, []
        saved = [tuple(c) for c in s["rescued"]]
        for name, cells, color in (("victims", [v for v in self.victims if v not in saved], RED), ("rescued", saved, GREEN)):
            out.append(self.marker(name, Marker.SPHERE_LIST, color, 1.0, (0.28, 0.28, 0.05), [self.point(i + 0.5, j + 0.5, 0.05) for i, j in cells]))
        for robot, color in (("car", BLUE), ("drone", ORANGE)):
            out.append(self.cells(f"{robot} sees", self.seen_now(robot), color, 0.3, 0.02, 1.0))
            trail = self.trails[robot]
            out.append(self.marker(f"{robot} path", Marker.LINE_STRIP, color, 0.8, (0.04, 1, 1), [self.point(*p, 0.04) for p in trail] if len(trail) > 1 else ()))
            out.append(self.marker(f"{robot} name", Marker.TEXT_VIEW_FACING, color, 1.0, (1, 1, 0.3), at=self.point(s[robot][0], s[robot][1] + 0.9, 1.1), text=robot))
        out.append(self.ring("radio range", s["drone"], self.cfg.r_comm, ORANGE, 0.5, 0.03))
        if self.car is not None:
            est = self.car["est"]
            out.append(self.ring("car estimate", est, 0.45, SKY, 1.0, 0.05))
            out.append(self.marker("car error", Marker.LINE_LIST, SKY, 1.0, (0.05, 1, 1), [self.point(*s["car"], 0.3), self.point(*est, 0.06)]))
            b = np.array(self.car["belief"])
            where = np.argwhere(b > BELIEF_MIN)
            size = 0.95 * self.cfg.cell_size
            out.append(self.marker("car belief", Marker.CUBE_LIST, BLUE, 1.0, (size, size, 0.01), [self.point(i + 0.5, j + 0.5, 0.01) for i, j in where],
                                   colors=[ColorRGBA(r=BLUE[0], g=BLUE[1], b=BLUE[2], a=float(0.15 + 0.65 * b[i, j])) for i, j in where]))
        d = self.decision
        if d is not None:
            out.append(self.cells("drone finds", d["pois"], ORANGE))
            helping = d["kind"] in HELP_NAMES
            path = [s["drone"]] + ([self.car["est"]] if helping and self.car is not None else d["waypoints"])
            out.append(self.marker("drone plan", Marker.LINE_STRIP, PURPLE if helping else BLACK, 0.9, (0.05, 1, 1),
                                   [self.point(*p, 0.9) for p in path] if len(path) > 1 and not s["finished"] else ()))
        recent = self.help_at is not None and s["tick"] - self.help_at[0] < HELP_FLASH_TICKS
        out.append(self.ring("help", self.help_at[1], 1.2, PURPLE, 1.0, 0.12) if recent else self.marker("help", Marker.LINE_STRIP, PURPLE))
        out.append(self.marker("help text", Marker.TEXT_VIEW_FACING, PURPLE, 1.0, (1, 1, 0.45), text="HELP",
                               at=self.point(self.help_at[1][0], self.help_at[1][1] + 1.8, 1.2)) if recent else self.marker("help text", Marker.TEXT_VIEW_FACING, PURPLE))
        self.markers.publish(MarkerArray(markers=out))

    # ---------------- the panel ----------------
    def why_no_voa(self, decision) -> str:
        if decision is None:
            return ""
        if decision["policy"] == "never":
            return "This drone never helps: it only searches."
        if decision["policy"] == "threshold":
            return (f"Rule: help if the car's expected error > {self.cfg.help_d0:g} cells (now {decision['drift']:.1f})\n"
                    f"or there are {self.cfg.help_n0}+ victims to share (now {len(decision['pois'])}).")
        return "It helped a moment ago, so it only searches for now." if decision["cooldown"] else "It doesn't know where the car is yet."

    def draw_decision(self):
        error = None if self.state is None or self.car is None else float(np.hypot(*np.subtract(self.car["est"], self.state["car"])))
        img = draw_panel(self.state, self.decision, self.history, self.cfg, error, self.n_helps, self.why_no_voa)
        m = Image(height=H, width=W, encoding="rgb8", step=3 * W, data=img.tobytes())
        m.header.frame_id = "map"
        self.panel.publish(m)


if __name__ == "__main__":
    run(Viz)
