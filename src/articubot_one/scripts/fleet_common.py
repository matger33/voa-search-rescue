"""Shared by the fleet's nodes: the voa import path, the layout, JSON topics, the clock.

The executors run the SAME robot logic as the offline benchmark (CarLite / DroneLite in voa/benchmark/episode.py):
beliefs, when to decide, help, rescues. Only motion, sensing and messages are ROS here."""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]              # dev_ws
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from std_msgs.msg import String  # noqa: E402

from voa.config import Config  # noqa: E402
from voa.make_world import obstacle_map_from_layout  # noqa: E402


class FleetNode(Node):
    """Parameters: layout (path of the layout JSON), config (JSON: Config fields to change), seed."""

    def __init__(self, name):
        super().__init__(name, parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        self.declare_parameter("layout", "")
        self.declare_parameter("config", "{}")
        self.declare_parameter("seed", 0)
        path = self.get_parameter("layout").value
        with open(path) as f:
            self.layout = json.load(f)
        self.cfg = Config.from_layout(path, **json.loads(self.get_parameter("config").value))
        self.seed = int(self.get_parameter("seed").value)
        self.obstacles = obstacle_map_from_layout(self.layout)
        self.covered = None
        if self.cfg.roofs_hide_from_drone and self.layout.get("covered_cells"):
            self.covered = np.zeros((self.cfg.grid_w, self.cfg.grid_h), dtype=bool)
            self.covered[tuple(np.array(self.layout["covered_cells"]).T)] = True
        self._pubs = {}

    def now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def send(self, topic: str, data: dict):
        if topic not in self._pubs:
            self._pubs[topic] = self.create_publisher(String, topic, 10)
        self._pubs[topic].publish(String(data=json.dumps(data)))

    def listen(self, topic: str, callback):
        self.create_subscription(String, topic, lambda m: callback(json.loads(m.data)), 10)

    def listen_pose(self, topic: str, callback):
        """callback(position in cell coordinates, yaw). Gazebo's odometry = the true world pose."""
        def cb(m):
            p, q = m.pose.pose.position, m.pose.pose.orientation
            yaw = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))
            callback(np.array(self.cfg.to_cell_coords(p.x, p.y)), float(yaw))
        self.create_subscription(Odometry, topic, cb, 10)


def seen_offsets(m):
    """The "seen" field of a detection message as a bool array (None = everything in range)."""
    return None if m.get("seen") is None else np.frombuffer(m["seen"].encode(), dtype=np.uint8) == ord("1")


def run(node_class):
    rclpy.init()
    node = node_class()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
