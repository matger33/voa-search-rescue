#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from sensor_msgs.msg import Image
import numpy as np
import math

class DroneFrontierExplorer(Node):
    def __init__(self):
        super().__init__('drone_frontier_explorer')
        
        self.set_parameters([rclpy.parameter.Parameter('use_sim_time', rclpy.Parameter.Type.BOOL, True)])
        
        # Publishers & Subscribers
        self.cmd_vel_pub = self.create_publisher(Twist, '/drone/cmd_vel', 10)
        self.map_sub = self.create_subscription(OccupancyGrid, '/map', self.map_callback, 10)
        self.odom_sub = self.create_subscription(Odometry, '/drone/odom', self.odom_callback, 10)
        self.depth_sub = self.create_subscription(Image, '/drone/depth_camera/image_raw', self.depth_callback, 10)
        
        self.timer = self.create_timer(0.1, self.control_loop)
        
        # State variables
        self.drone_x = 0.0
        self.drone_y = 0.0
        self.drone_yaw = 0.0
        self.map_data = None
        self.map_info = None
        self.obstacle_detected = False
        self.target_goal = None
        self.log_counter = 0

        self.get_logger().info('Drone Intelligent Frontier Explorer Started! Listening to /map...')

    def odom_callback(self, msg):
        self.drone_x = msg.pose.pose.position.x
        self.drone_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
        self.drone_yaw = math.atan2(siny_cosp, cosy_cosp)

    def depth_callback(self, msg):
        try:
            depth_array = np.frombuffer(msg.data, dtype=np.float32).reshape((msg.height, msg.width))
            upper_half = depth_array[0:int(msg.height * 0.6), :]
            valid_depths = upper_half[np.isfinite(upper_half)]
            self.obstacle_detected = (len(valid_depths) > 0 and np.min(valid_depths) < 1.0)
        except Exception:
            pass

    def map_callback(self, msg):
        self.map_data = np.array(msg.data, dtype=np.int8).reshape((msg.info.height, msg.info.width))
        self.map_info = msg.info

    def find_best_frontier(self):
        if self.map_data is None or self.map_info is None:
            return None

        height, width = self.map_data.shape
        res = self.map_info.resolution
        origin_x = self.map_info.origin.position.x
        origin_y = self.map_info.origin.position.y

        frontiers = []
        # Scan occupancy grid for free cells (0) adjacent to unknown cells (-1)
        for y in range(1, height - 1, 2):
            for x in range(1, width - 1, 2):
                if self.map_data[y, x] == 0:  # Free cell
                    # Check 4-neighbors for unknown space
                    if (self.map_data[y+1, x] == -1 or self.map_data[y-1, x] == -1 or
                        self.map_data[y, x+1] == -1 or self.map_data[y, x-1] == -1):
                        
                        world_x = origin_x + (x + 0.5) * res
                        world_y = origin_y + (y + 0.5) * res
                        dist = math.hypot(world_x - self.drone_x, world_y - self.drone_y)
                        
                        # Filter frontiers that are too close or too far
                        if 1.0 < dist < 15.0:
                            frontiers.append((dist, world_x, world_y))

        if not frontiers:
            return None

        # Sort by distance and pick the closest valid frontier goal
        frontiers.sort(key=lambda f: f[0])
        return (frontiers[0][1], frontiers[0][2])

    def control_loop(self):
        msg = Twist()

        # Emergency obstacle avoidance override
        if self.obstacle_detected:
            msg.linear.x = 0.0
            msg.angular.z = 0.6
            self.cmd_vel_pub.publish(msg)
            return

        # Find or update frontier goal every loop
        self.target_goal = self.find_best_frontier()

        if self.target_goal is not None:
            gx, gy = self.target_goal
            dx = gx - self.drone_x
            dy = gy - self.drone_y
            target_angle = math.atan2(dy, dx)
            angle_diff = target_angle - self.drone_yaw

            # Normalize angle difference to [-pi, pi]
            while angle_diff > math.pi: angle_diff -= 2 * math.pi
            while angle_diff < -math.pi: angle_diff += 2 * math.pi

            if abs(angle_diff) > 0.3:
                # Rotate towards the target frontier
                msg.linear.x = 0.05
                msg.angular.z = 0.5 if angle_diff > 0 else -0.5
                status = f"Turning towards Frontier Goal ({gx:.1f}, {gy:.1f})"
            else:
                # Fly towards frontier goal
                msg.linear.x = 0.35
                msg.angular.z = 0.5 * angle_diff
                status = f"Navigating to Frontier Goal ({gx:.1f}, {gy:.1f})"
        else:
            # Fallback search if no frontier is currently visible in map
            msg.linear.x = 0.2
            msg.angular.z = 0.3
            status = "No active frontier found -> Searching for map edge"

        self.cmd_vel_pub.publish(msg)

        self.log_counter += 1
        if self.log_counter >= 20:
            self.get_logger().info(f'[Drone Frontier Explorer] {status}')
            self.log_counter = 0

def main(args=None):
    rclpy.init(args=args)
    explorer = DroneFrontierExplorer()
    try:
        rclpy.spin(explorer)
    except KeyboardInterrupt:
        pass
    explorer.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
