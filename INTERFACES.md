# INTERFACES

What each part of the fleet publishes and consumes. Facts verified on the running system; date each check.
Sections 1-2 are the recovered text of November 2026 (`/explore_node` is gone, replaced by the car executor); sections 3-4 describe the rebuild of 2026-12-22.

## 1. Conventions
- Units: meters, radians, seconds (SI, REP-103)
- Frames: REP-105, `map → odom → base_link`; the drone's frames are prefixed `drone/`
- All nodes run with `use_sim_time: true` in simulation
- Namespaces: car = none (`/`), drone = `/drone`
- Throughout this file we write the full node name

## 2. Car

### Topics

| Topic | Type | Publisher | Subscribers | Frame | Meaning |
|---|---|---|---|---|---|
| `/scan` | sensor_msgs/msg/LaserScan | Gazebo lidar plugin | `/slam_toolbox`, Nav2 costmaps | `laser_frame` (verify) | 360° lidar scan. Used by SLAM for the map and by Nav2 to avoid obstacles |
| `/odom` | nav_msgs/msg/Odometry | Gazebo drive plugin (verify: diff-drive or ros2_control) | Nav2 (controller, velocity smoother, bt_navigator) | `odom → base_link` | Car's position from wheel counting + its velocity. Nav2 uses the velocity part |
| `/cmd_vel` | geometry_msgs/msg/Twist | Nav2 (`/velocity_smoother`) | Gazebo drive plugin (verify) | - | Velocity command that actually moves the car |
| `/map` | nav_msgs/msg/OccupancyGrid | `/slam_toolbox` | Nav2 global costmap, RViz | `map` | Car's SLAM map (unknown / free / occupied cells). QoS transient local |
| `/global_costmap/costmap` | nav_msgs/msg/OccupancyGrid | Nav2 global costmap | `/explore_node` (verify name) | `map` | Map with costs (how bad it is to drive near walls). explore_lite finds frontiers in it |
| `/goal_pose` | geometry_msgs/msg/PoseStamped | RViz (2D Goal Pose button) | `/bt_navigator` | `map` | Manual goals for testing. No feedback or result |
| `/robot_description` | std_msgs/msg/String | `/robot_state_publisher` | spawn_entity (once at startup) | - | The car's URDF. QoS transient local |

### Actions

| Action | Type | Server | Clients | Meaning |
|---|---|---|---|---|
| `/navigate_to_pose` | nav2_msgs/action/NavigateToPose | `/bt_navigator` (Nav2) | `/explore_node` (later: car brain) | Send a goal (x, y, yaw in `map`), get feedback while driving and a result at the end (SUCCEEDED / ABORTED / CANCELED) |

### TF

| Parent → Child | Published by | Static / dynamic | Meaning |
|---|---|---|---|
| `map → odom` | `/slam_toolbox` | dynamic | SLAM's correction: how much the odometry drifted |
| `odom → base_link` | Gazebo drive plugin | dynamic | Odometry: where the car is by wheel counting |
| `base_link → laser_frame` (and other body links) | `/robot_state_publisher` | static (wheels: dynamic) | Where the lidar sits on the car |

### Nodes

| Node | Package | Role |
|---|---|---|
| `/robot_state_publisher` | robot_state_publisher | Publishes the car's URDF and its body TF. Started by `rsp.launch.py` |
| `/slam_toolbox` | slam_toolbox | Reads `/scan` + TF, publishes `/map` + TF `map → odom`. Started in `run_fleet.py` step 4 |
| Nav2 (`/bt_navigator`, `/planner_server`, `/controller_server`, `/behavior_server`, `/velocity_smoother`, ...) | nav2_bringup | Receives goals, plans a path, follows it by publishing `/cmd_vel`. Default params |
| Gazebo plugins | gazebo_ros | Lidar (publishes `/scan`), drive plugin (`/cmd_vel` → motion, publishes `/odom` + TF) |

## 3. Drone

Root link `drone/base_footprint`. Gravity is off; it flies straight at 2 m (above the 0.6 m walls). To look under a roof (INSPECT) it goes down to 0.15 m in front of the opening.
It has no collision shape, so the car and its lidar don't bump into it.

| Topic | Type | From → to | Meaning |
|---|---|---|---|
| `/drone/odom` | nav_msgs/Odometry | Gazebo planar_move → all | The drone's true pose (it doesn't drift) |
| `/drone/cmd_vel` | geometry_msgs/Twist | drone_executor → Gazebo | Velocity in the body frame. The plugin keeps the last command |
| `/gazebo/set_entity_state` | gazebo_msgs/srv/SetEntityState | drone_executor → Gazebo | Its height and direction during INSPECT (the motion plugin is planar) |
| `/drone/camera/image_raw`, `/drone/front_camera/image_raw` | sensor_msgs/Image | Gazebo → viz | Straight down / forward. Only with `--rviz` or `--cameras`; no robot uses them |

## 4. The fleet's nodes (`src/articubot_one/scripts/`)

All messages are JSON in `std_msgs/String`; cells are `[i, j]`, positions are continuous cell coordinates.

| Topic | From → to | Content |
|---|---|---|
| `/car/ready` | car_executor → referee | Nav2 is up: start the episode |
| `/fleet/robot_status` | referee → all, 10 Hz | tick, started, finished, J, rescued cells, true positions. Executors use only the clock and the flags |
| `/fleet/rescue` | referee → car_executor | cell, tick |
| `/car/<sensor>_detections`, `/drone/<sensor>_detections` | fake_detector → executors, once per tick | detections, as offsets from the robot; for cameras also which cells they saw at all (`seen`: field of view, walls). `/drone/look_detections`: under a roof. Replace this node to use a real detector |
| `/car/broadcast` | car_executor → drone_executor, 2 Hz | estimated position, heading, rescued cells, distance since LOC, belief, own pose std |
| `/drone/help_request` | drone_executor → referee | kind, POIs with probabilities |
| `/car/help`, `/drone/help_ack` | referee → car / drone | the help, only if the TRUE distance is within r_comm |
| `/car/belief` | car_executor → RViz | OccupancyGrid |
| `/drone/look` | drone_executor → fake_detector, viz | INSPECT: is it down, and which roof opening does it look into |
| `/drone/decision` | drone_executor → viz | every decision and its reasons: action, waypoints, unsent POIs, VOA and standard error per help, L_H |
| `/viz/markers`, `/viz/decision`, `/viz/drone_camera` | viz → RViz | MarkerArray and Images (the camera the drone looks through now). `viz.py` runs only with `--rviz`, also publishes TF `map → drone/odom`, and no robot reads it |

Parameters of every node: `layout` (path), `config` (JSON of Config changes), `seed`; drone_executor also `help_policy`; car_executor also `truth_sigma` (the real drift, if different from `sigma_odo`).
