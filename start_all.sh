#!/bin/bash

# ==============================================================================
# ROS 2 Humble Multi-Robot Exploration (Ground Bot + Drone) Master Script
# ==============================================================================

# 1. Source ROS 2 environment
source /opt/ros/humble/setup.bash
if [ -f ~/dev_ws/install/setup.bash ]; then
  source ~/dev_ws/install/setup.bash
fi

echo "=========================================="
echo "1. Performing clean shutdown of previous processes..."
echo "=========================================="

pkill -9 -f gzserver 2>/dev/null
pkill -9 -f gzclient 2>/dev/null
pkill -9 -f robot_state_publisher 2>/dev/null
pkill -9 -f spawn_entity.py 2>/dev/null
pkill -9 -f explore 2>/dev/null
pkill -9 -f rviz2 2>/dev/null
pkill -9 -f drone_explorer 2>/dev/null
ros2 daemon stop 2>/dev/null

sleep 3
ros2 daemon start
sleep 1

echo ">> Cleanup complete! Starting Gazebo simulation..."
echo "=========================================="

export GAZEBO_MODEL_DATABASE_URI=""

# ------------------------------------------------------------------------------
# Step 2: Launch Gazebo Simulation & Ground Robot (my_bot)
# ------------------------------------------------------------------------------
echo "2. Launching Gazebo & Ground Robot (my_bot)..."
gnome-terminal --tab --title="1. Gazebo" -- bash -c "
  cd ~/dev_ws && source install/setup.bash && \
  ros2 launch articubot_one launch_sim.launch.py world:=/home/matan/dev_ws/src/articubot_one/worlds/obstacles.world use_sim_time:=true; \
  exec bash"

# ------------------------------------------------------------------------------
# Step 3: Wait for Gazebo & Unpause Simulation via Native Gazebo CLI + ROS
# ------------------------------------------------------------------------------
echo "Waiting for Gazebo factory service (/spawn_entity)..."

until ros2 service list 2>/dev/null | grep -q "/spawn_entity"; do
  sleep 1
done

echo ">> Gazebo factory ready! Force-unpausing Gazebo engine..."

# Native Gazebo CLI unpause to break deadlock instantly without waiting for ROS middleware
gz world -p 0 2>/dev/null || true
timeout 2 ros2 service call /unpause_physics std_srvs/srv/Empty {} >/dev/null 2>&1 || true

echo "Waiting for Ground Robot controllers (/controller_manager)..."
until ros2 service list 2>/dev/null | grep -q "/controller_manager/list_controllers"; do
  gz world -p 0 2>/dev/null || true
  timeout 2 ros2 service call /unpause_physics std_srvs/srv/Empty {} >/dev/null 2>&1 || true
  sleep 1
done

echo ">> Ground Robot fully initialized!"
sleep 2

# ------------------------------------------------------------------------------
# Step 4: Spawn Drone & Start Drone Explorer
# ------------------------------------------------------------------------------
echo "3. Spawning Drone and launching Drone Autonomous Exploration..."
gnome-terminal --tab --title="Drone & Explorer" -- bash -c "
  cd ~/dev_ws && source install/setup.bash && \
  ros2 launch articubot_one spawn_drone.launch.py & \
  sleep 4 && \
  python3 ~/dev_ws/src/articubot_one/scripts/drone_explorer.py; \
  exec bash"

sleep 3

# ------------------------------------------------------------------------------
# Step 5: Launch SLAM Toolbox
# ------------------------------------------------------------------------------
echo "4. Starting SLAM Toolbox..."
gnome-terminal --tab --title="2. SLAM" -- bash -c "
  cd ~/dev_ws && source install/setup.bash && \
  ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true; \
  exec bash"

sleep 4

# ------------------------------------------------------------------------------
# Step 6: Launch Nav2 Navigation Stack
# ------------------------------------------------------------------------------
echo "5. Starting Nav2 Navigation..."
gnome-terminal --tab --title="3. Nav2" -- bash -c "
  cd ~/dev_ws && source install/setup.bash && \
  ros2 launch nav2_bringup navigation_launch.py use_sim_time:=true; \
  exec bash"

sleep 5

# ------------------------------------------------------------------------------
# Step 7: Launch Explore Lite Node
# ------------------------------------------------------------------------------
echo "6. Starting Explore Lite Node..."
gnome-terminal --tab --title="4. Explore" -- bash -c "
  cd ~/dev_ws && source install/setup.bash && \
  ros2 run explore_lite explore --ros-args -p use_sim_time:=true -r costmap:=/global_costmap/costmap -r costmap_updates:=/global_costmap/costmap_updates; \
  exec bash"

sleep 2

# ------------------------------------------------------------------------------
# Step 8: Launch RViz2 Visualization
# ------------------------------------------------------------------------------
echo "7. Starting RViz2 Visualization..."
gnome-terminal --tab --title="5. RViz" -- bash -c "
  cd ~/dev_ws && source install/setup.bash && \
  ros2 run rviz2 rviz2 -d src/articubot_one/config/main.rviz --ros-args -p use_sim_time:=true; \
  exec bash"

echo "=========================================="
echo "Multi-Robot System launched successfully!"
echo "=========================================="
