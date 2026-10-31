import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_share = get_package_share_directory('articubot_one')
    src_desc_path = os.path.expanduser('~/dev_ws/src/articubot_one/description')

    # Search candidates for drone description file
    candidates = [
        os.path.join(pkg_share, 'description', 'drone.urdf.xacro'),
        os.path.join(pkg_share, 'description', 'drone.urdf'),
        os.path.join(src_desc_path, 'drone.urdf.xacro'),
        os.path.join(src_desc_path, 'drone.urdf'),
        os.path.join(pkg_share, 'description', 'robot.urdf.xacro'),
        os.path.join(src_desc_path, 'robot.urdf.xacro')
    ]

    xacro_file = None
    for candidate in candidates:
        if os.path.exists(candidate):
            xacro_file = candidate
            break

    if not xacro_file:
        raise RuntimeError(f"Could not find drone URDF/XACRO file in any of: {candidates}")

    robot_description_config = xacro.process_file(xacro_file).toxml()

    return LaunchDescription([
        # 1. Drone Robot State Publisher (Namespace: /drone)
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            namespace='drone',
            output='screen',
            parameters=[{
                'robot_description': robot_description_config,
                'use_sim_time': True
            }]
        ),
        # 2. Spawn Drone Entity at position offset (x=0.0, y=2.0, z=0.5)
        Node(
            package='gazebo_ros',
            executable='spawn_entity.py',
            arguments=[
                '-entity', 'my_drone',
                '-string', robot_description_config,
                '-x', '0.0',
                '-y', '2.0',
                '-z', '0.5'
            ],
            output='screen'
        ),
        # 3. Static Transform Linker: map -> drone/odom
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            arguments=['0', '0', '0', '0', '0', '0', 'map', 'drone/odom'],
            output='screen'
        )
    ])
