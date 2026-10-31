import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
import xacro

def generate_launch_description():
    pkg_path = get_package_share_directory('articubot_one')
    xacro_file = os.path.join(pkg_path, 'description', 'drone.xacro')
    
    # Process xacro
    robot_description_config = xacro.process_file(xacro_file).toxml()
    
    # Robot State Publisher inside 'drone' namespace
    rsp_drone = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='drone',
        output='screen',
        parameters=[{
            'robot_description': robot_description_config,
            'use_sim_time': True,
            'frame_prefix': 'drone/'
        }]
    )

    # Spawn Entity in Gazebo at (x=0, y=2, z=0.5)
    spawn_drone = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-topic', '/drone/robot_description',
            '-entity', 'my_drone',
            '-x', '0.0',
            '-y', '2.0',
            '-z', '0.5'
        ],
        output='screen'
    )

    return LaunchDescription([
        rsp_drone,
        spawn_drone
    ])
