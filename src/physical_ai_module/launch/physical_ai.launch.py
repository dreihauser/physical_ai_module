"""Physical AI モジュール単体の起動。トピック名は引数で差し替える（どの構成にも挟める）。

  ros2 launch physical_ai_module physical_ai.launch.py \
      cmd_vel_in:=/cmd_vel_nav cmd_vel_out:=/cmd_vel scan:=/scan image:=/camera/image_raw
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

TOPICS = [
    ('scan', '/scan'),
    ('points', '/points'),
    ('image', '/camera/image_raw'),
    ('camera_info', '/camera/camera_info'),
    ('odom', '/odom'),
    ('cmd_vel_in', '/cmd_vel_in'),
    ('cmd_vel_out', '/cmd_vel'),
]


def generate_launch_description():
    share = get_package_share_directory('physical_ai_module')
    args = [DeclareLaunchArgument(k, default_value=v) for k, v in TOPICS]
    args += [
        DeclareLaunchArgument('params_file', default_value=os.path.join(share, 'config', 'physical_ai.yaml')),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('namespace', default_value=''),
    ]
    node = Node(
        package='physical_ai_module', executable='physical_ai_node', name='physical_ai',
        namespace=LaunchConfiguration('namespace'), output='screen',
        parameters=[LaunchConfiguration('params_file'), {'use_sim_time': LaunchConfiguration('use_sim_time')}],
        remappings=[(k, LaunchConfiguration(k)) for k, _ in TOPICS],
    )
    return LaunchDescription(args + [node])
