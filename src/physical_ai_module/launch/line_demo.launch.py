"""動作確認: 真っすぐ進むだけの上位（line_driver）+ Physical AI モジュール。

  ros2 launch physical_ai_module line_demo.launch.py params_file:=.../turtlebot3_burger.yaml distance:=3.0
  dry_run:=true なら出力を /cmd_vel_dry に出す（モーターは動かない。判断だけ見る）
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    lc = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    out = '/cmd_vel_dry' if lc('dry_run') == 'true' else lc('cmd_vel_out')
    return [
        Node(package='physical_ai_module', executable='physical_ai_node', name='physical_ai', output='screen',
             parameters=[lc('params_file'), {'use_camera': lc('use_camera') == 'true'}],
             remappings=[('scan', lc('scan')), ('odom', lc('odom')), ('image', lc('image')),
                         ('camera_info', lc('camera_info')), ('cmd_vel_in', '/cmd_vel_line'),
                         ('cmd_vel_out', out)]),
        Node(package='physical_ai_module', executable='line_driver', output='screen',
             parameters=[{'speed': float(lc('speed')), 'distance': float(lc('distance')),
                          'time_limit': float(lc('time_limit'))}],
             remappings=[('cmd_vel', '/cmd_vel_line'), ('odom', lc('odom'))]),
    ]


def generate_launch_description():
    share = get_package_share_directory('physical_ai_module')
    args = [('params_file', os.path.join(share, 'config', 'physical_ai.yaml')), ('dry_run', 'false'),
            ('use_camera', 'false'), ('speed', '0.15'), ('distance', '3.0'), ('time_limit', '90.0'),
            ('scan', '/scan'), ('odom', '/odom'), ('image', '/camera/image_raw'),
            ('camera_info', '/camera/camera_info'), ('cmd_vel_out', '/cmd_vel')]
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args]
                             + [OpaqueFunction(function=setup)])
