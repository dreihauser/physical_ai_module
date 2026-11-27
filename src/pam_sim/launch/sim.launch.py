"""評価シナリオ: Gazebo + 新機体モデル + 経路追従（障害物を知らない）+ Physical AI モジュール + 採点。

  ros2 launch pam_sim sim.launch.py                     ヘッドレスで 1 回走って results/ に採点結果
  ros2 launch pam_sim sim.launch.py gui:=true rviz:=true
  ros2 launch pam_sim sim.launch.py bypass:=true        モジュールを素通し（比較用: 何もしないとどうなるか）
  ros2 launch pam_sim sim.launch.py use_camera:=false   LiDAR だけで判断
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription, OpaqueFunction,
                            RegisterEventHandler, TimerAction)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from pam_sim.world_gen import generate

ROBOT = 'pam_robot'


def setup(context):
    lc = lambda k: LaunchConfiguration(k).perform(context)  # noqa: E731
    share = get_package_share_directory('pam_sim')
    gz = get_package_share_directory('gazebo_ros')
    pam = get_package_share_directory('physical_ai_module')
    scen_file = lc('scenario') or os.path.join(share, 'config', 'scenarios.yaml')
    scen = yaml.safe_load(open(scen_file))
    fast = lc('fast') == 'true'
    wf = tempfile.NamedTemporaryFile('w', suffix='.world', delete=False)
    wf.write(generate(scen, fast, os.path.join(share, 'models')))
    wf.close()
    gz_params = tempfile.NamedTemporaryFile('w', suffix='_gz.yaml', delete=False)
    yaml.safe_dump({'gazebo': {'ros__parameters': {'publish_rate': 200.0}}}, gz_params)
    gz_params.close()
    urdf = open(os.path.join(share, 'urdf', 'pam_robot.urdf')).read()
    c = scen['course']
    sim = {'use_sim_time': True}

    module_params = [lc('params_file') or os.path.join(pam, 'config', 'physical_ai.yaml'),
                     os.path.join(share, 'config', 'physical_ai_sim.yaml'),
                     {**sim, 'bypass': lc('bypass') == 'true', 'use_camera': lc('use_camera') == 'true',
                      'use_cloud': lc('use_cloud') == 'true'}]
    module = Node(package='physical_ai_module', executable='physical_ai_node', name='physical_ai', output='screen',
                  parameters=module_params,
                  remappings=[('scan', '/scan'), ('points', '/points'), ('image', '/camera/image_raw'),
                              ('camera_info', '/camera/camera_info'), ('odom', '/odom'),
                              ('cmd_vel_in', '/cmd_vel_nominal'), ('cmd_vel_out', '/cmd_vel')])
    follower = Node(package='pam_sim', executable='route_follower', output='screen',
                    parameters=[{**sim, 'robot_entity': ROBOT, 'goal_x': float(c['goal_x']) + 1.0,
                                 'speed': float(c['speed'])}])
    director = Node(package='pam_sim', executable='director', output='screen',
                    parameters=[{**sim, 'robot_entity': ROBOT, 'scenario_file': scen_file}])
    tag = lc('tag') or ('bypass' if lc('bypass') == 'true' else ('lidar_only' if lc('use_camera') != 'true' else ''))
    evaluator = Node(package='pam_sim', executable='evaluator', output='screen',
                     parameters=[{**sim, 'robot_entity': ROBOT, 'scenario_file': scen_file,
                                  'result_dir': lc('result_dir'), 'tag': tag}])
    return [
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(gz, 'launch', 'gzserver.launch.py')),
                                 launch_arguments={'world': wf.name, 'params_file': gz_params.name,
                                                   'verbose': 'false'}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(gz, 'launch', 'gzclient.launch.py')),
                                 condition=IfCondition(LaunchConfiguration('gui'))),
        Node(package='robot_state_publisher', executable='robot_state_publisher', output='screen',
             parameters=[{**sim, 'robot_description': urdf}]),
        Node(package='gazebo_ros', executable='spawn_entity.py', output='screen',
             arguments=['-entity', ROBOT, '-topic', 'robot_description', '-x', '0', '-y', '0', '-z', '0.02',
                        '-timeout', '120']),
        module,
        Node(package='rviz2', executable='rviz2', output='screen', condition=IfCondition(LaunchConfiguration('rviz')),
             arguments=['-d', os.path.join(share, 'config', 'pam.rviz')], parameters=[sim]),
        # 物理・センサー・検出モデルが落ち着いてから走り出す
        TimerAction(period=float(lc('start_delay')), actions=[follower, director, evaluator]),
        RegisterEventHandler(OnProcessExit(target_action=evaluator, on_exit=[EmitEvent(event=Shutdown())])),
    ]


def generate_launch_description():
    args = [('gui', 'false'), ('rviz', 'false'), ('fast', 'false'), ('bypass', 'false'), ('use_camera', 'true'),
            ('use_cloud', 'true'), ('scenario', ''), ('params_file', ''), ('result_dir', '/ws/results'),
            ('tag', ''), ('start_delay', '12.0')]
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in args] + [OpaqueFunction(function=setup)])
