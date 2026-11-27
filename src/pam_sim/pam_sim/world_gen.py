"""シナリオ（YAML）から Gazebo のワールド（SDF）を作る。"""
import math

# 当たり判定の大きさ（評価でも使う）
RADIUS = {'cone': 0.19, 'person': 0.22, 'robot': 0.33, 'pole': 0.025}


def _mat(r, g, b):
    return (f'<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>'
            f'<specular>0.1 0.1 0.1 1</specular></material>')


def _box_link(name, x, y, z, sx, sy, sz, col):
    return (f'<link name="{name}"><pose>{x} {y} {z} 0 0 0</pose>'
            f'<collision name="c"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry></collision>'
            f'<visual name="v"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>{_mat(*col)}</visual></link>')


def cone(e):
    x, y, yaw = e['pose']
    o, w = (1.0, 0.35, 0.0), (0.95, 0.95, 0.95)
    return f'''
    <model name="{e['name']}"><static>true</static><pose>{x} {y} 0 0 0 {yaw}</pose>
      <link name="l">
        <collision name="c"><pose>0 0 0.35 0 0 0</pose><geometry><cylinder><radius>0.16</radius><length>0.7</length></cylinder></geometry></collision>
        <visual name="base"><pose>0 0 0.02 0 0 0</pose><geometry><box><size>0.38 0.38 0.04</size></box></geometry>{_mat(*o)}</visual>
        <visual name="low"><pose>0 0 0.22 0 0 0</pose><geometry><cylinder><radius>0.15</radius><length>0.36</length></cylinder></geometry>{_mat(*o)}</visual>
        <visual name="band"><pose>0 0 0.46 0 0 0</pose><geometry><cylinder><radius>0.12</radius><length>0.12</length></cylinder></geometry>{_mat(*w)}</visual>
        <visual name="top"><pose>0 0 0.60 0 0 0</pose><geometry><cylinder><radius>0.08</radius><length>0.18</length></cylinder></geometry>{_mat(*o)}</visual>
      </link>
    </model>'''


# 人の見た目の向きの補正（Fuel のモデルは +y 向き/-y 向きに作られている）
MESH_YAW = {'walking': -1.5708, 'standing': 1.5708}


def pole(e):
    x, y, yaw = e['pose']
    r = RADIUS['pole']
    return f'''
    <model name="{e['name']}"><static>true</static><pose>{x} {y} 0 0 0 {yaw}</pose>
      <link name="l">
        <collision name="c"><pose>0 0 0.6 0 0 0</pose><geometry><cylinder><radius>{r}</radius><length>1.2</length></cylinder></geometry></collision>
        <visual name="v"><pose>0 0 0.6 0 0 0</pose><geometry><cylinder><radius>{r}</radius><length>1.2</length></cylinder></geometry>{_mat(0.8, 0.8, 0.85)}</visual>
      </link>
    </model>'''


def person(e, models_dir):
    x, y, yaw = e['pose']
    kind = 'walking' if e.get('path') else 'standing'
    mesh = f'file://{models_dir}/{kind}_person/meshes/{kind}.dae'
    return f'''
    <model name="{e['name']}"><pose>{x} {y} 0 0 0 {yaw}</pose>
      <link name="l"><kinematic>true</kinematic><gravity>false</gravity>
        <inertial><mass>70</mass><inertia><ixx>10</ixx><iyy>10</iyy><izz>2</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="c"><pose>0 0 0.85 0 0 0</pose><geometry><cylinder><radius>{RADIUS['person']}</radius><length>1.7</length></cylinder></geometry></collision>
        <visual name="v"><pose>0 0 0 0 0 {MESH_YAW[kind]}</pose><geometry><mesh><uri>{mesh}</uri></mesh></geometry></visual>
      </link>
    </model>'''


def robot(e):
    x, y, yaw = e['pose']
    return f'''
    <model name="{e['name']}"><pose>{x} {y} 0 0 0 {yaw}</pose>
      <link name="l"><kinematic>true</kinematic><gravity>false</gravity>
        <inertial><mass>30</mass><inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <collision name="c"><pose>0 0 0.30 0 0 0</pose><geometry><box><size>0.50 0.42 0.50</size></box></geometry></collision>
        <visual name="body"><pose>0 0 0.30 0 0 0</pose><geometry><box><size>0.50 0.42 0.50</size></box></geometry>{_mat(0.15, 0.3, 0.7)}</visual>
        <visual name="mast"><pose>-0.05 0 0.75 0 0 0</pose><geometry><cylinder><radius>0.05</radius><length>0.4</length></cylinder></geometry>{_mat(0.2, 0.2, 0.2)}</visual>
        <visual name="wl"><pose>0 0.22 0.10 1.5708 0 0</pose><geometry><cylinder><radius>0.10</radius><length>0.05</length></cylinder></geometry>{_mat(0.05, 0.05, 0.05)}</visual>
        <visual name="wr"><pose>0 -0.22 0.10 1.5708 0 0</pose><geometry><cylinder><radius>0.10</radius><length>0.05</length></cylinder></geometry>{_mat(0.05, 0.05, 0.05)}</visual>
      </link>
    </model>'''


def generate(scen, fast=False, models_dir=''):
    c = scen['course']
    L, hw = float(c['length']), float(c['half_width'])
    wall_h, wall_t = 0.5, 0.2
    walls = (_box_link('wall_l', L / 2 - 2, hw + wall_t / 2, wall_h / 2, L + 4, wall_t, wall_h, (0.25, 0.45, 0.2))
             + _box_link('wall_r', L / 2 - 2, -hw - wall_t / 2, wall_h / 2, L + 4, wall_t, wall_h, (0.25, 0.45, 0.2))
             + _box_link('wall_b', -4.1, 0, wall_h / 2, wall_t, 2 * hw + 0.4, wall_h, (0.25, 0.45, 0.2))
             + _box_link('wall_f', L + 0.1, 0, wall_h / 2, wall_t, 2 * hw + 0.4, wall_h, (0.25, 0.45, 0.2)))
    pave = (f'<link name="pave"><pose>{L / 2 - 2} 0 0.001 0 0 0</pose><visual name="v"><geometry><box>'
            f'<size>{L + 4} {2 * hw} 0.002</size></box></geometry>{_mat(0.55, 0.55, 0.55)}</visual></link>')
    marks = ''.join(f'<link name="m{int(x)}"><pose>{x} 0 0.003 0 0 0</pose><visual name="v"><geometry><box>'
                    f'<size>0.1 {2 * hw} 0.002</size></box></geometry>{_mat(0.85, 0.85, 0.85)}</visual></link>'
                    for x in range(10, int(L), 10))
    make = {'cone': cone, 'pole': pole, 'person': lambda e: person(e, models_dir), 'robot': robot}
    ents = ''.join(make[e['type']](e) for e in scen['entities'])
    rate = 0 if fast else 1000
    return f'''<?xml version="1.0"?>
<sdf version="1.6">
  <world name="pam_scenarios">
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>
    <physics type="ode">
      <real_time_update_rate>{rate}</real_time_update_rate>
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1</real_time_factor>
    </physics>
    <scene><shadows>false</shadows><ambient>0.6 0.6 0.6 1</ambient><grid>false</grid></scene>
    <gui><camera name="user_camera"><pose>-6 -6 6 0 0.55 0.75</pose></camera></gui>
    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">
      <ros><namespace>/gazebo</namespace></ros>
      <update_rate>20.0</update_rate>
    </plugin>
    <model name="course"><static>true</static>{walls}{pave}{marks}</model>
    {ents}
  </world>
</sdf>
'''


def yaw_to_quat(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)
