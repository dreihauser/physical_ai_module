"""シナリオの歩行者・ロボットを動かす（自分のロボットが trigger_x を越えたら path に沿って移動）。"""
import math

import rclpy
import yaml
from gazebo_msgs.msg import EntityState, ModelStates
from gazebo_msgs.srv import SetEntityState
from rclpy.node import Node

from .world_gen import yaw_to_quat


class Mover:
    def __init__(self, e):
        self.name = e['name']
        x, y, yaw = e['pose']
        self.pts = [(float(x), float(y))] + [tuple(map(float, p)) for p in e.get('path', [])]
        self.yaw0 = float(yaw)
        self.speed = float(e.get('speed', 0.0))
        self.trigger_x = float(e.get('trigger_x', -1e9))
        self.t0 = None
        self.done = len(self.pts) < 2 or self.speed <= 0.0
        self.future = None
        self.final_sent = False
        segs, total = [], 0.0
        for a, b in zip(self.pts, self.pts[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            segs.append((a, b, d))
            total += d
        self.segs, self.total = segs, total

    def at(self, t):
        s = min(self.speed * (t - self.t0), self.total)
        moving = s < self.total
        for a, b, d in self.segs:
            if s <= d or (a, b, d) == self.segs[-1]:
                f = 0.0 if d == 0 else min(s / d, 1.0)
                yaw = math.atan2(b[1] - a[1], b[0] - a[0])
                vx = self.speed * math.cos(yaw) if moving else 0.0
                vy = self.speed * math.sin(yaw) if moving else 0.0
                return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), yaw, vx, vy, moving
            s -= d
        return (*self.pts[-1], self.yaw0, 0.0, 0.0, False)


class Director(Node):
    def __init__(self):
        super().__init__('scenario_director')
        scen = yaml.safe_load(open(self.declare_parameter('scenario_file', '').value))
        self.robot = self.declare_parameter('robot_entity', 'pam_robot').value
        self.movers = [Mover(e) for e in scen['entities'] if e.get('path')]
        self.robot_x = None
        self.create_subscription(ModelStates, '/gazebo/model_states', self.on_states, 10)
        self.cli = self.create_client(SetEntityState, '/gazebo/set_entity_state')
        self.create_timer(1.0 / 30.0, self.tick)

    def on_states(self, msg):
        if self.robot in msg.name:
            self.robot_x = msg.pose[msg.name.index(self.robot)].position.x

    def tick(self):
        if self.robot_x is None or not self.cli.service_is_ready():
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        for m in self.movers:
            if m.t0 is None:
                if self.robot_x < m.trigger_x:
                    continue
                m.t0 = t
                self.get_logger().info(f'{m.name} 動き出し（robot x={self.robot_x:.1f}）')
            if m.final_sent or (m.future is not None and not m.future.done()):
                continue
            x, y, yaw, vx, vy, moving = m.at(t)
            st = EntityState(name=m.name, reference_frame='world')
            st.pose.position.x, st.pose.position.y = x, y
            qx, qy, qz, qw = yaw_to_quat(yaw)
            st.pose.orientation.x, st.pose.orientation.y = qx, qy
            st.pose.orientation.z, st.pose.orientation.w = qz, qw
            st.twist.linear.x, st.twist.linear.y = vx, vy
            m.future = self.cli.call_async(SetEntityState.Request(state=st))
            if not moving:
                m.final_sent = True


def main():
    rclpy.init()
    n = Director()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
