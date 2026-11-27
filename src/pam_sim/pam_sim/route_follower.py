"""障害物を何も知らない「上位の経路追従」の代わり。y=0 の直線を pure pursuit でたどる指令を出すだけ。"""
import math

import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Twist
from rclpy.node import Node


class RouteFollower(Node):
    def __init__(self):
        super().__init__('route_follower')
        P = self.declare_parameter
        self.robot = P('robot_entity', 'pam_robot').value
        self.goal_x = P('goal_x', 96.0).value
        self.speed = P('speed', 0.8).value
        self.lookahead = P('lookahead', 1.5).value
        self.line_y = P('line_y', 0.0).value
        self.pose = None
        self.pub = self.create_publisher(Twist, 'cmd_vel_nominal', 10)
        self.create_subscription(ModelStates, '/gazebo/model_states', self.on_states, 10)
        self.create_timer(0.05, self.tick)

    def on_states(self, msg):
        if self.robot in msg.name:
            p = msg.pose[msg.name.index(self.robot)]
            q = p.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            self.pose = (p.position.x, p.position.y, yaw)

    def tick(self):
        if self.pose is None:
            return
        x, y, yaw = self.pose
        cmd = Twist()
        if x < self.goal_x:
            tx, ty = min(x + self.lookahead, self.goal_x + 1.0), self.line_y
            dx, dy = tx - x, ty - y
            lx = math.cos(yaw) * dx + math.sin(yaw) * dy
            ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
            d2 = lx * lx + ly * ly
            if lx < 0.2:   # 後ろ向きになっていたらその場で向きを直す
                cmd.angular.z = math.copysign(0.8, ly)
            else:
                cmd.linear.x = self.speed
                cmd.angular.z = max(-1.0, min(1.0, self.speed * 2.0 * ly / d2))
        self.pub.publish(cmd)


def main():
    rclpy.init()
    n = RouteFollower()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
