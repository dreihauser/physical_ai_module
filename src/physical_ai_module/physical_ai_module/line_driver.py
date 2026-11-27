"""動作確認用のいちばん簡単な「上位」: 起動した時の向きに真っすぐ進む指令を出し続ける（障害物は知らない）。

odom で起動位置からの直線をたどる（回避で横にずれても直線へ戻る向きの指令を出す）。
distance [m] 進むか time_limit [s] たったら指令をやめる（モジュールはそれを受けて止まる）。
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


class LineDriver(Node):
    def __init__(self):
        super().__init__('line_driver')
        P = self.declare_parameter
        self.speed = P('speed', 0.15).value
        self.distance = P('distance', 3.0).value
        self.lookahead = P('lookahead', 0.6).value
        self.max_yaw_rate = P('max_yaw_rate', 0.8).value
        self.time_limit = P('time_limit', 90.0).value
        self.start = None
        self.pose = None
        self.t0 = None
        self.done = False
        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.create_subscription(Odometry, 'odom', self.on_odom, 20)
        self.create_timer(0.05, self.tick)

    def on_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)
        if self.start is None:
            self.start = self.pose
            self.t0 = self.get_clock().now().nanoseconds * 1e-9
            self.get_logger().info(f'開始: 向き {math.degrees(yaw):.0f}° に {self.distance} m（{self.speed} m/s）')

    def tick(self):
        if self.pose is None or self.done:
            return
        sx, sy, syaw = self.start
        x, y, yaw = self.pose
        c, s = math.cos(syaw), math.sin(syaw)
        along = c * (x - sx) + s * (y - sy)
        el = self.get_clock().now().nanoseconds * 1e-9 - self.t0
        if along >= self.distance or el > self.time_limit:
            self.done = True
            self.pub.publish(Twist())
            self.get_logger().info(f'終了: {along:.2f} m 進んだ / {el:.0f} s（指令をやめる）')
            return
        tx, ty = sx + c * (along + self.lookahead), sy + s * (along + self.lookahead)
        dx, dy = tx - x, ty - y
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
        cmd = Twist()
        if lx < 0.1:
            cmd.angular.z = math.copysign(0.5, ly)
        else:
            cmd.linear.x = self.speed
            cmd.angular.z = max(-self.max_yaw_rate, min(self.max_yaw_rate,
                                                       self.speed * 2.0 * ly / (lx * lx + ly * ly)))
        self.pub.publish(cmd)


def main():
    rclpy.init()
    n = LineDriver()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
