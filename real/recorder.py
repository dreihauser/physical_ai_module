"""実機の記録: scan・odom・判断・出力指令を JSON Lines に書く（ロボット上で動かす）。"""
import json, math, sys, time
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from std_msgs.msg import String


class Rec(Node):
    def __init__(self, path, cmd_topic):
        super().__init__('pam_recorder')
        self.f = open(path, 'w')
        self.last_scan = 0.0
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(String, '/physical_ai/decision', lambda m: self.w('decision', json.loads(m.data)), 20)
        self.create_subscription(Twist, cmd_topic, lambda m: self.w('cmd', [m.linear.x, m.angular.z]), 20)
        self.create_subscription(Twist, '/cmd_vel_line', lambda m: self.w('cmd_in', [m.linear.x, m.angular.z]), 20)

    def w(self, k, v):
        self.f.write(json.dumps({'t': round(time.time(), 3), k: v}) + '\n')

    def on_scan(self, m):
        if time.time() - self.last_scan < 0.5:
            return
        self.last_scan = time.time()
        self.w('scan', {'a0': m.angle_min, 'da': m.angle_increment,
                        'r': [round(r, 3) if math.isfinite(r) else None for r in m.ranges]})

    def on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.w('odom', [round(p.x, 4), round(p.y, 4), round(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), 4)])


rclpy.init()
r = Rec(sys.argv[1], sys.argv[2])
try:
    rclpy.spin(r)
except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
    pass
finally:
    r.f.close()
