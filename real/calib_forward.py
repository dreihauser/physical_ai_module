"""LiDAR の 0° と車体の前の向きのずれを測る: 少しだけ後ろへ下がり、周りの点の動いた向きを調べる。"""
import json, math, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

rclpy.init(); n = Node('calib_forward')
scans, odom = [], [None]
n.create_subscription(LaserScan, '/scan', lambda m: scans.append(m), qos_profile_sensor_data)
n.create_subscription(Odometry, '/odom', lambda m: odom.__setitem__(0, (m.pose.pose.position.x, m.pose.pose.position.y)), 20)
pub = n.create_publisher(Twist, '/cmd_vel', 10)

def collect(sec):
    scans.clear(); end = time.time() + sec
    while time.time() < end: rclpy.spin_once(n, timeout_sec=0.05)
    R = np.array([[x if math.isfinite(x) and x > 0.12 else np.nan for x in s.ranges] for s in scans])
    r = np.nanmedian(R, 0); s = scans[0]
    a = s.angle_min + s.angle_increment * np.arange(len(r)); ok = np.isfinite(r) & (r < 2.5)
    return np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], 1), odom[0]

p0, o0 = collect(2.5)
t = Twist(); t.linear.x = -0.05; end = time.time() + 1.0
while time.time() < end:
    pub.publish(t); rclpy.spin_once(n, timeout_sec=0.1)
for _ in range(10):
    pub.publish(Twist()); rclpy.spin_once(n, timeout_sec=0.05)
time.sleep(0.5)
p1, o1 = collect(2.5)
d = math.hypot(o1[0] - o0[0], o1[1] - o0[1])
best = []
for deg in range(-180, 180):
    f = math.radians(deg)
    q = p0 + d * np.array([math.cos(f), math.sin(f)])    # 後ろへ d 下がると、静止物は前向き f の方向へ d ずれて見える
    dist = np.sqrt(((q[:, None, :] - p1[None, :, :]) ** 2).sum(-1)).min(1)
    best.append((float(np.median(dist)), deg))
best.sort()
print(json.dumps({'odom_moved_m': round(d, 4), 'forward_in_lidar_deg_top3': best[:3],
                  'no_shift_cost': float(np.median(np.sqrt(((p0[:, None] - p1[None]) ** 2).sum(-1)).min(1)))}))
