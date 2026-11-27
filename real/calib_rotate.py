"""左回り（+z）に少しその場回転し、scan がどちら向きに何度回ったかを調べる（左右が逆になっていないか）。"""
import json, math, time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

rclpy.init(); n = Node('calib_rotate')
scans, yaw = [], [None]
n.create_subscription(LaserScan, '/scan', lambda m: scans.append(m), qos_profile_sensor_data)
def on_odom(m):
    q = m.pose.pose.orientation
    yaw[0] = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
n.create_subscription(Odometry, '/odom', on_odom, 20)
pub = n.create_publisher(Twist, '/cmd_vel', 10)

def collect(sec):
    scans.clear(); end = time.time() + sec
    while time.time() < end: rclpy.spin_once(n, timeout_sec=0.05)
    R = np.array([[x if math.isfinite(x) and x > 0.12 else np.nan for x in s.ranges] for s in scans])
    with np.errstate(all='ignore'):
        r = np.nanmedian(R, 0)
    s = scans[0]; a = s.angle_min + s.angle_increment * np.arange(len(r)); ok = np.isfinite(r) & (r < 2.5)
    return np.stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])], 1), yaw[0]

p0, y0 = collect(2.5)
t = Twist(); t.angular.z = 0.2; end = time.time() + 1.0
while time.time() < end:
    pub.publish(t); rclpy.spin_once(n, timeout_sec=0.1)
for _ in range(10):
    pub.publish(Twist()); rclpy.spin_once(n, timeout_sec=0.05)
time.sleep(0.5)
p1, y1 = collect(2.5)
dyaw = math.degrees(math.atan2(math.sin(y1 - y0), math.cos(y1 - y0)))
res = []
for deg in np.arange(-30, 30.5, 0.5):
    f = math.radians(deg); c, s = math.cos(f), math.sin(f)
    q = p0 @ np.array([[c, -s], [s, c]]).T
    res.append((float(np.median(np.sqrt(((q[:, None] - p1[None]) ** 2).sum(-1)).min(1))), float(deg)))
res.sort()
print(json.dumps({'odom_yaw_change_deg': round(dyaw, 2), 'scan_rotation_deg_top3': res[:3]}))
# 回転した分を戻す
t.angular.z = -0.2; end = time.time() + 1.0
while time.time() < end:
    pub.publish(t); rclpy.spin_once(n, timeout_sec=0.1)
for _ in range(10):
    pub.publish(Twist()); rclpy.spin_once(n, timeout_sec=0.05)
