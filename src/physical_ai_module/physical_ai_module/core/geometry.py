"""点群まわりの小さな幾何処理（ROS に依存しない）。

座標は ROS の慣例どおり x=前、y=左、z=上、角度は左回りが正。
"""
import math

import numpy as np


def wrap(a):
    """角度を [-pi, pi) に収める。"""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quat(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_to_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rpy_to_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max, max_range):
    """LaserScan の距離列をセンサー座標の (N, 3) 点（z=0）にする。無効値は捨てる。"""
    r = np.asarray(ranges, dtype=np.float64)
    a = angle_min + angle_increment * np.arange(r.size)
    ok = np.isfinite(r) & (r >= max(range_min, 0.02)) & (r <= min(range_max, max_range))
    r, a = r[ok], a[ok]
    return np.stack([r * np.cos(a), r * np.sin(a), np.zeros_like(r)], axis=1)


def transform3(pts, R, t):
    if len(pts) == 0:
        return pts.reshape(0, 3)
    return pts @ np.asarray(R).T + np.asarray(t)


def to_world(pts_xy, pose):
    """base 座標の (N, 2) 点を odom 座標へ。pose = (x, y, yaw)。"""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    out = np.empty_like(pts_xy)
    out[:, 0] = x + c * pts_xy[:, 0] - s * pts_xy[:, 1]
    out[:, 1] = y + s * pts_xy[:, 0] + c * pts_xy[:, 1]
    return out


def to_base(pts_xy, pose):
    """odom 座標の (N, 2) 点を base 座標へ。"""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = pts_xy[:, 0] - x, pts_xy[:, 1] - y
    return np.stack([c * dx + s * dy, -s * dx + c * dy], axis=1)


def rotate_vec(v, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def voxel_downsample(pts, cell):
    """同じ格子に入る点を 1 点にまとめる（先に見つかった点を残す）。"""
    if len(pts) == 0 or cell <= 0:
        return pts
    keys = np.floor(pts[:, :2] / cell).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


def rect_clearance(local_xy, length, width, center_x=0.0):
    """車体座標の点と、車体の長方形（中心 center_x、長さ length、幅 width）との距離。中は負。"""
    ax = np.abs(local_xy[..., 0] - center_x) - length / 2.0
    ay = np.abs(local_xy[..., 1]) - width / 2.0
    outside = np.hypot(np.maximum(ax, 0.0), np.maximum(ay, 0.0))
    inside = np.minimum(np.maximum(ax, ay), 0.0)
    return outside + inside
