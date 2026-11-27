"""カメラの検出結果（向き）を LiDAR のまとまり（距離・速度）に結びつける。"""
import math

import numpy as np

from .geometry import wrap


def bbox_bearings(det, fx, cx, cam_yaw):
    """検出枠の左端・右端が見える向き（base 座標、左が正）。"""
    left = cam_yaw + math.atan2(cx - det.x1, fx)
    right = cam_yaw + math.atan2(cx - det.x2, fx)
    return left, right


# 枠の高さから距離の見当をつけるための、種類ごとのおおよその高さ [m]
HEIGHT = {'person': 1.65, 'bicycle': 1.1, 'vehicle': 1.5, 'animal': 0.6}


def distance_from_bbox(det, fx, img_h):
    """枠の高さからのおおよその距離。枠が画像の上下にはみ出している（切れている）ときは None。"""
    h = det.y2 - det.y1
    if h < 4 or det.y2 >= img_h - 2 or det.y1 <= 1:
        return None
    return fx * HEIGHT.get(det.label, 1.5) / h


def assign_labels(items, dets, cam_xy, t, max_range=20.0, pad=math.radians(3.0)):
    """items: [(track, centroid_base(2,), radius)]、dets: [(Detection, left, right, dist_est or None)]。

    検出枠の向きの範囲に入り、枠の大きさから見た距離とも合うまとまりのうち、いちばん近いものにラベルを付ける
    （人の後ろの壁ではなく手前の人に付き、遠くの人の枠が手前の別の物に重なっても付け間違えない）。
    """
    cam_xy = np.asarray(cam_xy, dtype=float)
    for det, left, right, d_est in dets:
        best, best_rng = None, math.inf
        mid = 0.5 * (left + right)
        half_w = 0.5 * abs(wrap(left - right))
        for tr, c, r in items:
            d = np.asarray(c) - cam_xy
            rng = float(math.hypot(d[0], d[1]))
            if rng < 0.2 or rng > max_range:
                continue
            b = math.atan2(d[1], d[0])
            half = math.atan2(r, rng) + pad
            if abs(wrap(b - mid)) > half_w + half:
                continue
            if d_est is not None and abs(rng - d_est) > max(0.8, 0.25 * d_est):
                continue
            if rng < best_rng:
                best, best_rng = tr, rng
        if best is not None:
            best.label = det.label
            best.label_score = det.score
            best.label_t = t
