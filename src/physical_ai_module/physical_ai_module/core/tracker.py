"""まとまりを時間方向につないで速度を推定する（odom 座標で追跡）。

速度は直近 window 秒の重心の位置に直線を当てはめて求める。1 周期ごとの差分は、見える面が変わる
（自分が回ると箱の見え方が変わる）だけで重心が動いて「動いている」と誤るため使わない。
「動いている」とするのは、速さが moving_speed を超え、かつ window の間に実際に min_disp 以上動いたとき。
"""
import itertools
import math
from collections import deque

import numpy as np


class Track:
    _ids = itertools.count(1)

    def __init__(self, pos, radius, t):
        self.id = next(Track._ids)
        self.pos = np.array(pos, dtype=float)
        self.vel = np.zeros(2)
        self.radius = float(radius)
        self.first_t = self.last_t = t
        self.hits = 1
        self.moving = False
        self.label = 'unknown'
        self.label_score = 0.0
        self.label_t = -math.inf
        self.last_moving_t = -math.inf
        self.hist = deque([(t, float(pos[0]), float(pos[1]))])

    @property
    def speed(self):
        return float(np.hypot(*self.vel))

    def label_at(self, t, ttl):
        return self.label if t - self.label_t <= ttl else 'unknown'


class Tracker:
    """最近傍の対応付け + 直線当てはめの速度。大きなまとまり（壁・植え込み）は追跡しない（静止物扱い）。"""

    def __init__(self, gate=0.8, window=0.8, max_radius=1.0, max_age=0.7,
                 moving_speed=0.25, min_disp=0.12, min_hits=4, max_speed=3.0):
        self.gate = gate
        self.window = window
        self.max_radius = max_radius
        self.max_age = max_age
        self.moving_speed = moving_speed
        self.min_disp = min_disp
        self.min_hits = min_hits
        self.max_speed = max_speed
        self.tracks = []

    def _fit(self, tr):
        h = np.asarray(tr.hist)
        span = h[-1, 0] - h[0, 0]
        if len(h) < 3 or span < 0.25:
            return np.zeros(2), 0.0
        tc = h[:, 0] - h[:, 0].mean()
        den = float((tc * tc).sum())
        v = np.array([(tc * (h[:, 1] - h[:, 1].mean())).sum(), (tc * (h[:, 2] - h[:, 2].mean())).sum()]) / den
        sp = float(np.hypot(*v))
        if sp > self.max_speed:
            v *= self.max_speed / sp
        disp = float(np.hypot(h[-1, 1] - h[0, 1], h[-1, 2] - h[0, 2]))
        return v, disp

    def update(self, centroids, radii, t):
        """centroids: (M, 2) odom 座標。返り値: 各まとまりに対応する Track（追跡しないものは None）。"""
        result = [None] * len(centroids)
        cand = [i for i, r in enumerate(radii) if r <= self.max_radius]
        pairs = []
        for ti, tr in enumerate(self.tracks):
            dt = max(t - tr.last_t, 1e-3)
            pred = tr.pos + tr.vel * dt
            gate = self.gate + 0.5 * tr.speed * dt
            for ci in cand:
                d = float(np.hypot(*(centroids[ci] - pred)))
                if d < gate:
                    pairs.append((d, ti, ci))
        pairs.sort()
        used_t, used_c = set(), set()
        for _, ti, ci in pairs:
            if ti in used_t or ci in used_c:
                continue
            used_t.add(ti)
            used_c.add(ci)
            tr = self.tracks[ti]
            tr.pos = np.array(centroids[ci], dtype=float)
            tr.radius = 0.7 * tr.radius + 0.3 * float(radii[ci])
            tr.last_t = t
            tr.hits += 1
            tr.hist.append((t, float(tr.pos[0]), float(tr.pos[1])))
            while tr.hist and t - tr.hist[0][0] > self.window:
                tr.hist.popleft()
            tr.vel, disp = self._fit(tr)
            if tr.hits >= self.min_hits and tr.speed > self.moving_speed and disp > self.min_disp:
                tr.moving = True
                tr.last_moving_t = t
            elif tr.speed < 0.5 * self.moving_speed:
                tr.moving = False
            result[ci] = tr
        for ci in cand:
            if ci not in used_c:
                tr = Track(centroids[ci], radii[ci], t)
                self.tracks.append(tr)
                result[ci] = tr
        self.tracks = [tr for tr in self.tracks if t - tr.last_t <= self.max_age]
        return result
