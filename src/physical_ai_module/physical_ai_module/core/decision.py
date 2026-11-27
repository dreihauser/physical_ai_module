"""進む・止まる・回避するの判断（ROS に依存しない）。

入力: 上位（経路追従など、何でもよい）からの速度指令 (v, w)、障害物（base 座標の点・速度・種類）、自分の位置。
出力: 実際に出す速度指令と状態。

    GO     指令どおり進む
    SLOW   進むが減速する（人の近く・すき間が狭い・前の動く物について行く）
    STOP   止まる（人や動く物に道を譲る、近すぎる、避ける道が無い、センサーが来ない）
    AVOID  自分で避ける向き・速さを選んで進む（止まっている物、立ち止まった人、遅い前の物）
    （行き止まり: 横へずれても通れる所が無ければ、前の物から dead_end_gap まで近づいて STOP no_passage）

判断の流れ（毎周期）:
  1. 指令どおりに進んだときの車体の通り道を数秒先まで予測し、障害物（動く物は等速で移動させる）と
     ぶつかるかを調べる。ぶつからなければ GO / SLOW。
  2. ぶつかるなら、原因の物の種類で分ける。
       人・自転車・動物、または動いている物 → 譲って STOP。前を同じ向きに進んでいるなら速さを合わせて SLOW。
         止まったまま wait_timeout 秒たてば AVOID。前の遅い物には overtake_after 秒ついて行ったら追い越す。
       止まっている物 → すぐ（static_avoid_delay 秒）AVOID。
  3. AVOID では (v, w) の候補をいくつも試し、予測の間ぶつからないものの中から
     「前が開けている」「すき間が広い」「前へ進む」「元の進路から離れすぎない」ものを選ぶ。
  4. 指令どおりの通り道が go_clear_time 秒続けて空いたら GO に戻る（上位の経路追従が元の経路へ戻す）。
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .geometry import rect_clearance, wrap

PEOPLE = ('person', 'bicycle', 'animal')


@dataclass
class DecisionParams:
    # 車体（base 座標で見た長方形）
    robot_length: float = 0.37
    robot_width: float = 0.45
    robot_center_x: float = 0.0       # base 原点から車体中心までの前方向のずれ [m]
    # 余裕 [m]
    margin: float = 0.12              # 止まっている物
    moving_margin: float = 0.30       # 動いている物
    person_margin: float = 0.40       # 人・自転車・動物
    stop_distance: float = 0.30       # 前端からこの距離に物があれば即停止
    # 速度
    max_speed: float = 1.0            # 出力の上限（入力の指令より速くはしない）
    slow_speed: float = 0.30
    avoid_speed: float = 0.40
    max_yaw_rate: float = 1.0
    accel: float = 0.8                # [m/s^2]
    brake: float = 2.5                # [m/s^2]
    yaw_accel: float = 3.0            # [rad/s^2]
    # 予測
    horizon: float = 3.0              # [s]
    min_lookahead: float = 1.5        # 遅い指令でも最低この距離先までは調べる [m]
    dt: float = 0.2                   # 予測の刻み [s]
    plan_range: float = 6.0           # 判断に使う点の範囲 [m]
    # 判断
    go_clear_time: float = 0.6        # 通り道が空いてから GO に戻るまで [s]
    static_avoid_delay: float = 0.3   # 止まっている物を見つけてから避け始めるまで [s]
    wait_timeout: float = 5.0         # 人が止まったまま動かないとき、避け始めるまで待つ時間 [s]
    slow_clearance: float = 0.25      # 通り道のすき間がこれより狭ければ減速 [m]
    slow_hold: float = 0.8            # 一度減速したら少なくともこの時間は減速を続ける（GO/SLOW のばたつき防止）[s]
    person_slow_radius: float = 2.5   # 前方のこの距離に人がいれば減速 [m]
    follow_gap: float = 1.5           # 前の動く物との間隔 [m]
    follow_gain: float = 0.6
    follow_min_speed: float = 0.15    # これより速く前へ進んでいる物について行く [m/s]
    overtake_after: float = 8.0       # ついて行ってから追い越しを考えるまで [s]
    overtake_max_speed: float = 0.5   # これより遅い物だけ追い越す [m/s]
    # 回避
    avoid_horizon: float = 3.0
    max_avoid_offset: float = 1.5     # 避け始めた時の進路からの横ずれの上限 [m]
    free_lookahead: float = 3.0
    avoid_v_samples: int = 4
    avoid_w_samples: int = 15
    w_free: float = 3.0
    w_clear: float = 1.0
    w_progress: float = 1.5
    w_offset: float = 0.8
    w_heading: float = 0.5
    w_side: float = 1.0
    # 行き止まり
    passage_beyond: float = 0.6       # 横へずれた先が、ふさいでいる物よりこれだけ奥まで空いていれば「通れる」[m]
    dead_end_gap: float = 0.30        # 通れないとき、前の物までこの距離まで近づいて止まる [m]


@dataclass
class Obstacle:
    points: np.ndarray                # (k, 2) base 座標
    centroid: np.ndarray              # (2,)
    radius: float
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))  # base の向きで表した速度（地面に対して）
    moving: bool = False
    label: str = 'unknown'            # person / bicycle / animal / vehicle / unknown
    track_id: int = -1
    recent_mover: bool = False        # 少し前まで動いていた（止まったロボットや人はまた動き出すかもしれない）

    @property
    def is_person(self):
        return self.label in PEOPLE

    def describe(self):
        d = float(math.hypot(*self.centroid))
        return {'label': self.label, 'moving': bool(self.moving), 'distance': round(d, 2),
                'speed': round(float(math.hypot(*self.vel)), 2), 'track_id': int(self.track_id)}


@dataclass
class Decision:
    v: float
    w: float
    state: str
    reason: str
    t_collision: float = None
    blocker: dict = None
    path: np.ndarray = None           # 採用した通り道（base 座標の (K, 3)）


class DecisionMaker:
    def __init__(self, params=None):
        self.p = params or DecisionParams()
        self.reset()

    def reset(self):
        self.state, self.reason = 'STOP', 'init'
        self.blocked_since = None
        self.clear_since = None
        self.follow_since = None
        self.avoid_ref = None
        self.avoid_side = 0
        self.overtake_id = None
        self.slow_until = -math.inf
        self.v = self.w = 0.0
        self.last_t = None

    # ------------------------------------------------------------------ 予測
    def rollout(self, v, w, T):
        n = max(1, int(math.ceil(T / self.p.dt)))
        ts = np.arange(n + 1) * self.p.dt
        th = w * ts
        if abs(w) < 1e-4:
            x, y = v * ts, np.zeros_like(ts)
        else:
            x, y = v / w * np.sin(th), v / w * (1.0 - np.cos(th))
        return ts, np.stack([x, y, th], axis=1)

    def _clearance(self, poses, ts, P, V, M):
        """(K, N): 時刻 k の車体と点 j（等速で動かす）とのすき間から余裕を引いたもの。0 以下でぶつかる。"""
        Pk = P[None] + V[None] * ts[:, None, None]
        d = Pk - poses[:, None, :2]
        c = np.cos(poses[:, 2])[:, None]
        s = np.sin(poses[:, 2])[:, None]
        local = np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1)
        p = self.p
        return rect_clearance(local, p.robot_length, p.robot_width, p.robot_center_x) - M[None]

    def evaluate(self, v, w, T, P, V, M):
        ts, poses = self.rollout(v, w, T)
        if len(P) == 0:
            return {'t_col': None, 'min_clear': math.inf, 'j': -1, 'poses': poses}
        cl = self._clearance(poses, ts, P, V, M)
        hit = (cl <= 0.0).any(axis=1)
        if hit.any():
            k = int(np.argmax(hit))
            j = int(np.argmin(cl[k]))
            return {'t_col': float(ts[k]), 'min_clear': float(cl[:k + 1].min()), 'j': j, 'poses': poses}
        flat = int(np.argmin(cl))
        return {'t_col': None, 'min_clear': float(cl.min()), 'j': flat % cl.shape[1], 'poses': poses}

    # ------------------------------------------------------------------ 本体
    def step(self, t, cmd, obstacles, ego, sensors_ok=True, speed_limit=None):
        """t: 時刻 [s]、cmd: (v, w) または None、obstacles: [Obstacle]、ego: odom 座標の (x, y, yaw)。"""
        p = self.p
        dt = 0.05 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.2)
        self.last_t = t
        if not sensors_ok:
            return self._out('STOP', 'sensor_timeout', 0.0, 0.0, dt, hard=True)
        if cmd is None:
            return self._out('STOP', 'no_command', 0.0, 0.0, dt)

        vmax = p.max_speed if speed_limit is None else min(p.max_speed, max(speed_limit, 0.0))
        v_n = float(np.clip(cmd[0], -vmax, vmax))
        w_n = float(np.clip(cmd[1], -p.max_yaw_rate, p.max_yaw_rate))

        P, V, M, owner = self._pack(obstacles)
        if len(P):
            # 今すでに余裕より近い点は「今より近づかない」ことだけを求める（横の壁などで動けなくならないように）
            # 横に並んだ点がこの先いちばん近づくのは横方向のすき間なので、そちらで測る
            raw0 = rect_clearance(P, p.robot_length, p.robot_width, p.robot_center_x)
            lat0 = np.abs(P[:, 1]) - p.robot_width / 2.0
            reach = np.where(lat0 > 0.0, np.minimum(raw0, lat0), raw0)
            M = np.where(raw0 < M, np.minimum(M, np.maximum(reach - 0.03, 0.0)), M)
        front = self._front_blocker(P, owner, obstacles) if v_n > 0.0 else None

        if abs(v_n) < 0.02 and abs(w_n) < 0.05:
            self._clear_state()
            return self._out('GO', 'idle', 0.0, 0.0, dt)

        T = min(max(p.horizon, p.min_lookahead / max(abs(v_n), 1e-3)), 3.0 * p.horizon)
        nom = self.evaluate(v_n, w_n, T, P, V, M)
        blocked = nom['t_col'] is not None or front is not None
        leader = self._leader(obstacles) if v_n > 0.0 else None
        if leader is not None:
            return self._follow(t, dt, ego, P, V, M, leader, v_n, w_n, front, nom['t_col'])
        if not blocked and self.overtake_id is not None:
            tgt = next((o for o in obstacles if o.track_id == self.overtake_id), None)
            if tgt is not None and tgt.centroid[0] > -(p.robot_length / 2.0 + tgt.radius + 0.3):
                return self._avoid(t, dt, ego, P, V, M, tgt.describe(), 'overtake', None, max(v_n, p.avoid_speed))
            self.overtake_id = None
        if not blocked:
            self.clear_since = self.clear_since if self.clear_since is not None else t
            if self.state in ('STOP', 'AVOID') and t - self.clear_since < p.go_clear_time \
                    and self.reason not in ('idle', 'no_command', 'init', 'sensor_timeout'):
                if self.state == 'AVOID':
                    return self._avoid(t, dt, ego, P, V, M, None, 'confirm_clear')
                return self._out('STOP', 'confirm_clear', 0.0, 0.0, dt)
            self._clear_state()
            v, state, reason = v_n, 'GO', 'clear'
            near_person = any(o.is_person and o.centroid[0] > 0.0
                              and math.hypot(*o.centroid) < p.person_slow_radius for o in obstacles)
            if nom['min_clear'] < p.slow_clearance or near_person:
                self.slow_until = t + p.slow_hold
                self.slow_reason = 'person_near' if near_person else 'narrow'
            if t < self.slow_until:
                v = math.copysign(min(abs(v_n), p.slow_speed), v_n)
                state, reason = 'SLOW', self.slow_reason
            return self._out(state, reason, v, w_n, dt, path=nom['poses'])

        # ---- 通り道がふさがっている
        self.clear_since = None
        self.blocked_since = self.blocked_since if self.blocked_since is not None else t
        waited = t - self.blocked_since
        if front is not None:
            blk = front
        else:
            blk = obstacles[owner[nom['j']]]
        info = blk.describe()
        t_col = nom['t_col']

        if blk.is_person or blk.moving:
            # 追い越しの途中（相手は同じ向きに進んでいる）なら、横に並んでも止まらずに追い越しを続ける
            if (blk.moving and float(blk.vel[0]) > p.follow_min_speed and self.follow_since is not None
                    and t - self.follow_since > p.overtake_after and front is None):
                return self._avoid(t, dt, ego, P, V, M, info, 'overtake', t_col, max(v_n, p.avoid_speed))
            if not blk.moving and waited > p.wait_timeout:
                return self._avoid(t, dt, ego, P, V, M, info, 'pass_standing', t_col)
            reason = 'yield_' + (blk.label if blk.label != 'unknown' else 'moving')
            return self._out('STOP', reason, 0.0, 0.0, dt, info, t_col, hard=front is not None)

        # 止まっている物: 横へずれて通れる所があれば避ける。無ければ行き止まりとして手前で止まる
        if waited >= p.static_avoid_delay or self.state == 'AVOID' or front is not None:
            ok, d0 = self._passage(ego, P, M)
            if not ok:
                # 一度止まったら、前が 0.15 m 以上空くまでは止まったまま（近づく/止まるのばたつき防止）
                hold = self.reason == 'no_passage' and d0 < p.dead_end_gap + 0.15
                v = 0.0 if (hold or d0 <= p.dead_end_gap) else max(0.8 * (d0 - p.dead_end_gap), 0.04)
                v = float(min(v, p.slow_speed, max(v_n, 0.0)))
                if v > 0.02 and front is None and self.evaluate(v, 0.0, 1.0, P, V, M)['t_col'] is None:
                    return self._out('SLOW', 'dead_end_approach', v, 0.0, dt, info, t_col)
                return self._out('STOP', 'no_passage', 0.0, 0.0, dt, info, t_col, hard=front is not None)
            return self._avoid(t, dt, ego, P, V, M, info, 'static_obstacle', t_col)
        if front is not None:
            return self._out('STOP', 'too_close', 0.0, 0.0, dt, info, t_col, hard=True)
        slow = self.evaluate(p.slow_speed, w_n, 1.0, P, V, M)
        if slow['t_col'] is None:
            return self._out('SLOW', 'assess', p.slow_speed, w_n, dt, info, t_col, slow['poses'])
        return self._out('STOP', 'assess', 0.0, 0.0, dt, info, t_col)

    # ------------------------------------------------------------------ ついて行く・追い越す
    def _leader(self, obstacles):
        """自分の車線の前を、同じ向きに進んでいる一番近い物。"""
        p = self.p
        best = None
        for o in obstacles:
            if not o.moving or o.centroid[0] <= 0.0 or float(o.vel[0]) <= p.follow_min_speed:
                continue
            if abs(o.centroid[1]) > p.robot_width / 2.0 + p.moving_margin + o.radius:
                continue
            gap = math.hypot(*o.centroid) - o.radius - p.robot_length / 2.0
            if gap > p.follow_gap + 1.5:
                continue
            if best is None or gap < best[0]:
                best = (gap, o)
        return None if best is None else best[1]

    def _follow(self, t, dt, ego, P, V, M, leader, v_n, w_n, front, t_col):
        p = self.p
        self.clear_since = None
        self.follow_since = self.follow_since if self.follow_since is not None else t
        info = leader.describe()
        along = float(leader.vel[0])
        if t - self.follow_since > p.overtake_after and along < p.overtake_max_speed and front is None:
            self.overtake_id = leader.track_id if leader.track_id >= 0 else None
            return self._avoid(t, dt, ego, P, V, M, info, 'overtake', t_col, max(v_n, p.avoid_speed))
        gap = max(math.hypot(*leader.centroid) - leader.radius - p.robot_length / 2.0, 0.0)
        v = float(np.clip(along + p.follow_gain * (gap - p.follow_gap), 0.0, max(v_n, 0.0)))
        chk = self.evaluate(v, w_n, 1.0, P, V, M)
        if front is None and v > 0.02 and chk['t_col'] is None:
            return self._out('SLOW', 'follow', v, w_n, dt, info, t_col, chk['poses'])
        return self._out('STOP', 'follow_close', 0.0, 0.0, dt, info, t_col, hard=front is not None)

    # ------------------------------------------------------------------ 回避
    def _avoid(self, t, dt, ego, P, V, M, info, reason, t_col=None, vmax=None):
        p = self.p
        if self.avoid_ref is None:
            self.avoid_ref = tuple(ego)
            self.avoid_side = 0
        rx, ry, ryaw = self.avoid_ref
        ex, ey, eyaw = ego
        cr, sr = math.cos(ryaw), math.sin(ryaw)
        ce, se_ = math.cos(eyaw), math.sin(eyaw)

        def to_ref(x, y):
            dx, dy = x - rx, y - ry
            return cr * dx + sr * dy, -sr * dx + cr * dy

        s0, e0 = to_ref(ex, ey)
        if self.avoid_side == 0 and abs(e0) > 0.15:
            self.avoid_side = 1 if e0 > 0 else -1
        T = p.avoid_horizon
        ref_in_base = wrap(ryaw - eyaw)
        P_T = P + V * T if len(P) else P
        best = None
        vtop = p.avoid_speed if vmax is None else vmax
        for v in np.linspace(0.0, vtop, max(p.avoid_v_samples, 2)):
            for w in np.linspace(-p.max_yaw_rate, p.max_yaw_rate, max(p.avoid_w_samples, 3)):
                if v < 1e-6 and abs(w) < 1e-6:
                    continue
                ts, poses = self.rollout(v, w, T)
                if len(P):
                    cl = self._clearance(poses, ts, P, V, M)
                    if (cl <= 0.0).any():
                        continue
                    mc = float(cl.min())
                else:
                    mc = 1.0
                xe, ye, the = poses[-1]
                wx, wy = ex + ce * xe - se_ * ye, ey + se_ * xe + ce * ye
                s_end, e_end = to_ref(wx, wy)
                if abs(e_end) > p.max_avoid_offset and abs(e_end) > abs(e0):
                    continue
                free = self._free_ahead(poses[-1], ref_in_base, P_T, M)
                herr = abs(wrap(eyaw + the - ryaw))
                score = (p.w_free * free / p.free_lookahead
                         + p.w_clear * min(mc, 0.5) / 0.5
                         + p.w_progress * (s_end - s0) / max(vtop * T, 1e-3)
                         - p.w_offset * abs(e_end) / p.max_avoid_offset
                         - p.w_heading * herr / math.pi)
                if self.avoid_side and abs(e_end) > 0.1 and (e_end > 0) != (self.avoid_side > 0):
                    score -= p.w_side
                if best is None or score > best[0]:
                    best = (score, float(v), float(w), poses)
        if best is None:
            return self._out('STOP', 'no_free_path', 0.0, 0.0, dt, info, t_col)
        return self._out('AVOID', reason, best[1], best[2], dt, info, t_col, best[3])

    def _passage(self, ego, P, M):
        """今の位置から横へずれて前へ抜けられる所があるか。返り値: (通れるか, 真っすぐ前の空き [m])。

        進む向き（避け始めの向き、無ければ今の向き）に沿った座標 (s: 前, e: 左) で、横に 0.1 m 刻みの
        帯ごとに前がどこまで空いているかを調べる。横へ動く途中に物がある帯から先は届かないとみなす。
        """
        p = self.p
        ref = self.avoid_ref if self.avoid_ref is not None else tuple(ego)
        rx, ry, ryaw = ref
        c, s = math.cos(ryaw), math.sin(ryaw)
        ex, ey, eyaw = ego
        # base 座標の点 → odom → 進む向きの座標
        ce, se_ = math.cos(eyaw), math.sin(eyaw)
        wx = ex + ce * P[:, 0] - se_ * P[:, 1] - rx
        wy = ey + se_ * P[:, 0] + ce * P[:, 1] - ry
        ps, pe = c * wx + s * wy, -s * wx + c * wy
        s0 = c * (ex - rx) + s * (ey - ry)
        e0 = -s * (ex - rx) + c * (ey - ry)
        front = s0 + p.robot_center_x + p.robot_length / 2.0
        half = p.robot_width / 2.0 + M
        L = p.free_lookahead

        def free_at(e):
            m = (ps > front - 0.02) & (np.abs(pe - e) < half)
            return L if not m.any() else float(np.clip(ps[m].min() - front, 0.0, L))

        d0 = free_at(e0)
        # 横へ動く途中（ふさいでいる物の手前の区間）に物があれば、その先の帯には行けない
        near = (ps > s0 - p.robot_length / 2.0) & (ps < front + max(d0 - 0.05, 0.0))
        step = 0.1
        n = int(p.max_avoid_offset / step)
        for side in (1, -1):
            for k in range(1, n + 1):
                e = e0 + side * k * step
                lo, hi = min(e0, e), max(e0, e)
                if (near & (pe > lo - half) & (pe < hi + half)).any():
                    break
                if free_at(e) >= min(d0 + p.passage_beyond, L):
                    return True, d0
        return False, d0

    def _free_ahead(self, pose, heading, P, M):
        """pose（base 座標）から heading の向きに、車幅 + 余裕の帯がどこまで空いているか [m]。"""
        L = self.p.free_lookahead
        if len(P) == 0:
            return L
        c, s = math.cos(heading), math.sin(heading)
        dx, dy = P[:, 0] - pose[0], P[:, 1] - pose[1]
        xf = c * dx + s * dy
        yf = -s * dx + c * dy
        m = (xf > 0.0) & (np.abs(yf) < self.p.robot_width / 2.0 + M)
        if not m.any():
            return L
        return float(np.clip(xf[m].min() - self.p.robot_length / 2.0, 0.0, L))

    # ------------------------------------------------------------------ 補助
    def _pack(self, obstacles):
        p = self.p
        Ps, Vs, Ms, Os = [], [], [], []
        for i, o in enumerate(obstacles):
            pts = o.points
            if len(pts) == 0:
                continue
            m = np.hypot(pts[:, 0], pts[:, 1]) <= p.plan_range
            if not m.any():
                continue
            pts = pts[m]
            marg = p.person_margin if o.is_person else (p.moving_margin if (o.moving or o.recent_mover) else p.margin)
            vel = o.vel if o.moving else np.zeros(2)
            Ps.append(pts)
            Vs.append(np.broadcast_to(vel, pts.shape))
            Ms.append(np.full(len(pts), marg))
            Os.append(np.full(len(pts), i))
        if not Ps:
            z = np.zeros((0, 2))
            return z, z, np.zeros(0), np.zeros(0, dtype=int)
        return np.concatenate(Ps), np.concatenate(Vs), np.concatenate(Ms), np.concatenate(Os)

    def _front_blocker(self, P, owner, obstacles):
        if len(P) == 0:
            return None
        p = self.p
        front = p.robot_center_x + p.robot_length / 2.0
        m = (P[:, 0] > front) & (P[:, 0] < front + p.stop_distance) & (np.abs(P[:, 1]) < p.robot_width / 2.0 + 0.05)
        if not m.any():
            return None
        j = np.flatnonzero(m)[np.argmin(P[m, 0])]
        return obstacles[owner[j]]

    def _clear_state(self):
        self.blocked_since = None
        self.follow_since = None
        self.avoid_ref = None
        self.avoid_side = 0
        self.overtake_id = None

    def _out(self, state, reason, v, w, dt, blocker=None, t_col=None, path=None, hard=False):
        p = self.p
        if hard:
            self.v = self.w = 0.0
        else:
            grow = abs(v) > abs(self.v) and v * self.v >= 0.0
            lim = (p.accel if grow else p.brake) * dt
            self.v += float(np.clip(v - self.v, -lim, lim))
            self.w += float(np.clip(w - self.w, -p.yaw_accel * dt, p.yaw_accel * dt))
            if state == 'STOP' and abs(self.v) < 0.02:
                self.v = 0.0
        self.state, self.reason = state, reason
        return Decision(self.v, self.w, state, reason, t_col, blocker, path)
