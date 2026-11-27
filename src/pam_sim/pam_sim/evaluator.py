"""走行を記録して採点する（真の位置で測る）。終わったら results/<run>/ に summary.yaml・timeline.csv・plot.png。"""
import csv
import datetime
import json
import math
import os

import rclpy
import yaml
from gazebo_msgs.msg import ModelStates
from rclpy.node import Node
from std_msgs.msg import String

from .world_gen import RADIUS


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


BOX = {'robot': (0.50, 0.42)}


def box_points(cx, cy, yaw, L, W, n=12):
    pts = []
    for i in range(n + 1):
        f = -0.5 + i / n
        for lx, ly in ((f * L, -W / 2), (f * L, W / 2), (-L / 2, f * W), (L / 2, f * W)):
            pts.append((cx + math.cos(yaw) * lx - math.sin(yaw) * ly, cy + math.sin(yaw) * lx + math.cos(yaw) * ly))
    return pts


def rect_circle_clearance(rx, ry, ryaw, L, W, cx, cy, r):
    dx, dy = cx - rx, cy - ry
    lx = math.cos(ryaw) * dx + math.sin(ryaw) * dy
    ly = -math.sin(ryaw) * dx + math.cos(ryaw) * dy
    ax, ay = abs(lx) - L / 2, abs(ly) - W / 2
    d = math.hypot(max(ax, 0.0), max(ay, 0.0)) + min(max(ax, ay), 0.0)
    return d - r


class Evaluator(Node):
    def __init__(self):
        super().__init__('evaluator')
        P = self.declare_parameter
        self.scen_file = P('scenario_file', '').value
        self.scen = yaml.safe_load(open(self.scen_file))
        self.robot = P('robot_entity', 'pam_robot').value
        self.L = P('robot_length', 0.37).value
        self.W = P('robot_width', 0.45).value
        self.tag = P('tag', '').value
        out = P('result_dir', '/ws/results').value
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.dir = os.path.join(out, f'run_{stamp}' + (f'_{self.tag}' if self.tag else ''))
        os.makedirs(self.dir, exist_ok=True)
        c = self.scen['course']
        self.goal_x, self.timeout, self.hw = float(c['goal_x']), float(c['timeout_s']), float(c['half_width'])
        self.length = float(c['length'])
        self.finish_mode = c.get('finish', 'goal')       # goal: goal_x に着く / dead_end: 行き止まりで止まる
        self.stopped_since = None
        self.ents = {e['name']: e for e in self.scen['entities']}
        self.min_clear = {n: math.inf for n in self.ents}
        self.min_clear['walls'] = math.inf
        self.hits = {n: 0 for n in self.min_clear}
        self.in_contact = {n: False for n in self.min_clear}
        self.states_in_window = {n: set() for n in self.ents}
        self.rows = []
        self.ent_tracks = {n: [] for n in self.ents}
        self.robot_pose = None
        self.ent_pose = {}
        self.decision = {}
        self.cycle_ms, self.det_ms = [], []
        self.t0 = None
        self.finished = False
        self.create_subscription(ModelStates, '/gazebo/model_states', self.on_states, 10)
        self.create_subscription(String, '/physical_ai/decision', self.on_decision, 20)
        self.create_timer(0.1, self.tick)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_states(self, msg):
        for i, n in enumerate(msg.name):
            p = msg.pose[i]
            if n == self.robot:
                self.robot_pose = (p.position.x, p.position.y, yaw_of(p.orientation))
            elif n in self.ents:
                self.ent_pose[n] = (p.position.x, p.position.y, yaw_of(p.orientation))

    def on_decision(self, msg):
        self.decision = json.loads(msg.data)
        if self.decision.get('cycle_ms') is not None:
            self.cycle_ms.append(self.decision['cycle_ms'])
        if self.decision.get('detector_ms') is not None:
            self.det_ms.append(self.decision['detector_ms'])

    def tick(self):
        if self.finished or self.robot_pose is None:
            return
        t = self.now()
        if self.t0 is None:
            self.t0 = t
        el = t - self.t0
        x, y, yaw = self.robot_pose
        st = self.decision.get('state', 'NONE')
        for n, e in self.ents.items():
            if n not in self.ent_pose:
                continue
            cx, cy, cyaw = self.ent_pose[n]
            self.ent_tracks[n].append((cx, cy))
            if e['type'] in BOX:
                d = min(rect_circle_clearance(x, y, yaw, self.L, self.W, px, py, 0.0)
                        for px, py in box_points(cx, cy, cyaw, *BOX[e['type']]))
            else:
                d = rect_circle_clearance(x, y, yaw, self.L, self.W, cx, cy, RADIUS[e['type']])
            self._contact(n, d)
            w = (e.get('expect') or {}).get('window')
            if w and w[0] <= x <= w[1]:
                self.states_in_window[n].add(st)
        # 壁: 車体の角の |y| の最大
        cs, sn = abs(math.cos(yaw)), abs(math.sin(yaw))
        ext = cs * self.W / 2 + sn * self.L / 2
        ext_x = cs * self.L / 2 + sn * self.W / 2
        self.front_gap = self.length - (x + ext_x)        # 奥の壁（内側の面 x = length）までのすき間
        self._contact('walls', min(self.hw - (abs(y) + ext), self.front_gap))
        blk = self.decision.get('blocker') or {}
        self.rows.append([round(el, 2), round(x, 3), round(y, 3), round(yaw, 3), st, self.decision.get('reason', ''),
                          self.decision.get('v', ''), self.decision.get('w', ''), blk.get('label', ''),
                          blk.get('distance', '')])
        if self.finish_mode == 'dead_end':
            still = self.decision.get('reason') == 'no_passage' and abs(float(self.decision.get('v') or 0.0)) < 0.01
            self.stopped_since = (self.stopped_since or el) if still else None
            if self.stopped_since is not None and el - self.stopped_since > 3.0:
                self.finish('stopped', el)
                return
        if x >= self.goal_x - 0.3:
            self.finish('goal', el)
        elif el > self.timeout:
            self.finish('timeout', el)

    def _contact(self, n, d):
        self.min_clear[n] = min(self.min_clear[n], d)
        hit = d < 0.0
        if hit and not self.in_contact[n]:
            self.hits[n] += 1
            self.get_logger().warn(f'接触: {n}（すき間 {d:.2f} m）')
        self.in_contact[n] = hit

    def finish(self, result, el):
        self.finished = True
        checks = {}
        for n, e in self.ents.items():
            ex = e.get('expect')
            if not ex:
                continue
            seen = self.states_in_window[n]
            miss = [s for s in ex.get('must', []) if s not in seen]
            bad = [s for s in ex.get('must_not', []) if s in seen]
            ok = not miss and not bad and self.hits[n] == 0
            checks[n] = {'ok': ok, 'seen': sorted(seen), 'missing': miss, 'forbidden_seen': bad,
                         'min_clearance_m': round(self.min_clear[n], 3), 'contacts': self.hits[n]}
        collisions = sum(self.hits.values())
        want = 'stopped' if self.finish_mode == 'dead_end' else 'goal'
        passed = result == want and collisions == 0 and all(c['ok'] for c in checks.values())
        states = {}
        for r in self.rows:
            states[r[4]] = states.get(r[4], 0) + 1
        summary = {
            'result': result, 'passed': passed, 'elapsed_s': round(el, 1), 'collisions': collisions,
            'tag': self.tag, 'scenarios': checks,
            'wall_min_clearance_m': round(self.min_clear['walls'], 3),
            'final_pose': [round(v, 3) for v in self.robot_pose],
            'final_front_wall_gap_m': round(self.front_gap, 3),
            'time_in_state_s': {k: round(v * 0.1, 1) for k, v in sorted(states.items())},
            'module_cycle_ms': self._stats(self.cycle_ms), 'detector_ms': self._stats(self.det_ms),
        }
        with open(os.path.join(self.dir, 'summary.yaml'), 'w') as f:
            yaml.safe_dump(summary, f, allow_unicode=True, sort_keys=False)
        with open(os.path.join(self.dir, 'timeline.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['t', 'x', 'y', 'yaw', 'state', 'reason', 'v', 'w', 'blocker', 'blocker_dist'])
            w.writerows(self.rows)
        try:
            self.plot()
        except Exception as e:
            self.get_logger().warn(f'図を作れなかった: {e}')
        self.get_logger().info(f'終了: {result}  passed={passed}  {el:.1f}s  接触 {collisions}  → {self.dir}')
        for n, c in checks.items():
            self.get_logger().info(f'  {"OK " if c["ok"] else "NG "} {n}: 状態 {c["seen"]} 最小すき間 {c["min_clearance_m"]} m')
        raise SystemExit(0)

    @staticmethod
    def _stats(v):
        if not v:
            return None
        s = sorted(v)
        return {'mean': round(sum(s) / len(s), 2), 'p95': round(s[int(0.95 * (len(s) - 1))], 2), 'max': round(s[-1], 2)}

    def plot(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        cols = {'GO': '#2ca02c', 'SLOW': '#9acd32', 'AVOID': '#ff9f0e', 'STOP': '#d62728'}
        c = self.scen['course']
        L = float(c['length'])
        segs = [(0, 22), (20, 42), (40, 62), (60, 82), (78, 100)] if L > 50 else [(-1, L + 0.5)]
        fig, axes = plt.subplots(len(segs), 1, figsize=(14, 2.3 * len(segs)), squeeze=False)
        axes = axes[:, 0]
        for ax, (a, b) in zip(axes, segs):
            ax.axhspan(-c['half_width'], c['half_width'], color='#eeeeee')
            for n, tr in self.ent_tracks.items():
                if tr:
                    xs, ys = zip(*tr)
                    ax.plot(xs, ys, color='#555555', lw=1, alpha=0.6)
                    e = self.ents[n]
                    ax.add_patch(plt.Circle(tr[-1], RADIUS[e['type']], color='#333333', alpha=0.4))
                    ax.add_patch(plt.Circle(tuple(e['pose'][:2]), RADIUS[e['type']], fill=False, color='#333333'))
                    if a <= e['pose'][0] <= b:
                        ax.text(e['pose'][0], c['half_width'] + 0.2, n, fontsize=8, ha='center')
            for s, col in cols.items():
                pts = [(r[1], r[2]) for r in self.rows if r[4] == s and a <= r[1] <= b]
                if pts:
                    xs, ys = zip(*pts)
                    ax.scatter(xs, ys, s=4, color=col, label=s)
            ax.set_xlim(a, b)
            ax.set_ylim(-c['half_width'] - 0.3, c['half_width'] + 0.8)
            ax.set_aspect('equal')
        axes[0].legend(loc='lower right', ncol=4, fontsize=8, markerscale=3)
        fig.tight_layout()
        fig.savefig(os.path.join(self.dir, 'plot.png'), dpi=90)


def main():
    rclpy.init()
    n = Evaluator()
    try:
        rclpy.spin(n)
    except SystemExit:
        pass
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
