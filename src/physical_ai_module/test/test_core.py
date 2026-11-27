"""ROS なしで判断ロジックを確かめる（colcon test または python3 -m pytest）。"""
import math

import numpy as np

from physical_ai_module.core.clustering import cluster_points
from physical_ai_module.core.decision import DecisionMaker, Obstacle
from physical_ai_module.core.tracker import Tracker


def disk(cx, cy, r=0.2, n=24):
    a = np.linspace(-math.pi, math.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def obs(cx, cy, r=0.2, vel=(0.0, 0.0), moving=False, label='unknown'):
    return Obstacle(points=disk(cx, cy, r), centroid=np.array([cx, cy]), radius=r,
                    vel=np.array(vel, float), moving=moving, label=label)


def run(dm, obstacles, cmd=(0.8, 0.0), steps=40, dt=0.05, t0=0.0):
    d = None
    for k in range(steps):
        d = dm.step(t0 + k * dt, cmd, obstacles, (0.0, 0.0, 0.0))
    return d


def test_clear_path_goes():
    d = run(DecisionMaker(), [obs(3.0, 2.0)])
    assert d.state == 'GO' and d.v > 0.7


def test_static_obstacle_is_avoided():
    d = run(DecisionMaker(), [obs(2.0, 0.0)])
    assert d.state == 'AVOID', d
    assert abs(d.w) > 0.1


def test_person_ahead_stops_then_avoids_after_wait():
    dm = DecisionMaker()
    person = [obs(2.0, 0.0, r=0.22, label='person')]
    d = run(dm, person, steps=20)
    assert d.state == 'STOP' and d.reason == 'yield_person'
    d = run(dm, person, steps=120, t0=1.0)
    assert d.state == 'AVOID' and d.reason == 'pass_standing'


def test_crossing_mover_stops():
    d = run(DecisionMaker(), [obs(2.0, -1.0, vel=(0.0, 0.6), moving=True)], steps=10)
    assert d.state == 'STOP' and d.reason.startswith('yield')


def test_passing_robot_in_other_lane_does_not_stop():
    d = run(DecisionMaker(), [obs(4.0, 1.6, r=0.3, vel=(-0.6, 0.0), moving=True)], steps=10)
    assert d.state in ('GO', 'SLOW'), d


def test_follow_slower_robot_ahead():
    d = run(DecisionMaker(), [obs(2.0, 0.0, r=0.3, vel=(0.3, 0.0), moving=True)], steps=30)
    assert d.state in ('SLOW', 'STOP') and d.reason.startswith('follow'), d
    assert d.v <= 0.5


def test_too_close_hard_stop():
    dm = DecisionMaker()
    dm.v = 0.8
    d = dm.step(0.0, (0.8, 0.0), [obs(0.45, 0.0, r=0.05, label='person')], (0, 0, 0))
    assert d.state == 'STOP' and d.v == 0.0


def test_sensor_timeout_stops():
    d = DecisionMaker().step(0.0, (0.8, 0.0), [], (0, 0, 0), sensors_ok=False)
    assert d.state == 'STOP' and d.reason == 'sensor_timeout'


def test_wall_beside_does_not_block():
    wall = np.stack([np.linspace(-1, 5, 120), np.full(120, 0.45)], 1)
    o = Obstacle(points=wall, centroid=wall.mean(0), radius=3.0)
    d = run(DecisionMaker(), [o])
    assert d.state in ('GO', 'SLOW'), d


def test_wall_too_close_steers_away_not_stuck():
    wall = np.stack([np.linspace(-1, 5, 120), np.full(120, 0.32)], 1)
    o = Obstacle(points=wall, centroid=wall.mean(0), radius=3.0)
    d = run(DecisionMaker(), [o])
    assert d.state in ('GO', 'SLOW', 'AVOID') and d.v > 0.0, d
    assert d.w <= 0.0     # 壁（左）から離れる向き


def test_cluster_and_track_velocity():
    tr = Tracker()
    moving = None
    for k in range(10):
        t = 0.1 * k
        pts = np.concatenate([disk(3.0 + 0.1 * k, 0.0), disk(0.0, 4.0)])
        cl = cluster_points(pts, 0.25)
        assert len(cl) == 2
        res = tr.update(np.array([c.centroid for c in cl]), [c.radius for c in cl], t)
        moving = [r for r, c in zip(res, cl) if c.centroid[1] < 1.0][0]
    assert moving.moving and 0.7 < moving.vel[0] < 1.3


def test_overtake_after_following_slow_leader():
    dm = DecisionMaker()
    lead = [obs(1.9, 0.0, r=0.3, vel=(0.3, 0.0), moving=True)]
    lead[0].track_id = 7
    d = run(dm, lead, steps=100)                     # 5 s: ついて行く
    assert d.reason == 'follow', d
    d = run(dm, lead, steps=80, t0=5.0)              # 9 s: 追い越しへ
    assert d.state == 'AVOID' and d.reason == 'overtake', d
    beside = [obs(0.2, -1.0, r=0.3, vel=(0.3, 0.0), moving=True)]
    beside[0].track_id = 7
    d = dm.step(10.0, (0.8, 0.0), beside, (0.0, 1.0, 0.0))   # 横に並んでいる間は戻らない
    assert d.state == 'AVOID' and d.reason == 'overtake', d


def test_dead_end_wall_approaches_then_stops():
    wall = np.stack([np.full(80, 1.5), np.linspace(-2, 2, 80)], 1)
    o = Obstacle(points=wall, centroid=wall.mean(0), radius=2.0)
    dm = DecisionMaker()
    d = run(dm, [o], cmd=(0.2, 0.0), steps=30)
    assert d.reason in ('dead_end_approach', 'no_passage'), d
    near = np.stack([np.full(80, 0.185 + 0.28), np.linspace(-2, 2, 80)], 1)   # 前端から 0.28 m
    o2 = Obstacle(points=near, centroid=near.mean(0), radius=2.0)
    d = run(dm, [o2], cmd=(0.2, 0.0), steps=30, t0=2.0)
    assert d.state == 'STOP' and d.reason == 'no_passage', d


def test_pole_is_passable():
    dm = DecisionMaker()
    d = run(dm, [obs(1.0, 0.0, r=0.03)], cmd=(0.2, 0.0), steps=30)
    assert d.state == 'AVOID', d


def test_wall_with_gap_is_passable_but_side_beyond_wall_is_not():
    # 前に壁、左 0.6〜1.5 m だけ開いている（幅 0.9 m）→ 通れる
    ys = np.concatenate([np.linspace(-2, 0.6, 60), np.linspace(1.5, 2, 20)])
    wall = np.stack([np.full(len(ys), 1.5), ys], 1)
    o = Obstacle(points=wall, centroid=wall.mean(0), radius=2.0)
    d = run(DecisionMaker(), [o], cmd=(0.2, 0.0), steps=30)
    assert d.state == 'AVOID', d
    # 開いている所の手前に横の壁がある（そこへは横へ動けない）→ 通れない
    side = np.stack([np.linspace(-0.2, 1.4, 40), np.full(40, 0.5)], 1)
    o2 = Obstacle(points=side, centroid=side.mean(0), radius=1.0)
    d = run(DecisionMaker(), [o, o2], cmd=(0.2, 0.0), steps=30)
    assert d.reason in ('dead_end_approach', 'no_passage'), d
