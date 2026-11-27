"""実機の記録（rec.jsonl）を図にする: 最初の scan（odom 座標）・走った軌跡（状態で色分け）。"""
import json, math, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

run = sys.argv[1]
laser_x, laser_yaw = -0.032, float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
rows = [json.loads(l) for l in open(f'{run}/rec.jsonl')]
odom = [(r['t'], *r['odom']) for r in rows if 'odom' in r]
dec = [(r['t'], r['decision']) for r in rows if 'decision' in r]
scans = [(r['t'], r['scan']) for r in rows if 'scan' in r]

def pose_at(t):
    i = min(range(len(odom)), key=lambda k: abs(odom[k][0] - t))
    return odom[i][1:]

fig, ax = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={'width_ratios': [3, 2]})
cols = {'GO': '#2ca02c', 'SLOW': '#9acd32', 'AVOID': '#ff9f0e', 'STOP': '#d62728'}
for k, (t, s) in enumerate([scans[0], scans[-1]] if len(scans) > 1 else scans):
    x, y, th = pose_at(t)
    r = np.array([np.nan if v is None else v for v in s['r']])
    a = s['a0'] + s['da'] * np.arange(len(r))
    ok = np.isfinite(r) & (r > 0.1)
    lx, ly = laser_x + r[ok] * np.cos(a[ok] + laser_yaw), r[ok] * np.sin(a[ok] + laser_yaw)
    wx, wy = x + np.cos(th) * lx - np.sin(th) * ly, y + np.sin(th) * lx + np.cos(th) * ly
    ax[0].scatter(wx, wy, s=3, color='k' if k == 0 else '#1f77b4', label='scan (start)' if k == 0 else 'scan (end)')
for t, d in dec:
    x, y, th = pose_at(t)
    ax[0].scatter([x], [y], s=6, color=cols.get(d['state'], 'gray'))
x0, y0, th0 = odom[0][1:]
xe, ye, the = odom[-1][1:]
for (x, y, th), c in (((x0, y0, th0), 'gray'), ((xe, ye, the), 'red')):
    L, W, cx = 0.20, 0.21, -0.01
    pts = np.array([[cx - L / 2, -W / 2], [cx + L / 2, -W / 2], [cx + L / 2, W / 2], [cx - L / 2, W / 2], [cx - L / 2, -W / 2]])
    ax[0].plot(x + np.cos(th) * pts[:, 0] - np.sin(th) * pts[:, 1], y + np.sin(th) * pts[:, 0] + np.cos(th) * pts[:, 1], color=c)
for s, c in cols.items():
    ax[0].scatter([], [], color=c, label=s)
ax[0].set_aspect('equal'); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=8)
ax[0].set_xlim(x0 - 1.0, x0 + 3.5); ax[0].set_ylim(y0 - 1.6, y0 + 1.6)
ax[0].set_title('odom [m]  gray=start red=end')
t0 = dec[0][0]
ts = [t - t0 for t, _ in dec]
ax[1].plot(ts, [d['v'] for _, d in dec], label='v out')
ax[1].plot(ts, [(d['cmd_in'] or [0])[0] for _, d in dec], '--', label='v in')
ax[1].plot(ts, [d['w'] for _, d in dec], label='w out')
for (t, d) in dec:
    ax[1].axvspan(t - t0, t - t0 + 0.05, color=cols.get(d['state'], 'gray'), alpha=0.15, lw=0)
ax[1].legend(); ax[1].set_xlabel('s'); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(f'{run}/plot.png', dpi=80)
reasons = {}
for _, d in dec:
    reasons[d['state'] + ' ' + d['reason']] = reasons.get(d['state'] + ' ' + d['reason'], 0) + 1
print(reasons)
print('odom start', odom[0][1:], 'end', odom[-1][1:])
