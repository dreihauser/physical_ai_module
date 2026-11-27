"""2D 点のまとまり（障害物の候補）を格子のつながりで作る。"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Cluster:
    points: np.ndarray      # (k, 2)
    centroid: np.ndarray    # (2,)
    radius: float           # 重心から最も遠い点までの距離


def cluster_points(pts, cell=0.25):
    """隣り合う（8 近傍の）格子に入った点を同じまとまりにする。pts は (N, 2)。"""
    if len(pts) == 0:
        return []
    keys = np.floor(pts / cell).astype(np.int64)
    uniq, inv = np.unique(keys, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    cells = [tuple(k) for k in uniq.tolist()]
    lookup = {k: i for i, k in enumerate(cells)}
    label = [-1] * len(cells)
    n = 0
    for i in range(len(cells)):
        if label[i] >= 0:
            continue
        label[i] = n
        stack = [i]
        while stack:
            kx, ky = cells[stack.pop()]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    j = lookup.get((kx + dx, ky + dy))
                    if j is not None and label[j] < 0:
                        label[j] = n
                        stack.append(j)
        n += 1
    pl = np.asarray(label)[inv]
    order = np.argsort(pl, kind='stable')
    bounds = np.flatnonzero(np.diff(pl[order])) + 1
    out = []
    for idx in np.split(order, bounds):
        p = pts[idx]
        c = p.mean(axis=0)
        out.append(Cluster(points=p, centroid=c, radius=float(np.sqrt(((p - c) ** 2).sum(axis=1)).max())))
    return out
