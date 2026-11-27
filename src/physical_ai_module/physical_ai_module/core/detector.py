"""カメラの物体検出（YOLOX の ONNX モデルを onnxruntime で動かす）。

YOLOX は Apache-2.0。モデルは tools/get_model.sh で取得する（COCO 80 クラス）。
ここでは「何がいるか」だけを使う。距離・速度は LiDAR 側で求める。
"""
from dataclasses import dataclass

import numpy as np

COCO = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
    'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella',
    'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle',
    'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
    'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone',
    'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors',
    'teddy bear', 'hair drier', 'toothbrush')

# 判断に使う種類へまとめる（ここに無いクラスは捨てる）
LABEL_MAP = {
    'person': 'person',
    'bicycle': 'bicycle', 'motorcycle': 'bicycle',
    'car': 'vehicle', 'bus': 'vehicle', 'truck': 'vehicle',
    'dog': 'animal', 'cat': 'animal',
}


@dataclass
class Detection:
    label: str          # LABEL_MAP の値
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


class YoloxDetector:
    def __init__(self, model_path, score_thr=0.35, nms_thr=0.45, threads=2):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(model_path, so, providers=['CPUExecutionProvider'])
        inp = self.sess.get_inputs()[0]
        self.inp_name = inp.name
        self.h, self.w = int(inp.shape[2]), int(inp.shape[3])
        self.score_thr = score_thr
        self.nms_thr = nms_thr
        grids, strides = [], []
        for s in (8, 16, 32):
            hs, ws = self.h // s, self.w // s
            xv, yv = np.meshgrid(np.arange(ws), np.arange(hs))
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((hs * ws, 1), s))
        self.grids = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)

    def __call__(self, bgr):
        import cv2
        ih, iw = bgr.shape[:2]
        r = min(self.h / ih, self.w / iw)
        nh, nw = int(ih * r), int(iw * r)
        pad = np.full((self.h, self.w, 3), 114, dtype=np.uint8)
        pad[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x = pad.transpose(2, 0, 1)[None].astype(np.float32)
        out = self.sess.run(None, {self.inp_name: x})[0][0]
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(out[:, 2:4]) * self.strides
        scores = out[:, 4:5] * out[:, 5:]
        cls = scores.argmax(1)
        sc = scores[np.arange(len(cls)), cls]
        keep = sc >= self.score_thr
        if not keep.any():
            return []
        xy, wh, cls, sc = xy[keep], wh[keep], cls[keep], sc[keep]
        boxes = np.concatenate([xy - wh / 2, xy + wh / 2], 1) / r
        dets = []
        for c in np.unique(cls):
            name = LABEL_MAP.get(COCO[int(c)])
            if name is None:
                continue
            m = np.flatnonzero(cls == c)
            b = boxes[m]
            idx = cv2.dnn.NMSBoxes(
                [[float(v[0]), float(v[1]), float(v[2] - v[0]), float(v[3] - v[1])] for v in b],
                [float(s) for s in sc[m]], self.score_thr, self.nms_thr)
            for k in np.asarray(idx).reshape(-1):
                x1, y1, x2, y2 = b[k]
                dets.append(Detection(name, float(sc[m][k]),
                                      float(max(x1, 0)), float(max(y1, 0)),
                                      float(min(x2, iw - 1)), float(min(y2, ih - 1))))
        return dets
