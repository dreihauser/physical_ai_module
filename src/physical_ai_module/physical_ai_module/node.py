"""Physical AI モジュール（ROS 2 ノード）。

上位（経路追従・Nav2・テレオペ…何でもよい）の速度指令を受け取り、LiDAR とカメラで周りを見て
「進む・止まる・回避する」を決めた速度指令を出す。標準メッセージだけを使うので、トピックを
remap すればどの構成にも挟める。

  入力   scan (sensor_msgs/LaserScan)            必須
         points (sensor_msgs/PointCloud2)        use_cloud: true のとき（3D LiDAR）
         image (sensor_msgs/Image か CompressedImage)  use_camera: true のとき
         camera_info (sensor_msgs/CameraInfo)    任意（無ければ camera_hfov を使う）
         odom (nav_msgs/Odometry)                任意（無ければ自分の出力を積分）
         cmd_vel_in (geometry_msgs/Twist)        上位からの指令
         ~/speed_limit (std_msgs/Float32)        任意。外から速度の上限だけを下げられる（LLM などの助言用）
  出力   cmd_vel_out (geometry_msgs/Twist)
         ~/state (std_msgs/String)               GO / SLOW / STOP / AVOID
         ~/decision (std_msgs/String)            JSON（理由・原因の物・処理時間など）
         ~/obstacle_detected (std_msgs/Bool)     障害物で止まっている間 True（既存の GO/NOGO 系に渡せる）
         ~/markers (visualization_msgs/MarkerArray)
         ~/debug_image (sensor_msgs/Image)       publish_debug_image: true のとき
"""
import json
import math
import os
import threading
import time
from dataclasses import fields

import numpy as np
import rclpy
from geometry_msgs.msg import Point, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, LaserScan, PointCloud2
from std_msgs.msg import Bool, Float32, String
from visualization_msgs.msg import Marker, MarkerArray

from .core import geometry as G
from .core.clustering import cluster_points
from .core.decision import DecisionMaker, DecisionParams, Obstacle
from .core.fusion import assign_labels, bbox_bearings, distance_from_bbox
from .core.tracker import Tracker

COLORS = {'person': (1.0, 0.2, 0.2), 'bicycle': (1.0, 0.4, 0.8), 'animal': (1.0, 0.6, 0.2),
          'vehicle': (0.6, 0.2, 1.0), 'moving': (1.0, 0.8, 0.0), 'unknown': (0.6, 0.6, 0.6)}
STATE_COLORS = {'GO': (0.2, 0.9, 0.2), 'SLOW': (0.6, 0.9, 0.2), 'AVOID': (1.0, 0.8, 0.0), 'STOP': (1.0, 0.2, 0.2)}


def default_model_path():
    try:
        from ament_index_python.packages import get_package_share_directory
        p = os.path.join(get_package_share_directory('physical_ai_module'), 'models', 'yolox_tiny.onnx')
        return p if os.path.exists(p) else ''
    except Exception:
        return ''


class PhysicalAINode(Node):
    def __init__(self):
        super().__init__('physical_ai')
        P = self.declare_parameter
        self.base_frame = P('base_frame', 'base_footprint').value
        self.rate = P('control_rate', 20.0).value
        self.use_cloud = P('use_cloud', False).value
        self.use_camera = P('use_camera', True).value
        self.use_odom = P('use_odom', True).value
        self.bypass = P('bypass', False).value              # 比較用: 判断せず指令をそのまま流す
        self.image_transport = P('image_transport', 'raw').value
        self.scan_timeout = P('scan_timeout', 0.5).value
        self.cmd_timeout = P('cmd_timeout', 0.5).value
        self.odom_timeout = P('odom_timeout', 0.5).value   # use_odom のとき odom が途切れたら止まる（駆動系のドライバが落ちた等）
        self.max_range = P('max_range', 10.0).value
        self.voxel = P('voxel', 0.08).value
        self.cluster_cell = P('cluster_cell', 0.25).value
        self.cloud_z_min = P('cloud_z_min', 0.10).value     # base_frame 基準の高さ。地面を除く
        self.cloud_z_max = P('cloud_z_max', 0.90).value     # 車体より上は無視
        self.scan_z_max = P('scan_z_max', 2.0).value
        self.self_margin = P('self_filter_margin', 0.05).value
        self.camera_hfov = P('camera_hfov', 1.2).value
        self.det_max_age = P('det_max_age', 1.0).value
        self.label_ttl = P('label_ttl', 5.0).value
        self.recent_mover_s = P('recent_mover_s', 10.0).value  # 動いていた物は止まってもこの時間は広い余裕で扱う
        self.det_range = P('det_max_range', 15.0).value
        self.publish_markers = P('publish_markers', True).value
        self.publish_debug_image = P('publish_debug_image', False).value
        # TF が無い構成向け: "x y z roll pitch yaw"（空なら TF を使う）
        self.fixed_pose = {k: P(k + '_pose', '').value for k in ('scan', 'cloud', 'camera')}
        model_path = P('model_path', '').value or default_model_path()
        det_score = P('det_score', 0.35).value
        det_threads = P('det_threads', 2).value
        trk = dict(gate=P('track_gate', 0.8).value, window=P('track_window', 0.8).value,
                   max_radius=P('track_max_radius', 1.0).value, max_age=P('track_max_age', 0.7).value,
                   moving_speed=P('track_moving_speed', 0.25).value, min_disp=P('track_min_disp', 0.12).value,
                   min_hits=P('track_min_hits', 4).value)
        dp = DecisionParams()
        for f in fields(DecisionParams):
            setattr(dp, f.name, type(getattr(dp, f.name))(P(f.name, getattr(dp, f.name)).value))
        self.dp = dp
        self.dm = DecisionMaker(dp)
        self.tracker = Tracker(**trk)

        import tf2_ros
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self._tf_cache = {}
        self._tf_warned = set()

        self.lock = threading.Lock()
        self.scan_pts = None
        self.scan_t = None
        self.cloud_pts = None
        self.cloud_t = None
        self.cmd = None
        self.cmd_t = None
        self.odom_pose = None
        self.odom_t = None
        self.ego = (0.0, 0.0, 0.0)
        self.speed_limit = None
        self.speed_limit_t = None
        self.dets = None             # (t, cam_xy, [(Detection, left, right)])
        self.det_ms = None
        self.cam_info = None
        self.stopped_published = 0
        self.last_decision = None

        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        if self.use_cloud:
            self.create_subscription(PointCloud2, 'points', self.on_cloud, qos_profile_sensor_data)
        if self.use_odom:
            self.create_subscription(Odometry, 'odom', self.on_odom, 20)
        self.create_subscription(Twist, 'cmd_vel_in', self.on_cmd, 10)
        self.create_subscription(Float32, '~/speed_limit', self.on_speed_limit, 10)
        self.pub_cmd = self.create_publisher(Twist, 'cmd_vel_out', 10)
        self.pub_state = self.create_publisher(String, '~/state', 10)
        self.pub_decision = self.create_publisher(String, '~/decision', 10)
        self.pub_obst = self.create_publisher(Bool, '~/obstacle_detected', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '~/markers', 5)

        self.detector = None
        self._running = False
        if self.use_camera:
            if not model_path or not os.path.exists(model_path):
                self.get_logger().warn(f'検出モデルが見つからない（model_path={model_path!r}）。LiDAR だけで判断する')
            else:
                try:
                    from .core.detector import YoloxDetector
                    self.detector = YoloxDetector(model_path, score_thr=det_score, threads=det_threads)
                except Exception as e:  # onnxruntime が無いなど
                    self.get_logger().warn(f'検出モデルを読めない（{e}）。LiDAR だけで判断する')
        if self.detector is not None:
            img_type = CompressedImage if self.image_transport == 'compressed' else Image
            self.create_subscription(img_type, 'image', self.on_image, qos_profile_sensor_data)
            self.create_subscription(CameraInfo, 'camera_info', self.on_camera_info, qos_profile_sensor_data)
            if self.publish_debug_image:
                self.pub_dbg = self.create_publisher(Image, '~/debug_image', 2)
            self._img_msg = None
            self._img_event = threading.Event()
            self._running = True
            self._det_thread = threading.Thread(target=self._det_loop, daemon=True)
            self._det_thread.start()

        self.create_timer(1.0 / self.rate, self.on_timer)
        self.get_logger().info(
            f'Physical AI 起動: base_frame={self.base_frame} camera={"on" if self.detector else "off"} '
            f'cloud={"on" if self.use_cloud else "off"} bypass={self.bypass}')

    # ------------------------------------------------------------------ 時刻・TF
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def sensor_tf(self, frame_id, kind):
        """センサー座標 → base_frame の (R, t)。固定ポーズ指定 → TF（静的とみなしてキャッシュ）の順。"""
        fixed = self.fixed_pose.get(kind)
        if fixed:
            v = [float(x) for x in fixed.replace(',', ' ').split()]
            return G.rpy_to_matrix(*v[3:6]), np.array(v[:3])
        if not frame_id or frame_id == self.base_frame:
            return np.eye(3), np.zeros(3)
        if frame_id in self._tf_cache:
            return self._tf_cache[frame_id]
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, frame_id, Time())
        except Exception as e:
            if frame_id not in self._tf_warned:
                self._tf_warned.add(frame_id)
                self.get_logger().warn(f'TF {self.base_frame} <- {frame_id} が取れない（{type(e).__name__}）。'
                                       f'{kind}_pose を指定するか TF を出してください')
            return None
        q, tr = tf.transform.rotation, tf.transform.translation
        val = (G.quat_to_matrix(q.x, q.y, q.z, q.w), np.array([tr.x, tr.y, tr.z]))
        self._tf_cache[frame_id] = val
        return val

    # ------------------------------------------------------------------ 入力
    def _self_filter(self, xy):
        d = self.dp
        cl = G.rect_clearance(xy, d.robot_length, d.robot_width, d.robot_center_x)
        return xy[cl > self.self_margin]

    def on_scan(self, msg):
        tf = self.sensor_tf(msg.header.frame_id, 'scan')
        if tf is None:
            return
        pts = G.scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment,
                               msg.range_min, msg.range_max, self.max_range)
        pts = G.transform3(pts, *tf)
        pts = pts[pts[:, 2] < self.scan_z_max]
        xy = self._self_filter(pts[:, :2])
        with self.lock:
            self.scan_pts, self.scan_t = xy, self.now()

    def on_cloud(self, msg):
        tf = self.sensor_tf(msg.header.frame_id, 'cloud')
        if tf is None:
            return
        from sensor_msgs_py import point_cloud2
        raw = point_cloud2.read_points_numpy(msg, field_names=('x', 'y', 'z'), skip_nans=True)
        raw = np.asarray(raw, dtype=np.float64).reshape(-1, 3)
        r = np.hypot(raw[:, 0], raw[:, 1])
        raw = raw[(r < self.max_range) & (r > 0.05)]
        pts = G.transform3(raw, *tf)
        pts = pts[(pts[:, 2] > self.cloud_z_min) & (pts[:, 2] < self.cloud_z_max)]
        xy = self._self_filter(G.voxel_downsample(pts[:, :2], self.voxel))
        with self.lock:
            self.cloud_pts, self.cloud_t = xy, self.now()

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.odom_pose = (p.x, p.y, G.yaw_from_quat(q.x, q.y, q.z, q.w))
        self.odom_t = self.now()

    def on_cmd(self, msg):
        self.cmd, self.cmd_t = (msg.linear.x, msg.angular.z), self.now()

    def on_speed_limit(self, msg):
        self.speed_limit, self.speed_limit_t = float(msg.data), self.now()

    def on_camera_info(self, msg):
        self.cam_info = msg

    def on_image(self, msg):
        self._img_msg = msg
        self._img_event.set()

    # ------------------------------------------------------------------ カメラ（別スレッド）
    @staticmethod
    def _decode(msg):
        import cv2
        if isinstance(msg, CompressedImage):
            return cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        enc = msg.encoding.lower()
        buf = np.frombuffer(msg.data, np.uint8)
        h, w = msg.height, msg.width
        if enc in ('rgb8', 'bgr8'):
            img = buf.reshape(h, msg.step)[:, :w * 3].reshape(h, w, 3)
            return img[:, :, ::-1].copy() if enc == 'rgb8' else img
        if enc in ('rgba8', 'bgra8'):
            img = buf.reshape(h, msg.step)[:, :w * 4].reshape(h, w, 4)
            return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if enc == 'rgba8' else cv2.COLOR_BGRA2BGR)
        if enc == 'mono8':
            return cv2.cvtColor(buf.reshape(h, msg.step)[:, :w], cv2.COLOR_GRAY2BGR)
        if enc in ('yuv422', 'uyvy'):
            return cv2.cvtColor(buf.reshape(h, msg.step)[:, :w * 2].reshape(h, w, 2), cv2.COLOR_YUV2BGR_UYVY)
        if enc in ('yuv422_yuy2', 'yuyv'):
            return cv2.cvtColor(buf.reshape(h, msg.step)[:, :w * 2].reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUYV)
        return None

    def _det_loop(self):
        while self._running and rclpy.ok():
            if not self._img_event.wait(0.5):
                continue
            self._img_event.clear()
            msg, self._img_msg = self._img_msg, None
            if msg is None:
                continue
            try:
                img = self._decode(msg)
                if img is None:
                    continue
                tf = self.sensor_tf(msg.header.frame_id, 'camera')
                if tf is None:
                    continue
                R, t = tf
                optical = msg.header.frame_id.endswith('optical_frame') or msg.header.frame_id.endswith('optical')
                fwd = R[:, 2] if optical else R[:, 0]
                cam_yaw = math.atan2(fwd[1], fwd[0])
                h, w = img.shape[:2]
                ci = self.cam_info
                if ci is not None and ci.k[0] > 0 and ci.width > 0:
                    sx = w / ci.width
                    fx, cx = ci.k[0] * sx, ci.k[2] * sx
                else:
                    fx, cx = (w / 2.0) / math.tan(self.camera_hfov / 2.0), w / 2.0
                t0 = time.perf_counter()
                dets = self.detector(img)
                self.det_ms = (time.perf_counter() - t0) * 1e3
                out = [(d, *bbox_bearings(d, fx, cx, cam_yaw), distance_from_bbox(d, fx, h)) for d in dets]
                self.dets = (self.now(), t[:2].copy(), out)
                if self.publish_debug_image and self.pub_dbg.get_subscription_count() > 0:
                    self._publish_debug(img, dets, msg.header)
            except Exception as e:
                self.get_logger().error(f'検出でエラー: {e}', throttle_duration_sec=5.0)

    def _publish_debug(self, img, dets, header):
        import cv2
        img = img.copy()
        for d in dets:
            cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (0, 0, 255), 2)
            cv2.putText(img, f'{d.label} {d.score:.2f}', (int(d.x1), max(int(d.y1) - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        m = Image(header=header, height=img.shape[0], width=img.shape[1], encoding='bgr8',
                  step=img.shape[1] * 3, data=img.tobytes())
        self.pub_dbg.publish(m)

    # ------------------------------------------------------------------ 制御周期
    def on_timer(self):
        t = self.now()
        t_start = time.perf_counter()
        cmd = self.cmd if (self.cmd_t is not None and t - self.cmd_t <= self.cmd_timeout) else None
        if self.bypass:
            if cmd is not None:
                self._publish_cmd(*cmd)
            return
        with self.lock:
            scan, scan_t, cloud, cloud_t = self.scan_pts, self.scan_t, self.cloud_pts, self.cloud_t
        sensors_ok = scan_t is not None and t - scan_t <= self.scan_timeout
        parts = []
        if sensors_ok:
            parts.append(scan)
        if cloud is not None and cloud_t is not None and t - cloud_t <= self.scan_timeout:
            parts.append(cloud)
            sensors_ok = True
        pts = G.voxel_downsample(np.concatenate(parts), self.voxel) if parts else np.zeros((0, 2))
        if self.use_odom and self.odom_t is not None and t - self.odom_t > self.odom_timeout:
            if not getattr(self, '_odom_warned', False):
                self.get_logger().error(f'odom が {t - self.odom_t:.1f} 秒来ない（駆動系が止まった？）。停止する')
                self._odom_warned = True
            sensors_ok = False
        elif self.odom_t is not None:
            self._odom_warned = False

        # 自分の位置（odom が無ければ自分の出力を積分）
        if self.odom_pose is not None:
            self.ego = self.odom_pose
        else:
            x, y, yaw = self.ego
            dt = 1.0 / self.rate
            self.ego = (x + self.dm.v * math.cos(yaw) * dt, y + self.dm.v * math.sin(yaw) * dt,
                        yaw + self.dm.w * dt)
        ego = self.ego

        clusters = cluster_points(pts, self.cluster_cell) if len(pts) else []
        if clusters:
            cw = G.to_world(np.array([c.centroid for c in clusters]), ego)
            tracks = self.tracker.update(cw, [c.radius for c in clusters], t)
        else:
            tracks = self.tracker.update(np.zeros((0, 2)), [], t)

        dets = self.dets
        if dets is not None and t - dets[0] <= self.det_max_age and dets[2]:
            items = [(tr, c.centroid, c.radius) for tr, c in zip(tracks, clusters) if tr is not None]
            assign_labels(items, dets[2], dets[1], t, self.det_range)
            self.dets = (dets[0], dets[1], [])   # 同じ検出で何度も付け直さない

        obstacles = []
        for tr, c in zip(tracks, clusters):
            if tr is None:
                obstacles.append(Obstacle(points=c.points, centroid=c.centroid, radius=c.radius))
            else:
                obstacles.append(Obstacle(points=c.points, centroid=c.centroid, radius=c.radius,
                                          vel=G.rotate_vec(tr.vel, -ego[2]), moving=tr.moving,
                                          label=tr.label_at(t, self.label_ttl), track_id=tr.id,
                                          recent_mover=t - tr.last_moving_t < self.recent_mover_s))
        limit = self.speed_limit if (self.speed_limit_t is not None and t - self.speed_limit_t < 1.0) else None
        d = self.dm.step(t, cmd, obstacles, ego, sensors_ok=sensors_ok, speed_limit=limit)
        if cmd is not None or self.stopped_published < int(self.rate * 0.5):
            self._publish_cmd(d.v, d.w)
            self.stopped_published = 0 if cmd is not None else self.stopped_published + 1
        ms = (time.perf_counter() - t_start) * 1e3
        self.pub_state.publish(String(data=d.state))
        stop_obst = d.state == 'STOP' and d.blocker is not None
        self.pub_obst.publish(Bool(data=bool(stop_obst)))
        info = {'t': round(t, 3), 'state': d.state, 'reason': d.reason, 'v': round(d.v, 3), 'w': round(d.w, 3),
                'cmd_in': None if cmd is None else [round(cmd[0], 3), round(cmd[1], 3)],
                't_collision': d.t_collision, 'blocker': d.blocker,
                'n_points': int(len(pts)), 'n_obstacles': len(obstacles),
                'people': sum(1 for o in obstacles if o.is_person),
                'moving': sum(1 for o in obstacles if o.moving),
                'cycle_ms': round(ms, 2), 'detector_ms': None if self.det_ms is None else round(self.det_ms, 1)}
        self.pub_decision.publish(String(data=json.dumps(info)))
        if d.state != getattr(self.last_decision, 'state', None) or d.reason != getattr(self.last_decision, 'reason', None):
            self.get_logger().info(f'{d.state:5s} {d.reason}' + (f'  ({d.blocker})' if d.blocker else ''))
        self.last_decision = d
        if self.publish_markers and self.pub_markers.get_subscription_count() > 0:
            self._publish_markers(obstacles, d)

    def _publish_cmd(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.pub_cmd.publish(m)

    def _publish_markers(self, obstacles, d):
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        clear = Marker(action=Marker.DELETEALL)
        clear.header.frame_id = self.base_frame
        arr.markers.append(clear)

        def mk(i, typ, ns):
            m = Marker(type=typ, action=Marker.ADD, id=i, ns=ns)
            m.header.frame_id, m.header.stamp = self.base_frame, stamp
            m.pose.orientation.w = 1.0
            return m

        for i, o in enumerate(obstacles):
            if not (o.moving or o.label != 'unknown'):
                continue
            col = COLORS.get(o.label if o.label != 'unknown' else ('moving' if o.moving else 'unknown'))
            m = mk(i, Marker.CYLINDER, 'obstacles')
            m.pose.position.x, m.pose.position.y, m.pose.position.z = float(o.centroid[0]), float(o.centroid[1]), 0.5
            m.scale.x = m.scale.y = max(2 * o.radius, 0.2)
            m.scale.z = 1.0
            m.color.r, m.color.g, m.color.b, m.color.a = *col, 0.5
            arr.markers.append(m)
            tx = mk(i, Marker.TEXT_VIEW_FACING, 'labels')
            tx.pose.position.x, tx.pose.position.y, tx.pose.position.z = float(o.centroid[0]), float(o.centroid[1]), 1.3
            tx.scale.z = 0.25
            tx.color.r = tx.color.g = tx.color.b = tx.color.a = 1.0
            tx.text = f'{o.label}{" %.1fm/s" % math.hypot(*o.vel) if o.moving else ""}'
            arr.markers.append(tx)
        if d.path is not None:
            m = mk(0, Marker.LINE_STRIP, 'path')
            m.scale.x = 0.05
            m.color.r, m.color.g, m.color.b = STATE_COLORS.get(d.state, (1, 1, 1))
            m.color.a = 1.0
            m.points = [Point(x=float(x), y=float(y), z=0.05) for x, y, _ in d.path]
            arr.markers.append(m)
        tx = mk(0, Marker.TEXT_VIEW_FACING, 'state')
        tx.pose.position.z = 1.2
        tx.scale.z = 0.3
        tx.color.r, tx.color.g, tx.color.b = STATE_COLORS.get(d.state, (1, 1, 1))
        tx.color.a = 1.0
        tx.text = f'{d.state} ({d.reason})'
        arr.markers.append(tx)
        self.pub_markers.publish(arr)

    def destroy_node(self):
        self._running = False
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = PhysicalAINode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
