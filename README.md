# Physical AI モジュール（進む・止まる・回避）

LiDAR とカメラで周りを見て、上位から来た速度指令を「進む・止まる・回避する」に作り変えて出す ROS 2 (Humble) パッケージ。
経路計画・自己位置推定・駆動系には依存しない。**上位の `cmd_vel` と駆動系の間に挟むだけ**で動く。

```
 上位（経路追従・Nav2・テレオペ…何でも）            Physical AI モジュール                      駆動系
   cmd_vel ──────────────────────────────▶ cmd_vel_in            cmd_vel_out ──────────────────▶ cmd_vel
                                 scan (2D LiDAR) ─▶  ① 点群 → まとまり → 追跡（位置・速度）
                         points (3D LiDAR, 任意) ─▶  ② カメラで種類（人・自転車・車…）を付ける
                       image / camera_info (任意) ─▶  ③ 数秒先まで予測して GO / SLOW / STOP / AVOID を決める
                                  odom (任意) ─▶
                                                     ~/state  ~/decision(JSON)  ~/obstacle_detected  ~/markers
```

- 判断はすべてロボット上で 20 Hz。1 周期 平均 約 5 ms（p95 約 20 ms）、カメラの物体検出 約 40 ms（CPU 2 スレッド）。
  クラウドの LLM（前回の実機で平均 5.9 秒）は判断の経路に入れていない。
- 標準メッセージだけを使う（独自メッセージなし）。トピック名は remap、センサーの取り付け位置は TF（無ければパラメータ）。
- カメラやモデルが無くても LiDAR だけで動く（人かどうかの区別ができなくなるだけ）。

## 判断のしかた

| 状態 | いつ | 何をする |
|---|---|---|
| **GO** | 指令どおりに進んでも数秒先までぶつからない | 指令をそのまま出す |
| **SLOW** | 前方 2.5 m に人がいる・すき間が狭い・前を同じ向きに進む物がいる | 減速（前の物には速さを合わせて間隔 1.5 m でついて行く） |
| **STOP** | 人・動く物の進路とぶつかる（道を譲る）／前端 0.3 m 以内に物／避ける道が無い／LiDAR・指令が途切れた | 止まる |
| **AVOID** | 止まっている物（すぐ）、立ち止まった人（5 秒待ってから）、遅い前の物（8 秒ついて行ってから追い越し） | 自分で避ける向き・速さを選んで進む。通り道が空いたら GO に戻り、上位が元の経路へ戻す |

1. 指令 (v, w) で進んだときの車体（長方形）の通り道を 3 秒先まで予測し、障害物とぶつかるか調べる。
   動いている物は、直近 0.8 秒の位置に直線を当てはめた速度で等速に動かして調べる。
2. ぶつかるなら原因の物で分ける: **人・自転車・動物・動いている物 → 譲る**、**止まっている物 → 避ける**。
3. 回避は (v, w) の候補を 60 通りほど試し、ぶつからないものの中から「前が開けている」「すき間が広い」「前へ進む」
   「元の進路から 1.5 m 以上ずれない」「避け始めた側を変えない」ものを選ぶ。
4. 余裕は物の種類で変える: 止まっている物 0.12 m、動いている物（と 10 秒以内に動いていた物）0.30 m、人 0.40 m。

カメラは「何がいるか」だけに使い、距離・速度は LiDAR から求める。検出枠の向き＋枠の大きさから見た距離が合う
いちばん手前の LiDAR のまとまりにラベルを付ける（人の後ろの壁や、遠くの人と重なった手前のロボットに付け間違えない）。

## 組み込み方

```bash
# ビルド（モデル取得 → colcon）
tools/get_model.sh --detector-only          # YOLOX-tiny（Apache-2.0）を src/physical_ai_module/models/ へ
colcon build --packages-select physical_ai_module
# 依存: rclpy と標準メッセージ、numpy、OpenCV、onnxruntime（pip install "onnxruntime==1.18.1" "numpy<2"）

# 起動（トピックは自分の構成に合わせて差し替える）
ros2 launch physical_ai_module physical_ai.launch.py \
    cmd_vel_in:=/cmd_vel_planner cmd_vel_out:=/cmd_vel \
    scan:=/scan points:=/velodyne_points image:=/camera/image_raw camera_info:=/camera/camera_info odom:=/odom \
    params_file:=/path/to/my_robot.yaml
```

上位の出力先を `cmd_vel_in` に向ける（上位側の remap）だけで、上位のコードは変えなくてよい。例:

| 構成 | 上位の出力を remap | モジュール |
|---|---|---|
| Nav2 | controller_server（または velocity_smoother）の `cmd_vel` → `/cmd_vel_nav` | `cmd_vel_in:=/cmd_vel_nav cmd_vel_out:=/cmd_vel` |
| Arcanain | pure_pursuit_planner の `cmd_vel_tmp` → `/cmd_vel_pp` | `cmd_vel_in:=/cmd_vel_pp cmd_vel_out:=/cmd_vel_tmp`（decision_controller はそのまま） |
| テレオペ | teleop の `cmd_vel` → `/cmd_vel_teleop` | `cmd_vel_in:=/cmd_vel_teleop cmd_vel_out:=/cmd_vel` |

機体ごとに変えるのは主に `config/physical_ai.yaml` の「機体」「センサー」欄:
`base_frame`、`robot_length` / `robot_width`、`use_cloud`、`cloud_z_min` / `cloud_z_max`（地面を除く高さ）、`image_transport`。
TF が出ていない構成では `scan_pose: "x y z roll pitch yaw"` などで取り付け位置を直接書ける。

そのほかの口:
- `~/speed_limit`（Float32）: 外から速度の上限だけを下げられる（LLM などの遅い助言はここへ。動かす方向には働けない）。
- `~/obstacle_detected`（Bool）: 障害物で止まっている間 True。既存の GO/NOGO 系に渡せる。
- `bypass: true`: 判断せず指令を素通し（比較用）。

## シミュレーション（評価）

```bash
./run_sim.sh                         # ヘッドレスで 1 回走り、results/run_*/ に採点（summary.yaml・timeline.csv・plot.png）
./run_sim.sh gui:=true rviz:=true    # 画面付き（RViz に判断・予測軌道・検出画像）
./run_sim.sh bypass:=true            # モジュールを素通し（何もしないとどうなるか）
./run_sim.sh use_camera:=false       # LiDAR だけ
./run_sim.sh --test                  # 判断ロジックの単体テスト（12 件）
```

Docker（ROS 2 Humble + Gazebo Classic + onnxruntime、GPU 不要）で動く。初回はイメージを作り、モデルと人の 3D モデルを取得する。
機体は新機体の仮モデル（幅 0.45 × 長さ 0.37 m、2D LiDAR・3D LiDAR・カメラ 640×480 10 Hz）。経路追従は y=0 の線をたどるだけで
障害物を知らない。幅 5 m・長さ 100 m の歩道で 6 つの場面に出会う（`src/pam_sim/config/scenarios.yaml`）。

### 結果（2026-11-27）

| 場面 | 期待 | LiDAR + カメラ | LiDAR だけ | モジュールなし |
|---|---|---|---|---|
| 1. 道のコーン | 避ける | ✅ 回避（すき間 0.16 m） | ✅ 0.16 m | ❌ 衝突して立ち往生 |
| 2. 横断する歩行者 | 止まって譲る | ✅ 停止（1.15 m） | ✅ 1.08 m | （到達せず） |
| 3. 隣の車線ですれ違うロボット | 止まらない | ✅ 止まらず（1.27 m） | ✅ | |
| 4. 正面から来て止まるロボット | 譲る → 避ける | ✅（0.31 m） | ✅ 0.31 m | |
| 5. 立ち止まっている人 | 待つ → 広く避ける | ✅ 5 秒待って 0.47〜0.50 m で通過 | ❌ 待たずに 0.20 m で通過 | |
| 6. 前をゆっくり進むロボット | ついて行く → 追い越す | ✅（0.39 m） | ✅ | |
| 全体 | | **合格・接触 0・165.6 秒**（2 回とも同じ） | 接触 0、場面 5 だけ不合格 | 接触 1・時間切れ |

すき間は車体と相手（人は半径 0.22 m の円、ロボットは箱、コーンは土台の半径 0.19 m）の最短距離。

## 実機での確認（TurtleBot3 Burger）

`real/` に、ロボット上で動かすスクリプトがある（`~/pam_ws/tools/` に置き、モジュールは `~/pam_ws/src/` でビルド）。
上位は `line_driver`（起動時の向きに真っすぐ進むだけ）で、避ける・行き止まりで止まるはモジュールが決める。

```bash
~/pam_ws/tools/run_demo.sh dry  3.0 0.12 30   # 判断だけ（出力は /cmd_vel_dry。モーターは動かない）
~/pam_ws/tools/run_demo.sh real 4.0 0.12 60   # 実際に動かす（距離 m・速さ m/s・制限時間 s）
~/pam_ws/tools/run_demo.sh stop
python3 real/plot_run.py <記録フォルダ> 3.14159   # 記録（rec.jsonl）を図に（第 2 引数は LiDAR の取り付け向き）
```

- 設定は `config/turtlebot3_burger.yaml`（LDS-01・5 Hz、最高 0.2 m/s、余裕 0.10 m、行き止まりでは 0.25 m 手前で止まる）。
- **この機体の LDS-01 は 180° 回って付いていた**（`real/calib_forward.py`: 5 cm 下がって周りの点が動いた向きから前を求める、
  `real/calib_rotate.py`: 少し回って左右の反転が無いことを確かめる）。TF は回っていない前提なので `scan_pose` で直接与えている。
- 2026-11-27 の 1 回目: ポールを左へ避け始めたが、約 15 秒で駆動系のドライバ（turtlebot3_ros）が OpenCR と通信できなくなり停止
  （電圧不足とみられる）。odom が途切れたら止まるようにし、低速で曲がりすぎないよう旋回の上限を下げた。

## 限界・実機に向けて

- 確かめたのはシミュレーションだけ。実機では LiDAR のノイズ・ガラス・坂（3D 点群の地面除去）・人の脚の見え方などで調整が要る。
- 人の検出は COCO の汎用モデル（YOLOX-tiny）。「他のロボット」は学習していないので、LiDAR で動いていれば「動く物」として扱う。
- 回避は元の進路から 1.5 m まで。コース幅や白線は知らないので、狭い所では `max_avoid_offset` を小さくする。
- 速度予測は等速。急に向きを変える人には、余裕（`person_margin`）と 3 秒先までの予測で備えている。

## ファイル

```
src/physical_ai_module/            ← モジュール本体（これだけを他の構成に持っていけばよい）
  physical_ai_module/core/         ROS に依存しない処理（単体テストあり）
    geometry.py clustering.py tracker.py fusion.py detector.py decision.py
  physical_ai_module/node.py       ROS 2 ノード
  launch/physical_ai.launch.py     単体起動（トピックは引数で差し替え）
  config/physical_ai.yaml          既定のパラメータ
  test/test_core.py
src/pam_sim/                       ← 評価用シミュレーション
  config/scenarios.yaml            場面の定義と合否の条件
  pam_sim/{world_gen,director,route_follower,evaluator}.py
docker/Dockerfile  run_sim.sh  tools/get_model.sh
```

ライセンス: 本パッケージ Apache-2.0。検出モデル YOLOX（Megvii, Apache-2.0）。シミュレーションの人のモデルは Gazebo Fuel の
"Walking person" / "Standing person"（CC0）。
