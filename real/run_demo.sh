#!/usr/bin/env bash
# TurtleBot3 上で動かす: 真っすぐ進む上位 + Physical AI モジュール（LiDAR のみ）。
#   ~/pam_ws/tools/run_demo.sh dry  [距離 m] [速さ m/s] [秒]   判断だけ（/cmd_vel_dry に出す。モーターは動かない）
#   ~/pam_ws/tools/run_demo.sh real [距離 m] [速さ m/s] [秒]   実際に動かす
#   ~/pam_ws/tools/run_demo.sh stop                             止める
source /opt/ros/humble/setup.bash
source ~/pam_ws/install/setup.bash
export ROS_DOMAIN_ID=30
MODE=${1:-dry}
stop_robot() { timeout 3 ros2 topic pub -t 8 -r 10 /cmd_vel geometry_msgs/msg/Twist '{}' >/dev/null 2>&1; }
if [ "$MODE" = stop ]; then
  pkill -INT -f line_demo.launch.py; sleep 2; pkill -f 'physical_ai_node|line_driver'; stop_robot; echo stopped; exit 0
fi
DIST=${2:-3.0}; SPEED=${3:-0.15}; DUR=${4:-60}
if ! pgrep -f turtlebot3_ros >/dev/null; then ~/start_robot.sh >/dev/null; sleep 15; fi
D=~/pam_runs/$(date +%Y%m%d_%H%M%S)_$MODE; mkdir -p "$D"
CMD=/cmd_vel; DRY=false
[ "$MODE" = dry ] && CMD=/cmd_vel_dry && DRY=true
python3 ~/pam_ws/tools/recorder.py "$D/rec.jsonl" "$CMD" > "$D/recorder.log" 2>&1 &
REC=$!
trap 'stop_robot; kill -INT $REC 2>/dev/null' EXIT
P=$(ros2 pkg prefix physical_ai_module)/share/physical_ai_module/config/turtlebot3_burger.yaml
timeout -s INT "$DUR" ros2 launch physical_ai_module line_demo.launch.py params_file:="$P" dry_run:=$DRY \
  distance:="$DIST" speed:="$SPEED" time_limit:="$DUR" > "$D/launch.log" 2>&1
sleep 2
echo "$D"
