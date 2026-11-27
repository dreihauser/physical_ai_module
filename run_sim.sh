#!/usr/bin/env bash
# Physical AI モジュールの評価シミュレーションを Docker で動かす。
#   ./run_sim.sh                         ヘッドレスで 1 回走って results/ に採点結果
#   ./run_sim.sh gui:=true rviz:=true    画面付き
#   ./run_sim.sh bypass:=true            モジュールを素通し（比較用）
#   ./run_sim.sh use_camera:=false       LiDAR だけ
#   ./run_sim.sh --test                  判断ロジックの単体テストだけ
set -euo pipefail
cd "$(dirname "$0")"
IMAGE=${IMAGE:-physical_ai_module:humble}
docker image inspect "$IMAGE" >/dev/null 2>&1 || docker build -t "$IMAGE" docker
[ -f src/physical_ai_module/models/yolox_tiny.onnx ] || tools/get_model.sh
mkdir -p results
if [ "${1:-}" = "--test" ]; then
  exec docker run --rm -v "$PWD/src/physical_ai_module:/pkg" -w /pkg -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    "$IMAGE" python3 -m pytest -q -p no:cacheprovider test
fi
X11=()
case " $* " in *" gui:=true "*|*" rviz:=true "*)
  if [ -n "${DISPLAY:-}" ]; then
    X11=(-e DISPLAY="$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix)
    command -v xhost >/dev/null && xhost +local:docker >/dev/null 2>&1 || true
  fi ;;
esac
exec docker run --rm ${DOCKER_IT--it} --name "${NAME:-pam_sim_run}" --net=host --ipc=host \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-78}" -e ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}" \
  -e GAZEBO_MASTER_URI="http://localhost:${GZ_PORT:-11346}" -e PYTHONDONTWRITEBYTECODE=1 \
  "${X11[@]}" -v "$PWD/src:/ws/src:ro" -v "$PWD/results:/ws/results" -e HOST_IDS="$(id -u):$(id -g)" \
  "$IMAGE" bash -lc "trap 'chown -R \$HOST_IDS /ws/results' EXIT; if [ -z \"\$DISPLAY\" ]; then Xvfb :99 -screen 0 1280x1024x24 >/dev/null 2>&1 & export DISPLAY=:99; fi; \
    source /opt/ros/humble/setup.bash && source /usr/share/gazebo/setup.sh && \
    mkdir -p /tmp/ws && cd /tmp/ws && ln -sfn /ws/src src && \
    colcon build --symlink-install --packages-select physical_ai_module pam_sim >/tmp/build.log 2>&1 || { cat /tmp/build.log; exit 1; }; \
    source install/setup.bash && ros2 launch pam_sim sim.launch.py $*"
