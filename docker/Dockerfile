# Physical AI モジュールの開発・シミュレーション環境（ROS 2 Humble + Gazebo Classic + onnxruntime）
FROM osrf/ros:humble-desktop
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-humble-gazebo-ros-pkgs ros-humble-sensor-msgs-py \
      python3-opencv python3-yaml python3-numpy python3-pip python3-pytest python3-matplotlib xvfb \
    && rm -rf /var/lib/apt/lists/*
# 物体検出（YOLOX の ONNX）を CPU で動かす。numpy 2 は ROS Humble の cv_bridge などと合わないので 1.x に留める
RUN pip3 install --no-cache-dir "onnxruntime==1.18.1" "numpy<2"
RUN echo 'source /opt/ros/humble/setup.bash' >> /root/.bashrc && \
    echo 'source /usr/share/gazebo/setup.sh' >> /root/.bashrc && \
    echo '[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash' >> /root/.bashrc
WORKDIR /ws
