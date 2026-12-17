#!/bin/bash
# Install ROS2 Jazzy on Ubuntu 24.04 (Noble)
# Run from WSL2: bash /mnt/e/my_thesis_run/octomap-project/src/version5/install_ros2_jazzy.sh

set -e   # stop on first error

echo "=============================================="
echo " ROS2 Jazzy installer — Ubuntu 24.04 (Noble)"
echo "=============================================="

# Step 1: Locale
echo "[1/6] Setting locale ..."
sudo apt update -q
sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

# Step 2: Add ROS2 apt repository
echo "[2/6] Adding ROS2 apt repository ..."
sudo apt install -y software-properties-common curl
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
http://packages.ros.org/ros2/ubuntu noble main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

# Step 3: Install ROS2 Jazzy desktop
echo "[3/6] Installing ROS2 Jazzy (this takes ~5 minutes) ..."
sudo apt update -q
sudo apt install -y ros-jazzy-desktop

# Step 4: Install extra ROS2 packages needed by V5 node
echo "[4/6] Installing nav2 and tf2 packages ..."
sudo apt install -y \
    ros-jazzy-tf2-ros \
    ros-jazzy-nav-msgs \
    ros-jazzy-sensor-msgs \
    ros-jazzy-sensor-msgs-py \
    python3-colcon-common-extensions

# Step 5: Install Python packages needed by V5 mapper
echo "[5/6] Installing Python packages ..."
sudo apt install -y python3-pip python3-dev
pip3 install --break-system-packages rosbags numba numpy pillow

# Step 6: Add ROS2 source to .bashrc so it loads automatically
echo "[6/6] Adding ROS2 to ~/.bashrc ..."
if ! grep -q "ros/jazzy" ~/.bashrc; then
    echo "" >> ~/.bashrc
    echo "# ROS2 Jazzy" >> ~/.bashrc
    echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
fi

echo ""
echo "=============================================="
echo " Installation complete!"
echo " ROS2 Jazzy is ready in WSL2."
echo ""
echo " Verify with:"
echo "   source /opt/ros/jazzy/setup.bash"
echo "   ros2 --version"
echo "=============================================="
