#!/usr/bin/env bash
set -e
export INHAND_SKIP_OVERLAY=1
source "$(dirname "$0")/env.sh"
unset INHAND_SKIP_OVERLAY
mkdir -p "$INHAND_BUILD"
cd "$INHAND_BUILD"
# Never source the previous build while configuring a new one.
python -c 'import sys; from colcon_core.command import main; sys.exit(main())' build \
  --merge-install --symlink-install --executor sequential --cmake-clean-cache \
  --base-paths "$INHAND_SOURCE/low_level/ros2_ws/src" "$INHAND_SOURCE/high_level/ros2_ws/src" \
  --packages-select common_msgs my_mujoco_ros leap_ros2 allegro_hand_description leap_hand_custom_description contact_rich_control \
  --cmake-args -DBUILD_TESTING=OFF -DPython3_EXECUTABLE="$INHAND_VENV/bin/python" -DPYTHON_EXECUTABLE="$INHAND_VENV/bin/python"
