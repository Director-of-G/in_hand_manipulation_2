#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"
/usr/bin/python3 "$INHAND_SOURCE/scripts/mosek.py" --install "$INHAND_MOSEK"
command=${1:-help}
[ "$#" -eq 0 ] || shift
case "$command" in
  task)
    cd "$INHAND_HOME/planner/ddp/tasks"
    exec python "${1:-inhand_ddp_leap_zrot_cube.py}" ;;
  sim) exec "$INHAND_SOURCE/scripts/simulate.sh" ;;
  start) exec python "$INHAND_SOURCE/scripts/start_demo.py" ;;
  experiment)
    cd "$INHAND_SOURCE/low_level/ros2_ws/src/inhand_lowlevel/leap_ros2/scripts/journal"
    exec python test_system_with_reset.py "$@" ;;
  check) exec python "$INHAND_SOURCE/scripts/check_environment.py" ;;
  ros-build) exec "$INHAND_SOURCE/scripts/build_ros.sh" ;;
  python|bash|ros2) exec "$command" "$@" ;;
  *) echo 'Usage: ./scripts/run.sh {task [filename.py]|sim|start|experiment|check|ros-build|python|bash|ros2}' ;;
esac
