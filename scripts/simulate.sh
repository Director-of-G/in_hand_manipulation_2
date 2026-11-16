#!/usr/bin/env bash
set -e
source "$(dirname "$0")/env.sh"
output=${INHAND_RESULTS:-$INHAND_SOURCE/results}
mkdir -p "$output"
pids=()
cleanup() {
  local status=$? signal attempts alive pid
  trap - EXIT
  # A second Ctrl+C must not interrupt cleanup and orphan the ROS nodes.
  trap '' INT TERM
  echo 'Stopping simulation...'
  for signal in INT TERM KILL; do
    for pid in "${pids[@]}"; do
      kill -"$signal" -- "-$pid" 2>/dev/null || true
    done
    [ "$signal" = KILL ] && break
    # Allow graceful shutdown, then escalate even if a node ignores signals.
    attempts=50
    [ "$signal" = TERM ] && attempts=30
    while (( attempts > 0 )); do
      alive=0
      for pid in "${pids[@]}"; do
        if kill -0 -- "-$pid" 2>/dev/null; then alive=1; fi
      done
      [ "$alive" = 0 ] && break
      sleep 0.1
      attempts=$((attempts - 1))
    done
    [ "$alive" = 0 ] && break
  done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  return "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
# Keep the background PID available for use as the new process-group ID.
set +m
start() {
  # Bash background jobs otherwise inherit SIGINT ignored across exec.
  python -c '
import os, signal, sys
os.setsid()
signal.signal(signal.SIGINT, signal.SIG_DFL)
signal.signal(signal.SIGTERM, signal.SIG_DFL)
os.execvp(sys.argv[1], sys.argv[1:])
' "$@" &
  pids+=("$!")
}
start ros2 launch leap_ros2 launch_lowlevel.launch.py > "$output/lowlevel.log" 2>&1
start ros2 launch contact_rich_control launch_highlevel.launch.py > "$output/highlevel.log" 2>&1
echo "MeshCat port: $MESHCAT_PORT; logs: $output"
if [ "${INHAND_AUTOSTART:-1}" = 1 ]; then
    # Wait in Bash so Ctrl+C is handled immediately, including during startup.
    start python "$INHAND_SOURCE/scripts/start_demo.py"
    wait "${pids[-1]}"
fi
wait -n
