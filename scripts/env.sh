#!/usr/bin/env bash
# Source this file, or use run.sh to select the project's isolated environment.
INHAND_SOURCE=${INHAND_SOURCE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
INHAND_RUNTIME=${INHAND_RUNTIME:-$INHAND_SOURCE/.runtime}
INHAND_VENV=${INHAND_VENV:-$INHAND_SOURCE/.venv}
INHAND_BUILD=${INHAND_BUILD:-$INHAND_SOURCE/.build/ros}
INHAND_MOSEK=${INHAND_MOSEK:-$INHAND_SOURCE/.cache/mosek}
export INHAND_SOURCE INHAND_RUNTIME INHAND_VENV INHAND_BUILD INHAND_MOSEK
export INHAND_HOME="$INHAND_SOURCE/high_level" QSIM_HOME="$INHAND_SOURCE/high_level/quasistatic_simulator"
export PATH="$INHAND_VENV/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONHOME ROS_DISTRO ROS_VERSION ROS_PYTHON_VERSION ROS_PACKAGE_PATH AMENT_PREFIX_PATH COLCON_PREFIX_PATH CMAKE_PREFIX_PATH
export PYTHONPATH="$INHAND_RUNTIME/opt/inhand-python:$INHAND_RUNTIME/opt/inhand-bindings:$INHAND_RUNTIME/opt/drake/lib/python3.8/site-packages:$INHAND_RUNTIME/opt/openrobots/lib/python3.8/site-packages:$INHAND_RUNTIME/usr/local/lib/python3.8/site-packages:$INHAND_RUNTIME/usr/local/lib/python3.8/dist-packages:$INHAND_RUNTIME/usr/lib/python3/dist-packages"
export LD_LIBRARY_PATH="$INHAND_MOSEK:$INHAND_RUNTIME/opt/drake/lib:$INHAND_RUNTIME/usr/local/lib:$INHAND_RUNTIME/opt/openrobots/lib:$INHAND_RUNTIME/native/lib:$INHAND_RUNTIME/lib/x86_64-linux-gnu:$INHAND_RUNTIME/usr/lib/x86_64-linux-gnu"
export DRAKE_RESOURCE_ROOT="$INHAND_RUNTIME/opt/drake/share"
# local_setup avoids inheriting the original machine's parent workspaces.
source "$INHAND_RUNTIME/opt/ros/foxy/local_setup.bash"
export PYTHONPATH="$INHAND_HOME/planning_through_contact:$INHAND_HOME/planner:$QSIM_HOME:$PYTHONPATH"
export INHAND_HEADLESS=${INHAND_HEADLESS:-1} MESHCAT_PORT=${MESHCAT_PORT:-7000}
export MPLBACKEND=Agg MPLCONFIGDIR=${MPLCONFIGDIR:-${TMPDIR:-/tmp}/inhand-matplotlib-$(id -u)}
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-78} ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-1}
export OPENBLAS_NUM_THREADS=${INHAND_BLAS_THREADS:-1} OMP_NUM_THREADS=${INHAND_OMP_THREADS:-1}
if [ "${INHAND_SKIP_OVERLAY:-0}" != 1 ] && [ -f "$INHAND_BUILD/install/local_setup.bash" ]; then
    source "$INHAND_BUILD/install/local_setup.bash"
fi
