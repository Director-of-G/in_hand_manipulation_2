#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
source /etc/os-release
if [ "$ID:$VERSION_ID:$(uname -m)" != "ubuntu:20.04:x86_64" ]; then
    echo 'Supported native platform: Ubuntu 20.04 x86_64. Use Docker on other systems.' >&2
    exit 1
fi
packages=(python3 python3-venv python3-dev build-essential cmake ca-certificates libssl-dev libtinyxml2-dev)
missing=()
for package in "${packages[@]}"; do
    if [ "$(dpkg-query -W -f='${Status}' "$package" 2>/dev/null || true)" != 'install ok installed' ]; then
        missing+=("$package")
    fi
done
if [ "${#missing[@]}" -gt 0 ]; then
    echo "Installing system prerequisites: ${missing[*]}"
    elevate=()
    if [ "$(id -u)" -ne 0 ]; then
        command -v sudo >/dev/null || { echo 'Install sudo or ask your administrator to install the listed packages.' >&2; exit 1; }
        elevate=(sudo)
    fi
    "${elevate[@]}" apt-get update
    "${elevate[@]}" apt-get install -y --no-install-recommends "${missing[@]}"
fi
/usr/bin/python3 -c 'import sys; assert sys.version_info[:2] == (3, 8), "System Python 3.8 is required"'
/usr/bin/python3 "$root/scripts/runtime.py" "$@" --install "${INHAND_RUNTIME:-$root/.runtime}"
venv=${INHAND_VENV:-$root/.venv}
if [ ! -f "$venv/pyvenv.cfg" ]; then
    /usr/bin/python3 -m venv --without-pip "$venv"
fi
# ROS Foxy setup scripts use unset variables during prefix discovery.
set +u
source "$root/scripts/env.sh"
/usr/bin/python3 "$root/scripts/mosek.py" --install "$INHAND_MOSEK"
python "$root/scripts/check_environment.py"
"$root/scripts/build_ros.sh"
printf '\nReady. Run ./scripts/run.sh task or ./scripts/run.sh sim\n'
