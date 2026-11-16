#!/usr/bin/env bash
set -e
source /workspace/inhand/scripts/env.sh
if [ "$#" -eq 0 ]; then set -- sim; fi
exec /workspace/inhand/scripts/run.sh "$@"
