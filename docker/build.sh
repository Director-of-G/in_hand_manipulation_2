#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
revision=$(git -C "$root" rev-parse "${1:-HEAD}^{commit}")
mkdir -p "$root/docker/.build"
context=$(mktemp -d "$root/docker/.build/build.XXXXXXXX")
trap 'rm -rf "$context"' EXIT
snapshot="$context/.build/source"
mkdir -p "$snapshot"
# All build inputs come from the same commit, including scripts and Dockerfile.
git -C "$root" archive "$revision" | tar -x -C "$snapshot"
if [ ! -f "$snapshot/scripts/runtime.json" ] || [ ! -f "$snapshot/docker/Dockerfile" ]; then
    echo 'This commit predates the release installer. Commit the release files first.' >&2
    exit 1
fi
export INHAND_BUNDLE=${INHAND_BUNDLE:-$root/.cache/inhand/$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["filename"])' "$snapshot/scripts/runtime.json")}
archive=$(/usr/bin/python3 "$snapshot/scripts/runtime.py")
runtime_sha=$(/usr/bin/python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["sha256"])' "$snapshot/scripts/runtime.json")
cp --reflink=auto "$archive" "$context/.build/runtime.tar.gz"
cp "$snapshot/docker/.dockerignore" "$context/.dockerignore"
build_args=(--build-arg "SOURCE_REV=$revision" --build-arg "RUNTIME_SHA=$runtime_sha")
if [ -n "${INHAND_BASE_IMAGE:-}" ]; then
    echo 'INHAND_BASE_IMAGE overrides the pinned release base; this is a custom build.' >&2
    build_args+=(--build-arg "BASE_IMAGE=$INHAND_BASE_IMAGE")
fi
image=${INHAND_IMAGE_PREFIX:-inhand}
docker build "${build_args[@]}" -f "$snapshot/docker/Dockerfile" \
    --target dependencies -t "${image}-deps:${runtime_sha:0:12}-${revision:0:7}" "$context"
docker build "${build_args[@]}" -f "$snapshot/docker/Dockerfile" \
    --target application -t "$image:${revision:0:7}" -t "$image:latest" "$context"
printf '\nBuilt inhand:latest from %s\n' "$revision"
