# Docker

The image uses Linux x86_64 and shows visualization at **http://localhost:7000**.
MuJoCo runs without a window. Running the published image does not require a
source checkout; local builds and development use the repository root.

## Pull (recommended)

Download the published image; no GitHub login is required:

```bash
docker pull ghcr.io/director-of-g/inhand:v0.1.0
```

The fixed image digest and source revision are recorded in [releases.json](releases.json).

On first use, the container downloads the fixed MOSEK library directly from its
vendor (about 46 MiB). The `inhand-mosek` volume below caches it for later runs.
The published runtime/image contains no MOSEK binary or activation key. MOSEK
retains its [vendor terms](https://www.mosek.com/products/license-agreement/).

## High-level planner

```bash
docker run --rm --init -p 127.0.0.1:7000:7000 \
  -v inhand-mosek:/opt/inhand/mosek \
  ghcr.io/director-of-g/inhand:v0.1.0 task inhand_ddp_leap_zrot_cube.py
```

Other examples: `inhand_ddp_leap_zrot_any_cylinder.py` and
`inhand_ddp_leap_slider.py`. Open the browser while the script is running.

## ROS + MuJoCo

```bash
mkdir -p results
docker run --rm --init --name inhand-demo \
  -p 127.0.0.1:7000:7000 \
  -v inhand-mosek:/opt/inhand/mosek \
  -v "$PWD/results:/workspace/inhand/results" \
  ghcr.io/director-of-g/inhand:v0.1.0 sim
```

The high-level planner, low-level controller and simulator start together.
The default task rotates a sphere with the Allegro hand. Logs are saved in
`results/`. Press Ctrl-C to stop.

This is a functional demonstration, not a guaranteed convergence benchmark.
The default target is the first quaternion in the supplied 100-target set; see
[validation instructions](../scripts/RELEASING.md) for measuring its error.

To run the 100-target experiment, start the container with
`-e INHAND_AUTOSTART=0`, then use another terminal:

```bash
docker exec -it inhand-demo /entrypoint.sh experiment
```

## Build locally

From the repository root:

```bash
./docker/build.sh
```

The script downloads and verifies the fixed dependency archive (about 753 MiB)
from [GitHub Releases](https://github.com/Director-of-G/in_hand_manipulation_2/releases/tag/runtime-r2)
and caches it in `.cache/inhand/`. For an existing archive, prefix the command with
`INHAND_BUNDLE=/path/to/inhand-runtime-ubuntu20.04-py38-x86_64-r2.tar.gz`.

The build uses a snapshot of the latest Git commit, including its Dockerfile and
scripts. Use `./docker/build.sh HEAD` to build the current committed source.
The published v0.1.0 image's original source revision is recorded in
`docker/releases.json`; that revision is part of the archived Git history.
Allow about 10 GB of free space in Docker's data directory for the first build. To run your local build,
replace `ghcr.io/director-of-g/inhand:v0.1.0` above with `inhand:latest`.

## Develop with your checkout

From the repository root:

```bash
docker run --rm -it --init -p 127.0.0.1:7000:7000 \
  -v inhand-mosek:/opt/inhand/mosek \
  -v "$PWD:/workspace/inhand" -v inhand-ros-build:/workspace/ros-build \
  ghcr.io/director-of-g/inhand:v0.1.0 bash
```

Inside the container, run `./scripts/build_ros.sh`, then `./scripts/run.sh sim`.
Python edits take effect after restarting the process. Rebuild ROS packages after
changing messages; the dependency image does not need rebuilding.
