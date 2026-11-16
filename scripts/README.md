# Build from Source

Supported platform: **Ubuntu 20.04 x86_64, system Python 3.8**.
Use [Docker](../docker/README.md) on other systems.

## Install

From the repository root:

```bash
./scripts/setup.sh
```

The script downloads the fixed dependency archive (about 753 MiB) from
[GitHub Releases](https://github.com/Director-of-G/in_hand_manipulation_2/releases/tag/runtime-r2)
and caches it in `.cache/inhand/`. To use a file downloaded separately, pass
`--bundle /path/to/inhand-runtime-ubuntu20.04-py38-x86_64-r2.tar.gz`.

The script verifies the archive, creates `.venv`, installs dependencies in
`.runtime`, and builds the project's ROS packages. It installs system build tools
with `sudo` only if they are missing. Drake, qsim, Pinocchio and Crocoddyl are
precompiled; no third-party C++ build is needed. ROS Foxy is included in the
private runtime, so a system ROS installation is not required.

The first setup also downloads MOSEK 10.0.46 directly from its vendor (about
46 MiB), verifies it and caches it in `.cache/mosek/`. It is not included in our
archive. MOSEK retains its [vendor terms](https://www.mosek.com/products/license-agreement/);
no activation key is supplied. The documented examples do not invoke its optimizer.

## Run

```bash
# High-level planner
./scripts/run.sh task inhand_ddp_leap_zrot_cube.py

# High-level + low-level + MuJoCo
./scripts/run.sh sim
```

Open **http://localhost:7000** while running. Start one example at a time.
Other high-level examples are `inhand_ddp_leap_zrot_any_cylinder.py` and
`inhand_ddp_leap_slider.py`. Simulation logs are saved in `results/`.

For the 100-target experiment, run `INHAND_AUTOSTART=0 ./scripts/run.sh sim`,
then `./scripts/run.sh experiment` in another terminal.

## Develop

Edit `high_level/` or `low_level/`, then restart the process. After changing ROS
messages or adding installed scripts, run `./scripts/run.sh ros-build`.
Use `./scripts/run.sh python ...` for your own Python commands; no Conda or manual
activation is required. `./scripts/run.sh check` checks the dependency environment.
The compiled qsim binding is fixed and is not rebuilt by this workflow.

To check all three examples and the default simulation, run
`./scripts/run.sh python scripts/validate.py`. Results are written to
`results/validation/`; convergence metrics are separate from functional checks.
