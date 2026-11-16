# Third-party components

The root MIT license applies to original project contributions only. Existing
copyright notices and third-party license terms remain in effect. This research
distribution includes noncommercial components and must not be described as an
entirely MIT-licensed or unrestricted commercial-use distribution.

| Component | License / notice location | Notes |
| --- | --- | --- |
| Quasistatic Simulator | `high_level/quasistatic_simulator/LICENSE` (MIT) | Modified Python integration; fixed Python 3.8 bindings are supplied in the runtime. |
| Planning Through Contact | `high_level/planning_through_contact/LICENSE` (MIT) | Vendored code and project adaptations. |
| LEAP ROS package | `low_level/ros2_ws/src/inhand_lowlevel/leap_ros2/LICENSE` (CC BY-NC 4.0) | Kenny Shaw and Deepak Pathak, 2023. This repository adds/changes control, contact tracking and simulation integration. Noncommercial restriction remains. |
| LEAP simulation meshes | `third_party/licenses/LEAP-Hand-Sim-MIT.txt` | Ananye Agarwal, 2023; official LEAP Hand Sim. Exact matching files are recorded in `third_party/leap-model-provenance.json`. Project changes include mesh simplification, fingertip changes, frame/inertia adjustments, and URDF/SDF/MuJoCo conversion. |
| Dynamixel hardware examples | `low_level/ros2_ws/src/inhand_lowlevel/dynamixel_sdk/dynamixel_hardware_examples/LICENSE` (Apache-2.0) | Includes project adaptations and model resources; individual resource terms also apply. |
| Allegro model migrated from Drake | `high_level/models/migrate_from_drake/allegro_hand_description/LICENSE.TXT` | Preserve the upstream model attribution and Drake notice. |
| Drake and its bundled dependencies | Runtime `opt/drake/share/doc/` | Includes separate solver and dependency terms. The root MIT license does not replace these terms. |
| ROS Foxy, Pinocchio, Crocoddyl, eigenpy, MuJoCo, Python packages and native libraries | Runtime and companion inventory | Each retains its original license. See the release audit below. |

The LEAP package's inherited `package.xml` said MIT while its supplied LICENSE
says CC BY-NC 4.0. Its package metadata now matches the supplied LICENSE. This
release retains the noncommercial restriction and does not relicense that package.
The maintainer confirms the LEAP models originate from the official LEAP project.
36 files match the official simulation repository byte-for-byte at revision
`150bc3d4b61fd6619193ba5a8ef209f3609ced89`. This comparison does not establish the
original import revision or the provenance of every unmatched/custom resource.

## Binary runtime provenance

`scripts/runtime.json` fixes the archive SHA256 and platform ABI. The qsim and
contact controller bindings were taken from this project's commit
`6658eeb04a410e1cc94ead834418415c5aaafe00`; this is the commit storing the binaries,
not a claim about the upstream C++ source used to compile them. The exact upstream
qsim build revision is currently unknown. No changes from the external qsim
checkout are incorporated by the installer or Docker build.

The runtime was captured from the working system Python installation, not Conda.
It includes more transitive packages than the application directly imports.
Rebuilding the Docker image reuses these fixed binaries; it does not reproduce
their compilation from C++ source.

## Release audit status

The runtime inventory is recorded in `third_party/runtime-inventory.json`.
Additional existing notices for Pinocchio, Crocoddyl, GRAMPC, pygrampc and Drake
are preserved in `third_party/licenses/`. Exact source checkout revisions observed
locally are Pinocchio `42306ed023b301aafef91e2e76cb070c5e9c3f7d` and Crocoddyl
`da92f67394c07c987458a8cb24bc0e33edd64227`; these observations alone do not prove
which source built the archived libraries.

591 installed Debian packages have been matched to archived system libraries by
file hash, including resolved symlinks. Their original notices and source-package
versions are in `third_party/system-libraries/` and
`third_party/system-library-provenance.json`. A source-package link identifies
provenance; it does not by itself certify complete corresponding-source delivery.

The release runtime and image omit `libmosek64.so.10.0`. On first use,
`scripts/mosek.py` downloads MOSEK 10.0.46 directly from the vendor into a private
cache, verifying both the archive and library checksums in `scripts/mosek.json`.
MOSEK retains its vendor terms; no activation key or optimization entitlement is
provided. The documented examples do not invoke MOSEK optimization. The old
captured archive and old local images still contain MOSEK and are not release
artifacts. See `third_party/MOSEK_REVIEW.md` for the official-source review.

Dependency source locations and the companion source archive are described in
`third_party/SOURCES.md`. Publish the runtime together with the notice/source
archives and their checksums; do not describe the whole bundle as MIT-licensed.
The runtime, notice/source archives and checksums are available in the
[runtime-r2 release](https://github.com/Director-of-G/in_hand_manipulation_2/releases/tag/runtime-r2).
The public image is `ghcr.io/director-of-g/inhand:v0.1.0`; its digest and source
revision are recorded in `docker/releases.json`. The release checklist is in
`scripts/RELEASING.md`.
