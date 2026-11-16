# Dependency source availability

Normal installation uses precompiled dependencies and does not compile these
sources. This index accompanies the binary distribution so recipients can find
the original source and license materials separately from application development.

- `system-library-provenance.json` identifies exact Debian source package names
  and versions for the byte-matched runtime libraries, with links to their Ubuntu
  source publication pages. Those pages provide the original source archives,
  Debian/Ubuntu changes and build metadata. The `system-libraries/` notices and
  `common-licenses/` texts preserve the supplied terms, including GPL/LGPL terms.
  These source packages are hosted by Ubuntu/Launchpad, not mirrored in this repo.
- `drake-source-provenance.json` fixes the source archives for Ipopt, Clp,
  CoinUtils and CSDP used by the captured Drake revision, plus its build recipes.
- `pip-source-provenance.json` fixes the ECOS 2.0.14 source distribution.
- The release asset `inhand-third-party-sources-r2.tar.gz` contains the preceding
  five upstream source archives and the recorded Drake build recipes. Source
  archive checksums are verified by `scripts/package_release.py`.
- Drake's own source is at
  https://github.com/RobotLocomotion/drake/tree/da969f5c8f97e661c6ca9450d0cff0b52a240619.
  Pinocchio and Crocoddyl provenance is described in the root notices. qsim's
  original C++ build revision is unknown; the release only fixes its binary hash.

The Docker base is the pinned OSRF ROS Ubuntu 20.04 image named in the Dockerfile.
Its package notices remain in the base image; upstream Docker build definitions
are at https://github.com/osrf/docker_images. This source index is not a claim that
all original C++ builds can be reproduced from this repository.
