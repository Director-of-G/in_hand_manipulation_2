# Maintainer release checklist

User installation instructions are in [README.md](README.md) and
[../docker/README.md](../docker/README.md). Keep release bookkeeping here.

1. Resolve the distribution audit in `THIRD_PARTY_NOTICES.md`. Preserve notices
   and provide any source materials required by bundled dependencies' licenses.
   Verify the release runtime and every image layer omit MOSEK binaries. Build
   without calling `run.sh`; it downloads MOSEK only in the user's runtime cache.
2. Run `python3 scripts/package_release.py` to prepare the runtime, third-party
   notice/source archives and `SHA256SUMS` in `dist/`. Publish all four as immutable
   GitHub Release assets.
   Set `runtime.json`'s URL to that versioned asset. Never replace an existing
   release archive with different bytes.
3. Commit the application, configuration, documentation and packaging together.
   Build with `./docker/build.sh <commit>`. All inputs except the verified binary
   archive come from that commit. Building old pre-installer commits requires
   their historical tooling.
4. In a fresh Ubuntu 20.04 x86_64 environment with no ROS, Conda or project cache,
   clone that commit, run `./scripts/setup.sh`, then run:

   ```bash
   ./scripts/run.sh python scripts/validate.py
   ```

   This runs regressions, all three high-level tasks, default simulation, MeshCat
   HTTP/WebSocket checks and a stop/restart check. Logs and metrics go to
   `results/validation/`. Success means functional operation; orientation error
   and the 5-degree convergence result are reported separately. The 100-target
   paper experiment is not part of this smoke test.
5. Run the same checks in the image:

   ```bash
   mkdir -p results
   docker run --rm --init -p 127.0.0.1:7000:7000 \
     -v inhand-mosek:/opt/inhand/mosek \
     -v "$PWD/results:/workspace/inhand/results" inhand:<commit-short> \
     python scripts/validate.py
   ```

   While simulation is running, also open the mapped host port. The in-container
   HTTP check alone does not verify host port forwarding.
6. Tag and push the application image to `ghcr.io/director-of-g/inhand:<version>`.
   Make the package public. Record the image digest, source commit, base image
   digest, runtime SHA256 and validation results in the release notes.
7. From a checkout without cached artifacts, verify anonymous runtime download,
   local Docker build and anonymous image pull using the published instructions.
   Only then label the release validated. Do not claim full paper reproduction
   without separately running and reporting that evaluation.

Generate the binary inventory with:

```bash
python3 scripts/audit_runtime.py dist/inhand-runtime-ubuntu20.04-py38-x86_64-r2.tar.gz \
  --output third_party/runtime-inventory.json
```

The inventory records embedded metadata and library hashes. It is not a license
clearance report or a recipe for rebuilding the C++ dependencies.
