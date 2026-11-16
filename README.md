# Robust Model-Based In-Hand Manipulation with Integrated Real-Time Motion-Contact Planning and Tracking

[[Project Website](https://director-of-g.github.io/in_hand_manipulation_2/)]

Repository for the paper _Robust Model-Based In-Hand Manipulation with Integrated Real-Time Motion-Contact Planning and Tracking_, submitted to the International Journal of Robotics Research (IJRR).

In this repository, we provide:
- Implementation of the high-level motion-contact planner using the [CQDC model](https://github.com/pangtao22/quasistatic_simulator) and DDP solver based on [Crocoddyl](https://github.com/loco-3d/crocoddyl)
- Implementation of the low-level motion-contact tracker
- A simulator based on MuJoCo for running the planner and tracker in parallel, as well as for a quick test of the proposed framework

Hardware execution is not supported by these installation instructions. Hardware-specific development and upstream files may remain in the repository.

<div align="center">
  <img src="./docs/assets/teaser-image.png" alt="Task Snapshots" width="75%" />
</div>

## Installation

Choose one of the following:

- **[Docker (recommended)](docker/README.md)** — pull the public `v0.1.0` image or build locally, then run the planner or complete ROS + MuJoCo simulation.
- **[Build from Source](scripts/README.md)** — use a local Python environment and edit the project directly. Supports Ubuntu 20.04 x86_64 with system Python 3.8.

Both options use the supplied precompiled Drake, qsim, Pinocchio and Crocoddyl dependencies. Visualization is available in your browser through MeshCat.

The supported release covers the three documented high-level examples and the
Allegro sphere ROS + MuJoCo simulation. Native installation builds this project's
ROS packages; it does not rebuild the third-party C++ dependencies. Other examples
and hardware-specific scripts are outside the tested release scope.

## License

Original project code is provided under the [MIT License](LICENSE). The included
LEAP component is licensed under **CC BY-NC 4.0 (noncommercial use only)**.
Third-party code, models and binary dependencies retain their own licenses; see
[third-party notices](THIRD_PARTY_NOTICES.md).

## Citation

Please cite our paper if you find it helpful :)

```
@misc{jiang2025robustmodelbasedinhandmanipulation,
      title={Robust Model-Based In-Hand Manipulation with Integrated Real-Time Motion-Contact Planning and Tracking}, 
      author={Yongpeng Jiang and Mingrui Yu and Xinghao Zhu and Masayoshi Tomizuka and Xiang Li},
      year={2025},
      eprint={2505.04978},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2505.04978}, 
}
```

## Project website

The static project page is maintained in `docs/index.html`, with its styles,
scripts, poster images, figures, and paper in `docs/assets/` and `docs/documents/`.
The HTML, CSS, and JavaScript are served directly by GitHub Pages.
To publish with GitHub Pages, select **GitHub Actions** as the source under
**Settings → Pages**. The workflow in `.github/workflows/pages.yml` publishes
`docs/` when website changes are pushed to `main`, and supports manual runs.
The repository contains model symlinks, so the Pages workflow packages the
static website directory explicitly.

All 48 videos are served from Cloudflare under
`https://media.thu-irml.com/ijrr26_inhand_jyp/`. Update the teaser URLs in
`docs/index.html` and experiment URLs in `docs/assets/experiments.js` and
`docs/assets/simulation.js`. Keep directory names, capitalization, and filenames
consistent with the uploaded objects.

The page follows the system color scheme on first visit. The header's Dark Mode /
Bright Mode button saves an explicit preference in the browser. Mobile layouts
support portrait screens, horizontally scrollable experiment tabs and trials,
and touch-sized playback controls.

For a local preview, run `python -m http.server 8000 --directory docs` from the
repository root and open `http://localhost:8000/`. Internet access is needed
for video playback.
