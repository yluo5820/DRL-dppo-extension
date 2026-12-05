# Third party attribution

This project builds on [Diffusion Policy Policy Optimization](https://github.com/irom-princeton/dppo) by the DPPO authors. The official code is MIT licensed. Its exact revision and paper reference are recorded in [UPSTREAM.json](UPSTREAM.json).

`scripts/setup_upstream.py` downloads that repository into `external/dppo`, preserving its license and Git provenance. The upstream source is not vendored into this repository. Local experiment adapters inherit from its policy classes and preserve a separate unmodified reproduction path.

Pretrained weights and demonstrations are obtained from the upstream download mappings. They are not redistributed here. Robomimic, Robosuite, MuJoCo, PyTorch, and other dependencies retain their respective licenses.

The image `checks/results/square-screen/baseline-comparison/paper-figure5-can-square.png` is a crop of Figure 5 from Allen Z. Ren et al., *Diffusion Policy Policy Optimization*, [arXiv:2409.00588v3](https://arxiv.org/abs/2409.00588v3), licensed [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). The baseline comparison samples approximate points from the red DPPO curve and redraws them alongside our results. Changes are cropping and image-based point extraction; original per-seed data and uncertainty bands are not reproduced. The [baseline comparison](docs/BASELINE_COMPARISON.md) records the method and limitations. This attribution does not imply endorsement by the DPPO authors.
