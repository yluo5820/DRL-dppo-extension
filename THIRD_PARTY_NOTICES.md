# Third party attribution

This project builds on [Diffusion Policy Policy Optimization](https://github.com/irom-princeton/dppo) by the DPPO authors. The official code is MIT licensed. Its exact revision and paper reference are recorded in [UPSTREAM.json](UPSTREAM.json).

`scripts/setup_upstream.py` downloads that repository into `external/dppo`, preserving its license and Git provenance. The upstream source is not vendored into this repository. Local experiment adapters inherit from its policy classes and preserve a separate unmodified reproduction path.

Pretrained weights and demonstrations are obtained from the upstream download mappings. They are not redistributed here. Robomimic, Robosuite, MuJoCo, PyTorch, and other dependencies retain their respective licenses.
