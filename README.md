# SHrank: A Memory-Efficient Optimizer for Spherical Harmonics in 3D Gaussian Splatting
![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?logo=PyTorch&logoColor=white)&nbsp;
![CUDA](https://img.shields.io/badge/-CUDA-76B900?logo=NVIDIA&logoColor=white)&nbsp;
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)

> __SHrank: A Memory-Efficient Optimizer for Spherical Harmonics in 3D Gaussian Splatting__  
> [Rahul Goel](https://rahulgoel.xyz), [Ahmed H. Mahmoud](https://ahdhn.github.io), [Jonathan Ragan-Kelley](https://people.csail.mit.edu/jrk/), [Frédo Durand](https://people.csail.mit.edu/fredo/)  
> MIT CSAIL  
> __[Project page](https://rahul-goel.github.io/shrank)&nbsp;| [Paper (arXiv)](https://arxiv.org/abs/2611.38391)__

This is the official code release of SHrank.
Adam keeps two moments for every spherical-harmonics (SH) coefficient, and those moments are a large share of the
memory used to train 3D Gaussian Splatting. SHrank replaces Adam for the SH coefficients only:

- it drops the first moment;
- it keeps one second moment per Gaussian, pooled over all its SH coefficients;
- it rebuilds the rank-1 SH gradient on the fly from dL/dcolor, so the SH gradient is never stored;
- it stores the higher-order (SH-rest) coefficients in float16.

All of this runs in one fused kernel inside the backward pass.
Means, scales, rotations and opacities keep the regular fused Adam.
The SH parameters and their optimizer state shrink from 576 to 106 bytes per Gaussian.


## Built on Faster-GS

This repository is a fork of the `FasterGSFused` branch of
[Faster-GS](https://github.com/nerficg-project/faster-gaussian-splatting) by Hahlbohm et al.
SHrank is a single commit on top of upstream
[`57da398`](https://github.com/nerficg-project/faster-gaussian-splatting/commit/57da398).

__Version note:__ the experiments in the paper used an older `FasterGSFused` commit.
This release is based on the latest upstream commit, so it includes upstream's improvements since then.
Absolute timings and memory may therefore differ somewhat from the numbers in the paper.


## Installation

SHrank is a method for the [NeRFICG](https://github.com/nerficg-project/nerficg) framework, just like Faster-GS.

### Requirements

- An NVIDIA GPU (AMD GPUs through ROCm are supported by the upstream build, but this release has only been tested on NVIDIA)
- Linux (preferred) or Windows
- A recent CUDA SDK ([CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive) recommended) and a compatible C++ compiler
- [Anaconda / Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install)

### Setup

1. Set up the [NeRFICG framework](https://github.com/nerficg-project/nerficg) and its Conda environment, following its README.
2. Clone this repository into the framework's methods directory.
   The method keeps upstream's name, `FasterGSFused`, so the directory must have that name:
   ```shell
   git clone https://github.com/rahul-goel/shrank.git src/Methods/FasterGSFused
   ```
3. Install the method's dependencies and CUDA extensions:
   ```shell
   python ./scripts/install.py -m FasterGSFused
   ```
   _Note: the framework decides on the fly which extra modules it needs. This can cause spurious errors that interrupt
   the installation; if that happens, rerun the command before investigating further._


## Usage

Train on a scene:
```shell
python ./scripts/train.py -c src/Methods/FasterGSFused/fastergsfused_garden.yaml DATASET.PATH=<path>/mipnerf360/garden
```

The method works with all NeRFICG scripts in `scripts/`:

- `train.py`, `sequential_train.py` and `benchmark.py` for training;
- `inference.py` for evaluation;
- `convert_to_ply.py` to export a trained model as .ply;
- `gui.py` for interactive viewing.

Exported .ply files and the `sh_coefficients` of a trained model are float32, so they work with existing 3DGS viewers.
See the [NeRFICG repository](https://github.com/nerficg-project/nerficg) for details.


## Acknowledgements

This code is built on [Faster-GS](https://github.com/nerficg-project/faster-gaussian-splatting) by
Florian Hahlbohm, Linus Franke, Martin Eisemann and Marcus Magnor, and on the
[NeRFICG](https://github.com/nerficg-project/nerficg) framework. We thank the authors for releasing them.
The SH evaluation in `shrank.cuh` is adapted from Faster-GS, which in turn adapted it from
[tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn) (BSD-3-Clause).


## License and Citation

This project is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)), like Faster-GS.

If you use this code, please cite SHrank:
```bibtex
@misc{goel2026shrank,
  title         = {{SHrank}: A Memory-Efficient Optimizer for Spherical Harmonics in 3D Gaussian Splatting},
  author        = {Rahul Goel and Ahmed H. Mahmoud and Jonathan Ragan-Kelley and Fr{\'e}do Durand},
  year          = {2026},
  eprint        = {2611.38391},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.38391},
}
```
and Faster-GS, on which it is built:
```bibtex
@misc{hahlbohm2026fastergs,
  title         = {Faster-GS: Analyzing and Improving Gaussian Splatting Optimization},
  author        = {Florian Hahlbohm and Linus Franke and Martin Eisemann and Marcus Magnor},
  year          = {2026},
  eprint        = {2602.09999},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2602.09999},
}
```
