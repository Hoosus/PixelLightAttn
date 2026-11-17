# Pixel-Light Attention for Neural Many-Light Importance Sampling

### [Paper](https://doi.org/10.1145/3842511) (ACM Transactions on Graphics, SIGGRAPH Asia 2026)

This is the official implementation of our SIGGRAPH Asia 2026 paper "Pixel-Light Attention for Neural Many-Light Importance Sampling".

## Abstract
We present a neural approach for many-light importance sampling built on a pixel-light attention mechanism for guided hierarchical traversal. Prior learning-based methods confine themselves to a single coarse level of the light hierarchy and entangle pixel and light information in a single learned object, limiting how finely the sampling distribution can adapt. Our attention scores each branch via a dot product between a learnable pixel feature and a direction-aware light node feature based on spherical-harmonic bases — factorizing the two sides into separate learnable representations while remaining lightweight enough to run at every traversal step. We train all features online during rendering by minimizing a KL-divergence loss against the ideal distribution, with gradients accumulated along each path via an explicit re-traversal pass. Our method achieves consistently lower error than state-of-the-art techniques across a range of challenging scenes.

## Dependencies
- NVIDIA GPU (Turing or higher, with ray tracing support)
- OptiX 7.0+ and CUDA 12+
- CMake 3.12+ and a C++17 compiler

Tested environment: NVIDIA RTX 4090, OptiX 7.7, CUDA 13.3, GCC 14, Linux.

## Scenes
The scenes used by `src/scripts/run_experiments_cmd.py` are not part of the git repository; download the scene archive from [Google Drive](https://drive.google.com/file/d/1JO4MoP2QG7Ej5wcywxMjPwozLUcavUsG/view?usp=drive_link) and extract it into the `common` directory, so that the directory structure looks like this:
```
common/
|── scenes/
    |── amusement-v11-1/   (scene_view1.pbrt)
    |── amusement-v11-2/   (scene_view2.pbrt)
    |── amusement-v11-3/   (scene_view3.pbrt)
    |── zero-day/          (frame25.pbrt)
    |── zero-day2/         (frame180.pbrt)
    |── bistro/            (bistro_cafe.pbrt)
    |── bistro_interior-v9/ (scene.pbrt)
    |── sanmiguel/         (sanmiguel-courtyard-second-vpl-vfinal.pbrt, VPL scene)
    |── kitchen-v5/        (kitchen-v4-vpl.pbrt, VPL scene)
    |── villa-v3/          (villa-daylight-vpl.pbrt, VPL scene)
```
The three VPL scenes require setting `VPL_USED` to `true` in `src/pbrt/lightsamplers_constants.h` (followed by a rebuild), as described under [Additional settings](#additional-settings).

Some of these scenes are taken from the open-source project of a [previous work](https://github.com/pedrovfigueiredo/nis-manylights) (Neural Importance Sampling of Many Lights, SIGGRAPH 2025).

## Building
We inherit the code base from pbrt-v4. All third-party dependencies are vendored under `src/ext/`, so a plain clone is sufficient (no `--recursive` needed):
```bash
$ git clone https://github.com/Hoosus/PixelLightAttn.git
$ cd PixelLightAttn
```

We use [cmake](http://www.cmake.org/) for our build system. On Linux, configure and build with:
```bash
$ cmake -G "Unix Makefiles" \
      -DPBRT_OPTIX7_PATH=/path/to/NVIDIA-OptiX-SDK-7.7.0-linux64-x86_64 \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
      -DCMAKE_CUDA_HOST_COMPILER=g++-14 \
      -S . -B build
$ cmake --build build -j
```

Notes:
- Before compiling, set the correct `CMAKE_CUDA_ARCHITECTURES` for your GPU in the root `CMakeLists.txt`. By default it is `89` (NVIDIA RTX 4090); e.g. use `86` for an RTX 3080 Ti. See [NVIDIA's documentation](https://developer.nvidia.com/cuda-gpus) for the code of your GPU.
- Make sure CUDA is installed and in your `PATH`, and point `PBRT_OPTIX7_PATH` to your local OptiX SDK 7.x installation.
- With a recent system GCC (15/16), use GCC 14 as the C++/CUDA host compiler as above; the in-tree code does not yet compile with newer host compilers.
- On Windows with MSVC, the upstream codebase this project builds on was tested with OptiX 7.4 and CUDA 12.4 (see the [previous work](https://github.com/pedrovfigueiredo/nis-manylights)); the same workflow should apply here.

## Running
We provide a helper script, `src/scripts/run_experiments_cmd.py`, to run the code (run it from the repository root; scenes are selected by editing `test_scenes` at the top of the script). The commands used for the equal-time comparisons in the paper are:
```bash
# ours (Pixel-Light Attention)
python src/scripts/run_experiments_cmd.py --lightsampler finalneural --budget_type time --budget_value 15 --train_budget_ratio 0.3 --experiment_name ours
# Learning to Cluster baseline
python src/scripts/run_experiments_cmd.py --lightsampler varl_slcats --budget_type time --budget_value 15 --train_budget_ratio 0.5 --experiment_name varl
# Neural Importance Sampling baseline
python src/scripts/run_experiments_cmd.py --lightsampler neural_slcats --budget_type time --budget_value 15 --train_budget_ratio 0.25 --experiment_name nisml
```

Key options (see the script for the full list):
- `lightsampler`: method name(s), comma separated (see below)
- `budget_type` / `budget_value`: total rendering budget, in `spp` (samples per pixel) or `time` (seconds)
- `train_budget_ratio`: fraction of the budget spent on online training; in the paper we use `0.3` for ours, `0.5` for `varl`, and `0.25` for `neural`
- `n_runs`: number of runs per scene (for computing averages over multiple runs)
- `experiment_name`: name of the experiment under `common/outputs`

### Lightsampler Methods
This release includes the following lightsamplers:
- `uniform`: Uniform Random Sampling
- `power`: Power Heuristic Sampling
- `bvh`: Adaptive Tree Splitting (ATS) [[Estevez and Kulla 2018](https://dl.acm.org/doi/10.1145/3233305)]
- `slc`: Stochastic Lightcuts (SLC) [[Yuksel 2019](https://www.cemyuksel.com/research/stochasticlightcuts/)]
- `slcrt`: Real-Time Stochastic Lightcuts (SLCRT) [[Lin and Yuksel 2020](https://dl.acm.org/doi/10.1145/3384543)]
- `varl_slcats` (also `varl_slc`, `varl_slcrt`): Learning to Cluster for Rendering with Many Lights [[Wang et al. 2021](https://dl.acm.org/doi/10.1145/3478513.3480561)] (the suffix selects the ATS/SLC/SLCRT clustering heuristic)
- `neural_slcats` (also `neural_slc`, `neural_slcrt`): Neural Importance Sampling of Many Lights [[Figueiredo et al. 2025](https://pedrovfigueiredo.github.io/projects/manylights/SIGGRAPH_2025_Importance_Sampling/index.html)] (same suffix convention)
- `finalneural` (also `finalneural_slcats`, `finalneural_slc`, `finalneural_slcrt`): **Pixel-Light Attention (ours)** — our pixel-light attention method for guided hierarchical light-tree traversal, configured via `common/configs/finalneural.json` (same suffix convention)

For our results in the paper, we use `finalneural`; the other methods serve as baselines.

### Additional settings
The hyperparameters of our method are compile-time constants under the "FinalNeuralSampler Constants" block of `src/pbrt/lightsamplers_constants.h`; the network encoding is configured in `common/configs/finalneural.json`. Notable options include:
- `FINALNEURAL_FEATURE_DIM`: dimension of the learnable pixel feature that forms one side of the attention dot product.
- `FINALNEURAL_SH_ORDER`: order of the spherical-harmonic bases used for the direction-aware light node feature (`(order+1)^2` coefficients per node).
- `FINALNEURAL_NODE_LR` / `FINALNEURAL_ADAM_BETA1` / `FINALNEURAL_ADAM_BETA2` / `FINALNEURAL_ADAM_EPS`: learning rate and Adam hyperparameters of the online training.
- `FINALNEURAL_ALPHA_DEPTH_EXP_FALLOFF_BETA`: exponential falloff coefficient applied along the path when accumulating gradients of the re-traversal pass.
- `VPL_USED`: set to `true` to render scenes with virtual point lights (e.g. `San Miguel`, `Kitchen`, `Villa`); `false` by default.

Note that modifying a parameter in this file requires recompilation of the code to take effect.


## Citation
If our work is useful for your research, please consider citing:
```
@article{10.1145/3842511,
  author   = {Hu, Xuejun and Lu, Jinfan and Xu, Kun},
  title    = {Pixel-Light Attention for Neural Many-Light Importance Sampling},
  journal  = {ACM Trans. Graph.},
  year     = {2026},
  volume   = {45},
  number   = {6},
  articleno = {260},
  numpages = {14},
  doi      = {10.1145/3842511}
}
```

## Acknowledgements
This project is built upon the open-source project of a [previous work](https://github.com/pedrovfigueiredo/nis-manylights) (Neural Importance Sampling of Many Lights, SIGGRAPH 2025), as well as:
- [pbrt-v4](https://github.com/mmp/pbrt-v4)
- [tiny-cuda-nn](https://github.com/NVlabs/tiny-cuda-nn)

If you use this code, please also consider citing the previous work:
```
@inproceedings{NIS_ManyLights_sig25,
    title={Neural Importance Sampling of Many Lights},
    author={Figueiredo, Pedro and He, Qihao and Bako, Steve and Khademi Kalantari, Nima},
    booktitle={ACM SIGGRAPH 2025 Conference Papers},
    year={2025},
    doi = {10.1145/3721238.3730754},
}
```
