# DynMF: Neural Motion Factorization for Real-time Dynamic View Synthesis with 3D Gaussian Splatting
### [Project Page](https://agelosk.github.io/dynmf/) | [Paper](https://arxiv.org/abs/2312.00112)

[DynMF: Neural Motion Factorization for Real-time Dynamic View Synthesis with 3D Gaussian Splatting](https://agelosk.github.io/dynmf/)  
[Agelos Kratimenos](https://agelosk.github.io/),
[Jiahui Lei](https://www.cis.upenn.edu/~leijh/),
[Kostas Daniilidis](https://www.cis.upenn.edu/~kostas/)  
University of Pennsylvania  
ECCV 2024

<img src='imgs/main.jpg'/>

A dynamic scene is represented by 3D Gaussians that all move along a handful of shared
trajectories. A small MLP, queried with time only, outputs `B` trajectories (a translation
and a quaternion offset each); every Gaussian carries `B` coefficients and moves as their
linear combination:

```
mu_i(t) = mu_i + sum_j c_ij * b^mu_j(t)          q_i(t) = normalize(q_i + sum_j c_ij * b^q_j(t))
```

Scale, opacity and color do not change over time. Training first fits a static 3D-GS to all
frames for 3k iterations and then lets the Gaussians move. Because the motion is a sum of a
few trajectories, it can be edited after training by switching trajectories on and off.

## Installation

```bash
git clone --recursive https://github.com/agelosk/dynmf.git
cd dynmf
conda env create -f environment.yml
conda activate dynmf
pip install --no-build-isolation submodules/diff-gaussian-rasterization submodules/simple-knn
```

The environment uses PyTorch 2.1.2 with CUDA 11.8. Building the rasterizer with `nvcc` 11.8
needs a host `gcc` of version 11 or older (`conda install -c conda-forge gxx=11` if yours is newer).
Set `TORCH_CUDA_ARCH_LIST` (e.g. `"7.5;8.0;8.6;8.9"`) when building on a machine without a GPU.

## Data

| Dataset | Get it | Layout expected under `<root>/<scene>` |
|---|---|---|
| D-NeRF | [official release](https://www.dropbox.com/s/0bf6fl0ye2vz3vr/data.zip) | `transforms_{train,val,test}.json`, `train/ val/ test/` |
| HyperNeRF (vrig) | [official release](https://github.com/google/hypernerf/releases/tag/v0.1) | `dataset.json metadata.json scene.json points.npy camera/ rgb/2x/` |
| N3DV | [official release](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) | `poses_bounds.npy camXX.mp4`, then run `python scripts/prepare_n3dv.py <root>/<scene>` |

## Reproducing the paper's experiments

```bash
bash scripts/dnerf.sh     data/dnerf     output/dnerf       # 8 scenes at 400x400
bash scripts/hypernerf.sh data/hypernerf output/hypernerf   # 3dprinter, broom, chicken, peel-banana
bash scripts/n3dv.sh      data/n3dv      output/n3dv        # 6 scenes, cam00 is the test view
```

Each script trains every scene of the dataset, renders its test views and prints a table of
PSNR, SSIM, LPIPS, rendering FPS and training time. Scene names given after the two paths
restrict a run to those scenes, e.g. `bash scripts/dnerf.sh data/dnerf output/dnerf mutant lego`.

PSNR is averaged over the RGB channels and LPIPS uses VGG. D-NeRF scenes are evaluated on
their test split, on a white background except `hellwarrior`, which is trained and evaluated
on black.

## Training a single scene

```bash
python train.py -s data/dnerf/mutant -m output/dnerf/mutant -r 2 --white_background
python render.py -m output/dnerf/mutant
```

`render.py` writes the test renders, a video, and `results.json` with PSNR, SSIM, LPIPS (VGG
and AlexNet) and the rendering FPS.

Main options (`python train.py -h` for all):

| Option | Default | Meaning |
|---|---|---|
| `--num_bases` | 10 | number of trajectories `B` |
| `--num_freqs` | 32 | frequencies of the time encoding |
| `--basis_width`, `--basis_depth` | 256, 8 | size of the motion-basis MLP |
| `--motion_from_iter` | 3000 | iterations of static warm-up before the Gaussians move |
| `--basis_lr_init`, `--basis_lr_final` | 8e-4, 8e-6 | exponentially decayed learning rate of the basis MLP |
| `--motion_coeff_lr` | 8e-3 | learning rate of the per-Gaussian coefficients |
| `--lambda_coeff_l1`, `--lambda_sparsity`, `--lambda_rigidity` | 0 | optional coefficient regularizers; rigidity needs `pytorch3d` |

The dataset scripts list the settings used for each dataset.

## Motion editing

Each Gaussian's motion is a combination of the `B` trajectories, so trajectories can be
switched off after training. `--keep_bases` renders the scene with only the listed
trajectories moving:

```bash
python render.py -m output/dnerf/jumpingjacks --keep_bases 2,5
```

Training with `--lambda_sparsity` makes each Gaussian follow one dominant trajectory, which
gives cleaner decompositions.

## Code

| File | Contents |
|---|---|
| `motion.py` | the neural motion basis and the coefficient regularizers |
| `gaussians.py` | 3D Gaussians with motion coefficients, densification, rendering |
| `data.py` | cameras and the D-NeRF, HyperNeRF and N3DV readers |
| `train.py`, `render.py` | training; rendering, evaluation and motion editing |
| `config.py`, `utils.py` | command-line options; camera, loss and metric helpers |
| `scripts/` | per-dataset training and evaluation scripts, N3DV frame extraction |

## Citation

```bibtex
@article{kratimenos2024dynmf,
    title={DynMF: Neural Motion Factorization for Real-time Dynamic View Synthesis with 3D Gaussian Splatting},
    author={Agelos Kratimenos and Jiahui Lei and Kostas Daniilidis},
    journal={ECCV},
    year={2024}
}
```

## Acknowledgements

This code is built on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)
and is released under its license (see `LICENSE.md`). The HyperNeRF and N3DV readers follow
[4DGaussians](https://github.com/hustvl/4DGaussians), [HyperNeRF](https://github.com/google/hypernerf)
and [HexPlane](https://github.com/Caoang327/HexPlane).
