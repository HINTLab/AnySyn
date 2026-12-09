# AnySyn: Making Unimodal Generators Any-to-Any Multimodal from Partially Observed Modalities

[![Paper](https://img.shields.io/badge/Paper-arXiv%202612.10851-b31b1b)](https://arxiv.org/abs/2612.10851)
[![Project Page](https://img.shields.io/badge/Project-Page-2f6fb3)](https://hintlab.github.io/AnySyn/)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffb000)](https://huggingface.co/HINTLab/AnySyn)
[![Code License](https://img.shields.io/badge/Code%20License-Apache%202.0-blue)](LICENSE)

<p align="center">
Guangyuan Li<sup>1,2*</sup>, Hongze Song<sup>3*</sup>, Shengbo Gao<sup>1,2</sup>, Tianming Du<sup>1,2</sup>, Shuai Ke<sup>4</sup>, Yifan Li<sup>5</sup>, Wei Zhao<sup>5</sup>, Zhiming Cui<sup>6</sup>, Jiancheng Yang<sup>1,2†</sup>
</p>

<p align="center">
<sup>1</sup>ELLIS Institute Finland, <sup>2</sup>Aalto University, <sup>3</sup>Shanghai Jiao Tong University, <sup>4</sup>University of Helsinki, <sup>5</sup>The Second Xiangya Hospital, <sup>6</sup>ShanghaiTech University
</p>

<p align="center">
<sup>*</sup>Equal contribution. <sup>†</sup>Corresponding author.
</p>

AnySyn learns one joint generative model of all modalities from partially observed data. Given any subset of modalities, including the empty one, it generates the rest.

<p align="center"><img src="assets/teaser.png" width="560" alt="Comparison between AnySyn and existing methods"></p>

*(a) Existing methods need complete samples, and either learn only part of the distribution or train from scratch. (b) AnySyn learns the joint distribution from incomplete samples of several datasets and can use a pretrained backbone. A missing modality is absent from a sample. An unavailable modality is absent from the dataset.*

## Code

AnySyn uses an existing unimodal generator as a shared backbone for all modalities and connects the modality branches with modality attention layers. It trains on complete and partially observed samples. The same model then generates all modalities, or completes the missing ones from any observed subset.

| File | Content |
|---|---|
| `anysyn/attention.py` | modality attention layer |
| `anysyn/network.py` | shared backbone (MAISI-v2 or a 2D U-Net) with a modality attention layer after every block |
| `anysyn/model.py` | training objective on the observed modalities |
| `anysyn/sampling.py` | generation and completion |
| `anysyn/codec.py` | frozen MAISI autoencoder |
| `anysyn/metrics.py`, `anysyn/mcoh.py` | evaluation metrics |
| `train.py`, `sample.py`, `evaluate.py` | entry points |

## Setup

```bash
pip install -r requirements.txt
```

The code was run with PyTorch 2.7, MONAI 1.6 and PyTorch Lightning 2.5. The MRI model starts from the released MAISI-v2 generator for brain MRI (NV-Generate-MR-Brain) and its autoencoder. Download both checkpoints from the official release.

## Data

Each split is a directory with

- `z.npy`, shape `(N, M, C, *spatial)`: the representations of the `M` modalities,
- `observed.npy`, shape `(N, M)`, bool: which modalities each sample observes,
- `spacing.npy`, shape `(N, 3)`: voxel spacing in mm (MRI only).

Entries of unobserved modalities in `z.npy` are ignored and should be zeros. For MRI, `z` holds the MAISI latents of each modality (`MaisiCodec.encode`), with `C = 4`. The 2D models use images in `[-1, 1]` or latents of a pretrained image autoencoder.

## Training

MRI. `--labels` gives the MAISI class label of each modality.

```bash
python train.py --backbone maisi --pretrained diff_unet_3d_rflow-mr-brain_v0.pt \
    --labels 9 10 11 20 --data data/train --val data/val --out runs/mrrate --batch 8 --devices 8
```

| Setting | Modalities | Labels |
|---|---|---|
| MR-RATE | T1w, T2w, FLAIR, SWI | 9 10 11 20 |
| BraTS | T1w, T1ce, T2w, FLAIR | 29 17 30 31 |
| MR-RATE + BraTS | T1w, T2w, FLAIR, SWI, T1ce | 29 30 31 32 17 |

The backbone stays frozen and only the modality attention layers are trained. For cross-dataset training, the samples of both datasets go into one directory, and `observed.npy` marks the modalities that each dataset lacks.

2D. The backbone is first trained on single-modality samples, then frozen.

```bash
python train.py --backbone unet32 --pretrain-backbone --steps 30000 --batch 256 \
    --data data/train --val data/val --out runs/backbone
python train.py --backbone unet32 --pretrained runs/backbone/backbone.pt --batch 64 \
    --data data/train --val data/val --out runs/anysyn
```

`unet32` and `unet64` take 32x32 and 64x64 images, and `unet-latent` takes 4x24x32 latents.

`--variant` also lists the two other variants of the paper, complete-only and scratch. This package implements the main variant.

## Sampling

Both tasks use one procedure. `--observed` marks the observed modalities.

```bash
# unconditional generation: the data only supply the shape and the voxel spacing
python sample.py --ckpt runs/mrrate/best.ckpt --data data/test --observed 0 0 0 0 --out generated.npy

# completion of FLAIR from T1w, T2w and SWI
python sample.py --ckpt runs/mrrate/best.ckpt --data data/test --observed 1 1 0 1 --out completed.npy
```

Sampling takes 30 Euler steps. Completion uses resampling with 2 repeats and reconstruction guidance with weight 0.2. `--autoencoder` decodes MRI latents to volumes. Completion with `--autoencoder` also needs `--volumes`, the real volumes in `[-1, 1]` in the order of `--data`. The observed modalities of the output are these volumes.

## Evaluation

`evaluate.py` reads saved real and generated samples, as volumes in `[-1, 1]` for MRI or `uint8` images for 2D.

```bash
python evaluate.py generation --real real.npy --gen generated.npy --radimagenet radimagenet_resnet50.pt
python evaluate.py completion --real real.npy --gen completed.npy --observed 1 1 0 1
python evaluate.py mcoh --train train.npy --real real.npy --gen generated.npy
```

`generation` reports FID, precision and recall per modality, `completion` reports SSIM and PSNR of the generated modalities, and `mcoh` reports Matching Coherence. `anysyn/metrics.py` also has the depth, surface normal and digit coherence metrics of the 2D benchmarks.

## Model weights

The weights of the three MRI models are on [Hugging Face](https://huggingface.co/HINTLab/AnySyn), one folder per setting.

| Setting | Modalities | Folder |
|---|---|---|
| MR-RATE | T1w, T2w, FLAIR, SWI | `mrrate/` |
| BraTS | T1w, T1ce, T2w, FLAIR | `brats/` |
| MR-RATE + BraTS | T1w, T2w, FLAIR, SWI, T1ce | `mrrate_brats/` |

The models use the MAISI-v2 backbone and autoencoder, which are downloaded from the official release (see Setup). Each folder holds the EMA weights of the modality attention layers (`attention.safetensors`) and the modalities with their class labels (`config.json`). To sample with them, pass the folder and the MAISI-v2 weights to `sample.py`.

```bash
huggingface-cli download HINTLab/AnySyn --local-dir AnySyn_weights
python sample.py --weights AnySyn_weights/mrrate --pretrained diff_unet_3d_rflow-mr-brain_v0.pt \
    --data data/test --observed 0 0 0 0 --out generated.npy
```

## Citation

```bibtex
@article{li2026anysyn,
  title   = {AnySyn: Making Unimodal Generators Any-to-Any Multimodal from Partially Observed Modalities},
  author  = {Li, Guangyuan and Song, Hongze and Gao, Shengbo and Du, Tianming and Ke, Shuai and Li, Yifan and Zhao, Wei and Cui, Zhiming and Yang, Jiancheng},
  journal = {arXiv preprint arXiv:2612.10851},
  year    = {2026}
}
```

## License

Code license: [Apache-2.0](LICENSE).
