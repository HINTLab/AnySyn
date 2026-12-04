# AnySyn: Making Unimodal Generators Any-to-Any Multimodal from Partially Observed Modalities

Guangyuan Li\*, Hongze Song\*, Shengbo Gao, Tianming Du, Shuai Ke, Yifan Li, Wei Zhao, Zhiming Cui, Jiancheng Yang (\* equal contribution)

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

## Hugging Face

- [Model repository](https://huggingface.co/HINTLab/AnySyn)

## License

Code license: [Apache-2.0](LICENSE).
