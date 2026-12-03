# AFR: Antithetic Flow-Matching Residuals for Multi-Class Anomaly Detection

**Paper:** [arXiv:2612.01546](https://arxiv.org/abs/2612.01546) | **Models:** [Hugging Face](https://huggingface.co/Vshayan3/AFR) and [GitHub releases](https://github.com/Vshayan/Antithetic-Flow-Matching/releases)

AFR detects and localizes defects with one flow-matching model trained on the normal images of all categories of a dataset, without
category labels. The model works on frozen DINOv2 patch features. To score a test image, its features are noised at 10 levels with one
antithetic noise pair (+e, -e), shared by all levels, the model predicts the clean features from each noisy version, and the anomaly score
of a patch is the average over levels of its pair-mean residual, with every channel divided by its normal variance:

```
x_t = t x + (1 - t) e,   t_j = (2j - 1)/21,  j = 1..10      (t = 1 is clean)
r_j = (f(x_t(+e), t_j) + f(x_t(-e), t_j)) / 2 - x          pair-mean residual of a patch
d_j = mean_c r_jc^2 / v_jc                                 v_jc: variance of r_jc over held-out normal patches
S   = sqrt(mean_j d_j)                                     patch score
```

Patch scores are upsampled to 256 x 256 and smoothed with a Gaussian (sigma = 4 pixels). The image score is the maximum of the map plus the
mean of its top 1%. Scoring needs 20 network calls per image (36 ms on one H100 NVL GPU in bfloat16, including DINOv2).

## Results

Multi-class setting, one model per dataset. Metrics are averaged over categories. mAD is the mean of the seven metrics.
The region is the central 392 x 392 crop of the 448 x 448 resize used by INP-Former and Dinomaly, resampled to 256 x 256.
*Loose masks* follow the mask resizing of Dinomaly's and INP-Former's evaluation code (bilinear, every nonzero pixel counts as defective),
*strict masks* are resized by nearest neighbor (see `afr/evaluate.py`).

| Dataset | Masks | I-AUROC | I-AP | I-F1max | P-AUROC | P-AP | P-F1max | AUPRO | mAD |
|---|---|---|---|---|---|---|---|---|---|
| MVTec AD | loose  | 99.70 | 99.78 | 99.40 | 98.67 | 73.40 | 71.69 | 96.12 | 91.25 |
| VisA     | loose  | 99.12 | 99.26 | 96.63 | 99.15 | 58.44 | 57.56 | 95.82 | 86.57 |
| BTAD     | loose  | 97.36 | 99.05 | 97.07 | 98.41 | 76.25 | 70.04 | 82.07 | 88.61 |
| MVTec AD | strict | 99.70 | 99.78 | 99.40 | 98.63 | 70.16 | 69.81 | 95.89 | 90.48 |
| VisA     | strict | 99.12 | 99.26 | 96.63 | 99.18 | 53.98 | 54.22 | 96.00 | 85.48 |
| BTAD     | strict | 97.36 | 99.05 | 97.07 | 98.48 | 74.66 | 68.97 | 81.65 | 88.17 |

On the full 256 x 256 image with strict masks, mAD is 90.28 (MVTec AD), 85.38 (VisA) and 87.85 (BTAD).
Running the released checkpoints with this code gives these numbers to within 0.01 points. The small differences come from bfloat16
arithmetic with different batch sizes.

## Installation

```bash
git clone https://github.com/Vshayan/Antithetic-Flow-Matching && cd Antithetic-Flow-Matching
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

DINOv2 (ViT-B/14 with registers) is loaded with `torch.hub` from a pinned commit of `facebookresearch/dinov2` on first use.
A GPU with about 30 GB of memory is enough for training (batch 128 with gradient checkpointing). Scoring needs much less.

## Data

| Dataset | Source | Expected folder |
|---|---|---|
| MVTec AD | https://www.mvtec.com/company/research/datasets/mvtec-ad | `mvtec_anomaly_detection/<category>/{train,test,ground_truth}` |
| VisA | https://github.com/amazon-science/spot-diff | `VisA_20220922/<category>/...` with `split_csv/1cls.csv` (official split) |
| BTAD | http://avires.dimi.uniud.it/papers/btad/btad.zip | `BTAD/BTech_Dataset_transformed/<01,02,03>/{train,test,ground_truth}` |

Put the three folders in one directory and point `AFR_DATA_ROOT` to it, or set `AFR_MVTEC_ROOT`, `AFR_VISA_ROOT` and `AFR_BTAD_ROOT`
separately. Everything the code writes (features, runs, passes, results) goes to `AFR_WORK` (default `./work`).

```bash
export AFR_DATA_ROOT=/path/to/datasets
export AFR_WORK=/path/to/afr_work
```

Ten percent of the training images of every category (at least 5) are held out as normal validation images for the channel variances.
The flow model is trained on the rest. The held-out images used in the paper are listed in `splits/<dataset>_val_normal.json`.

## Quick start with the released checkpoints

Download `afr_mvtec.pt`, `afr_visa.pt` and `afr_btad.pt` (EMA weights, about 520 MB each) into `checkpoints/`, either from
[Hugging Face](https://huggingface.co/Vshayan3/AFR):

```bash
pip install huggingface_hub
huggingface-cli download Vshayan3/AFR afr_mvtec.pt afr_visa.pt afr_btad.pt --local-dir checkpoints
```

or from the [releases page](https://github.com/Vshayan/Antithetic-Flow-Matching/releases). Then:

```bash
python -m afr.features --dataset mvtec                          # DINOv2 features of all splits, about 9 GB for MVTec AD
python -m afr.score    --dataset mvtec --ckpt checkpoints/afr_mvtec.pt
python -m afr.evaluate --dataset mvtec --save-maps              # full image, crop with strict masks, crop with loose masks
```

`afr.evaluate` prints the category means and writes `metrics.csv` and `per_category.csv` to `$AFR_WORK/results/mvtec/`.
Replace `mvtec` by `visa` or `btad` for the other datasets.

## Training

```bash
python -m afr.train --config configs/mvtec.yaml          # 40k steps
python -m afr.train --config configs/btad.yaml           # 20k steps
python -m afr.train --config configs/visa.yaml           # 40k steps, then
python -m afr.train --config configs/visa_continue.yaml  # continued to 95k steps from the 40k EMA weights (fresh optimizer)
```

Runs are written to `$AFR_WORK/runs/<config name>/` with EMA checkpoints in `ckpt/`. Training can be paused with `kill -USR1 <pid>` and
resumed exactly by running the same command again. On a shared H100 NVL, 40k steps took about 18 hours.
To score your own run: `python -m afr.score --dataset mvtec --ckpt $AFR_WORK/runs/mvtec/ckpt/ema_step40000.pt`.

## Reproducing the paper

| What | Command |
|---|---|
| AFR rows of the main table, strict-mask and full-image tables, per-category tables | `python -m afr.score` and `python -m afr.evaluate --save-maps` per dataset |
| Ablation table and the single-level curve (also: per-level noise, channel spread) | `python scripts/ablation.py --dataset mvtec --ckpt checkpoints/afr_mvtec.pt [--denoiser name=ckpt ...]` |
| INP-Former and Dinomaly with our metric code, strict and loose masks | see `scripts/baselines/README.md` |
| Paired bootstrap against the baselines | `python scripts/bootstrap.py --dataset mvtec --baselines released dinomaly` |
| Supplementary analyses | `scripts/supplementary/{odd_share,seed_spread,whitening,toy_pair}.py` (the learned-denoiser part of the toy model trains a small MLP on the GPU and varies slightly between runs) |
| Figures | `scripts/figures/*.py` |

The 16 x 16 denoisers of the ablation are trained with `configs/ablation/*.yaml` and need 16 x 16 features:
`python -m afr.features --dataset mvtec --feature F-DINO-16`.
`fig1_pair.py` and `fig_gauss_dirs.py` typeset their labels with LaTeX (matplotlib `text.usetex`).

## Repository layout

```
afr/            features.py (DINOv2), train.py, score.py (AFR), evaluate.py (protocols), metrics.py, models/ (DiT-B, U-Nets)
configs/        training configs: default.yaml, one per dataset, ablation/ (16 x 16 denoisers)
splits/         held-out normal images
scripts/        ablation.py, bootstrap.py, baselines/, supplementary/, figures/
third_party/    the U-Net of Flow Mismatching (MIT), used by one ablation row
```

## Citation

```bibtex
@article{shashaani2026afr,
  title   = {Antithetic Flow-Matching Residuals for Multi-Class Anomaly Detection},
  author  = {Shashaani, Shayan and Tasca, Marco and Tayyub, Jawad},
  journal = {arXiv preprint arXiv:2612.01546},
  year    = {2026}
}
```

## Acknowledgements

This code builds on DINOv2, DiT, and the public code of INP-Former, Dinomaly and Flow Mismatching.

## License

MIT (see `LICENSE`). `third_party/flow_mismatching` keeps its own MIT license.
