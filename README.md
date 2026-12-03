# Hybrid Ground Truth from Multi-Algorithm Consensus for Annotation-Efficient Carotid Ultrasound Segmentation

Mifta Nur Farid $^{1,2}$, Tri Arief Sardjono $^1$, Hendra Kusuma $^1$, Thomas Statheros $^3$, Vasile Palade $^2$.

1. Department of Electrical Engineering, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia
2. Centre for Computational Science and Mathematical Modelling, Coventry University, Coventry, United Kingdom
3. Centre for Future Transport and Cities, Coventry University, Coventry, United Kingdom

Published in the [2026 9th International Conference on Vocational Education and Electrical Engineering proceedings (ICVEE 2026)](https://ieeexplore.ieee.org/document/11766385) by IEEE.

## Abstract
Pixel-level boundary annotation for carotid intima-media thickness (IMT) segmentation is time-consuming, requires clinical expertise, and varies between observers. This study investigates whether consensus voting over existing algorithm outputs can replace manual boundary annotation for training segmentation models. We propose a hybrid ground truth (HGT) construction method that synthesizes outputs from seven CUBS2 computerized segmentation algorithms through consensus voting, removing the need for manual boundary labels while still relying on benchmark ROI definitions for spatial alignment. Three consensus strategies are evaluated: uniform majority voting (HGT-U), performance-weighted voting (HGT-P), and conservative voting (HGT-C). Each variant trains a U-Net via 5-fold cross-validation on 350 CUBS2 images and is evaluated on a held-out test set of 150 images. Against Manual-A1 as the common clinical reference, HGT-U achieves MAE 0.257 mm with near-zero bias, closely matching three-reading manual consensus (0.254 mm, $p = 0.42$). Hybrid ground truth construction via consensus voting can provide clinically competitive boundary supervision without manual boundary labeling.

## 1. Set up Python (Linux/macOS)

Run commands from the repository root. Install [uv](https://docs.astral.sh/uv/) first.

```bash
git clone https://github.com/miftanurfarid/hgt-carotid-segmentation.git
cd hgt-carotid-segmentation
uv python install 3.13.18
uv venv --python 3.13.18 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

The training script selects CUDA when available and otherwise runs on CPU. A GPU is recommended for full training.

## 2. Prepare CUBS2 data

Download `DATASET_CUBS_tech.zip` from [CUBS2 v1 on Mendeley Data](https://doi.org/10.17632/m7ndn58sv6.1). Put the ZIP in the repository root. If `data/cubs2/` already contains the dataset, skip extraction. Otherwise:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

data = Path('data')
target = data / 'cubs2'
if target.exists():
    raise SystemExit(f'{target} already exists; extraction skipped.')
data.mkdir(exist_ok=True)
with TemporaryDirectory(dir=data) as tmp, ZipFile('DATASET_CUBS_tech.zip') as archive:
    archive.extractall(tmp, [name for name in archive.namelist()
                             if name.startswith('DATASET_CUBS_tech/')])
    (Path(tmp) / 'DATASET_CUBS_tech').rename(target)
PY
```

The scripts expect this layout (only required input directories shown):

```text
data/cubs2/
├── images/         # 500 TIFF images
├── LIMA-Profiles/  # LI/MA boundaries and Manual-A1 ROI rectangles
└── CF/             # pixel-to-mm calibration factors
```

## 3. Generate segmentation targets

Run Manual-A1 first: its mask is also the common MAE reference. Then generate the target set for the scenario you want to train. For HGT-Uniform, HGT-Performance, or HGT-Conservative, only the first two commands are needed. Skip a command if its required outputs are already complete. Rerunning preprocessing can overwrite existing files in its output folders.

```bash
.venv/bin/python code/scripts/preprocess_man_a1_cubs2.py
.venv/bin/python code/scripts/preprocess_hybrid_gt.py
.venv/bin/python code/scripts/preprocess_manual_consensus_cubs2.py
.venv/bin/python code/scripts/preprocess_staple_cubs2.py
```

| Preprocessing script | Output folders under `data/cubs2/` |
| --- | --- |
| `preprocess_man_a1_cubs2.py` | `MASKS_PCHIP_MAN_A1` |
| `preprocess_hybrid_gt.py` | `MASKS_HYBRID_UNIFORM`, `MASKS_HYBRID_PERFORMANCE`, `MASKS_HYBRID_UNCERTAINTY` |
| `preprocess_manual_consensus_cubs2.py` | `MASKS_PCHIP_MAN_CONSENSUS` |
| `preprocess_staple_cubs2.py` | `MASKS_STAPLE` |

Each output folder contains cropped image/mask pairs, `roi_map.json`, and `excluded_images.txt`. For the paper's training protocol, the CLI expects 500 aligned image IDs, matching Manual-A1 ROIs, and valid calibration factors. `preprocess_masks.py` is a helper called by the Manual-A1 script, not a separate step.

## 4. Check inputs, smoke-test, and train

All six scenarios use `code/scripts/train_unet.py`. Choose a YAML below from `code/configs/cubs2/`.

| Scenario | YAML filename |
| --- | --- |
| HGT-Uniform (HGT-U) | `scenario_hybrid_uniform.yaml` |
| HGT-Performance (HGT-P) | `scenario_hybrid_performance.yaml` |
| HGT-Conservative (HGT-C) | `scenario_hybrid_uncertainty.yaml` |
| Manual-A1 | `scenario_cubs2_man_a1_baseline.yaml` |
| Manual Consensus (MAN-C) | `scenario_cubs2_man_consensus_baseline.yaml` |
| STAPLE | `scenario_cubs2_staple_baseline.yaml` |

Example for HGT-Uniform:

```bash
# Check inputs only; no training or output files.
.venv/bin/python code/scripts/train_unet.py \
  --config code/configs/cubs2/scenario_hybrid_uniform.yaml \
  --output-dir runs/hgt-uniform-check --check-only

# Exercise training and ensemble evaluation on a small development subset.
.venv/bin/python code/scripts/train_unet.py \
  --config code/configs/cubs2/scenario_hybrid_uniform.yaml \
  --output-dir runs/hgt-uniform-smoke --smoke-test

# Run the full experiment.
.venv/bin/python code/scripts/train_unet.py \
  --config code/configs/cubs2/scenario_hybrid_uniform.yaml \
  --output-dir runs/hgt-uniform-full
```

- `--check-only` and `--smoke-test` cannot be combined. Smoke mode uses 15 development images, five folds, and one epoch per fold. Its test subset does not use the paper's holdout; smoke metrics are not paper results.
- Full training uses seed 42, a 350/150 development/holdout split, five folds, and at most 50 epochs per fold. The loss is 50% BCE and 50% patch-wise Dice on non-overlapping 16 × 16 patches. The Dice term takes the highest patch loss per image, then averages across the batch.
- Use a **new** output directory for each run. An existing directory is rejected, not overwritten. The directory name does not select the mode: even a name ending in `-smoke` starts full training unless `--smoke-test` is passed. Add `--data-dir /path/to/data` to use a different parent directory containing `cubs2/` with prepared inputs.

### Saved outputs

Open `metrics.json` in the directory passed to `--output-dir` to read the results without rerunning training. A completed run saves:

| File | Contents |
| --- | --- |
| `run_config.json` | Effective configuration, seed, and run mode (`smoke` or `full`). Written before training. |
| `*_Fold<N>_Best.pth` | Best model weights for each fold, selected by validation Dice. |
| `*_Fold<N>_metrics.png` | Training and validation plots for each fold. |
| `metrics.json` | Validation Dice per fold and ensemble test Dice, IoU, and cIMT MAE. Written after evaluation; includes the run mode. |

Dice uses the scenario's target mask; MAE uses Manual-A1 as the common reference. ICC and Wilcoxon analyses are not part of this training command. Matching the paper's stated loss does not guarantee identical published values.

## License

The source code in this repository is licensed under the [MIT License](LICENSE). The license does not cover the [CUBS2 dataset](https://doi.org/10.17632/m7ndn58sv6.1), the [IEEE paper](https://ieeexplore.ieee.org/document/11766385), or model checkpoints. The dataset and paper are subject to their own terms. No checkpoint license is granted by this notice.
