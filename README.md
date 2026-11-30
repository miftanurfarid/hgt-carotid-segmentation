# Hybrid Ground Truth from Multi-Algorithm Consensus for Annotation-Efficient Carotid Ultrasound Segmentation

Mifta Nur Farid $^{1,2}$, Tri Arief Sardjono $^1$, Hendra Kusuma $^1$, Thomas Statheros $^3$, Vasile Palade $^2$.

1. Department of Electrical Engineering, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia/
2. Centre for Computational Science and Mathematical Modelling, Coventry University, Coventry, United Kingdom/
3. Centre for Future Transport and Cities, Coventry University, Coventry, United Kingdom/

Published in the [2026 9th International Conference on Vocational Education and Electrical Engineering proceedings (ICVEE 2026)](https://ieeexplore.ieee.org/document/11766385) by IEEE.

## Abstract
Pixel-level boundary annotation for carotid intima-media thickness (IMT) segmentation is time-consuming, requires clinical expertise, and varies between observers. This study investigates whether consensus voting over existing algorithm outputs can replace manual boundary annotation for training segmentation models. We propose a hybrid ground truth (HGT) construction method that synthesizes outputs from seven CUBS2 computerized segmentation algorithms through consensus voting, removing the need for manual boundary labels while still relying on benchmark ROI definitions for spatial alignment. Three consensus strategies are evaluated: uniform majority voting (HGT-U), performance-weighted voting (HGT-P), and conservative voting (HGT-C). Each variant trains a U-Net via 5-fold cross-validation on 350 CUBS2 images and is evaluated on a held-out test set of 150 images. Against Manual-A1 as the common clinical reference, HGT-U achieves MAE 0.257\,mm with near-zero bias, closely matching three-reading manual consensus (0.254\,mm, $p = 0.42$). Hybrid ground truth construction via consensus voting can provide clinically competitive boundary supervision without manual boundary labeling.

## Data preparation
+ You can download the dataset from this URL: https://data.mendeley.com/datasets/m7ndn58sv6/1
+ Extract the dataset to path: `hgt-carotid-segmentation/data`
+ Your data path should look like this:
    ```
    data
    └── cubs2
        ├── CF
        ├── CUBS-tech-SNR-geometry.xlsx
        ├── Folds
        ├── images
        ├── LIMA-Profiles
        ├── LIMA-Profiles-interpolated
        └── readme-CUBS-tech.txt
    ```

## Python and dependencies setup
+ Clone this repository:\
`git clone git@github.com:miftanurfarid/hgt-carotid-segmentation.git`
+ Go to the cloned repository folder:\
`cd ~/folder/to/hgt-carotid-segmentation`
+ Install a specific Python version:\
`uv python install 3.13.18`
+ Create a Python environment using that version:\
`uv venv --python 3.13.18 .venv`
+ Activate the Python environment:\
`source .venv/bin/activate`
+ Install the required packages:\
`uv pip install -r requirements.txt`

## How to Run the Python Scripts and Notebooks:
1. This is step one.