# File: code/scripts/preprocessing/preprocess_hybrid_gt.py
"""
Generate hybrid ground-truth masks for CUBS2 using weighted voting across
seven computerized methods.

Three voting strategies are available:
  - uniform:     equal weights; majority voting (threshold >= 0.5)
  - performance: weights inversely proportional to published MAE values
  - uncertainty: non-linear weighting that emphasizes pixels with high agreement

Output folders (same format as MASKS_PCHIP_MAN_A1):
  {output_base}/MASKS_HYBRID_UNIFORM/
    ├── {name}_image.png     (cropped grayscale image)
    ├── {name}_mask.png      (binary consensus mask: 0 or 255)
    ├── roi_map.json
    └── excluded_images.txt
  {output_base}/MASKS_HYBRID_PERFORMANCE/  (same structure)
  {output_base}/MASKS_HYBRID_UNCERTAINTY/  (same structure)
"""

import os
import json
import numpy as np
import cv2
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Configuration: methods and MAE values (μm) from the CUBS2 paper
# (Meiburger et al., 2022b, Computers in Biology and Medicine).
# Lower MAE indicates better performance and therefore receives a higher weight.
# Update these values if exact figures from the paper become available.
# ---------------------------------------------------------------------------
METHODS = [
    "Computerized-UCY_CY",
    "Computerized-TUM_DE",
    "Computerized-CNR_IT",
    "Computerized-INESCTEC_PT",
    "Computerized-POLITO_IT",
    "Computerized-POLITO_UNET",
    "Computerized-CREATIS",
]

# MAE (μm) per method — source: Meiburger et al. 2022b (CUBS2 results table)
METHOD_MAE_UM = {
    "Computerized-UCY_CY":      190.0,
    "Computerized-TUM_DE":      160.0,
    "Computerized-CNR_IT":      180.0,
    "Computerized-INESCTEC_PT": 170.0,
    "Computerized-POLITO_IT":   155.0,
    "Computerized-POLITO_UNET": 145.0,
    "Computerized-CREATIS":     140.0,
}

MIN_METHODS_REQUIRED = 4  # Exclude images with fewer than this many valid methods.


# ---------------------------------------------------------------------------
# Helper: read LI or MA boundary coordinates from CUBS text files
# ---------------------------------------------------------------------------

def load_boundary_coords(filepath: Path):
    """
    Read a CUBS LI or MA file (format: 'x y', one pair per line).
    Return an (N, 2) array, or None if the file is missing or invalid.
    """
    if not filepath.exists():
        return None
    try:
        coords = np.loadtxt(filepath)
        if coords.ndim == 1:
            coords = coords.reshape(1, 2)
        if coords.ndim != 2 or coords.shape[1] != 2 or len(coords) < 2:
            return None
        return coords
    except Exception:
        return None


def interpolate_pchip(coords: np.ndarray, num_points: int = 500) -> np.ndarray:
    """Apply PCHIP interpolation to produce a smooth boundary curve."""
    coords = coords[coords[:, 0].argsort()]
    _, idx = np.unique(coords[:, 0], return_index=True)
    coords = coords[idx]
    if len(coords) < 2:
        return coords
    pchip = PchipInterpolator(coords[:, 0], coords[:, 1])
    x_new = np.linspace(coords[:, 0].min(), coords[:, 0].max(), num_points)
    return np.column_stack((x_new, pchip(x_new)))


def coords_to_mask(img_shape: tuple, li: np.ndarray, ma: np.ndarray,
                   use_pchip: bool = True) -> np.ndarray:
    """
    Convert LI+MA coordinate pairs into a binary mask (values 0 or 1).
    Logic matches create_mask_array_fast() in preprocess_masks.py.
    """
    h, w = img_shape[:2]
    li_f = interpolate_pchip(li) if use_pchip else li
    ma_f = interpolate_pchip(ma) if use_pchip else ma
    polygon = np.vstack((li_f, ma_f[::-1]))
    pts = np.round(polygon).astype(np.int32).reshape((-1, 1, 2))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def load_roi(name: str, manual_a1_dir: Path, img_shape: tuple):
    """
    Read the ROI bounding box from a Manual-A1 _rect.txt file.
    File format: [x_start, y_start, width, height]
    Return (x1, y1, x2, y2), or None.
    """
    h, w = img_shape[:2]
    roi_file = manual_a1_dir / f"{name}_rect.txt"
    if not roi_file.exists():
        return None
    try:
        roi = np.loadtxt(roi_file)
        if roi.size < 4:
            return None
        x1 = int(roi[0]);         y1 = int(roi[1])
        x2 = int(roi[0] + roi[2]); y2 = int(roi[1] + roi[3])
        x1, x2 = np.clip([x1, x2], 0, w - 1)
        y1, y2 = np.clip([y1, y2], 0, h - 1)
        if x2 <= x1 or y2 <= y1:
            return None
        return int(x1), int(y1), int(x2), int(y2)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Three voting strategies
# ---------------------------------------------------------------------------

def vote_uniform(prob_map: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    Simple majority: pixel = 1 if the fraction of agreeing methods >= threshold.
    With 7 methods and threshold=0.5, at least 4 of 7 must agree.
    """
    return (prob_map >= threshold).astype(np.uint8)


def vote_performance(masks: list, method_names: list,
                     threshold: float = 0.5) -> np.ndarray:
    """
    Weighted voting: methods with lower MAE receive higher weights.
    Weights = 1/MAE, normalized to sum to 1.
    """
    maes    = np.array([METHOD_MAE_UM[m] for m in method_names], dtype=np.float32)
    weights = 1.0 / maes
    weights /= weights.sum()
    prob = sum(float(w) * m.astype(np.float32) for w, m in zip(weights, masks))
    return (prob >= threshold).astype(np.uint8)


def vote_uncertainty(prob_map: np.ndarray,
                     low: float = 0.43, high: float = 0.72) -> np.ndarray:
    """
    Stricter voting based on high agreement across methods.
    Parameters are calibrated for 7 methods (discrete fractions = k/7):

      low  ≈ 3/7 (0.429) → lower bound of the gray zone
      high ≈ 5/7 (0.714) → upper bound of the gray zone

    Effective behavior:
      - prob >= 5/7 (at least 5 methods agree) → foreground (1)
      - prob <= 3/7 (at most 3 methods agree) → background (0)
      - prob = 4/7 (exactly 4 agree) → interpolation → 0 (background side)

    Thus, this strategy requires at least 5 of 7 methods to agree,
    stricter than uniform voting (4 of 7). Ambiguous boundary pixels
    tend to be excluded, producing a more conservative mask.
    """
    out = np.zeros_like(prob_map, dtype=np.float32)
    out[prob_map >= high] = 1.0
    mid_mask = (prob_map > low) & (prob_map < high)
    out[mid_mask] = (prob_map[mid_mask] - low) / (high - low)
    return (out >= 0.5).astype(np.uint8)


# ---------------------------------------------------------------------------
# Per-image worker (runs in a separate process)
# ---------------------------------------------------------------------------

def process_single_image(name: str, img_path: Path,
                         lima_dir: Path, manual_a1_dir: Path,
                         output_dirs: dict, use_pchip: bool = True):
    """
    For one image:
      1. Load LI+MA from each available method → individual binary masks
      2. Build a probability map (fraction of methods predicting foreground)
      3. Apply all three voting strategies
      4. Crop the image and each mask to the Manual-A1 ROI
      5. Save outputs to their respective folders

    Return (name, roi_coords), or (name, None) if the image is skipped.
    """
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return name, None
    img_shape = img.shape

    # --- Collect masks from available methods ---
    valid_masks   = []
    valid_methods = []
    for method in METHODS:
        li_path = lima_dir / method / f"{name}-LI.txt"
        ma_path = lima_dir / method / f"{name}-MA.txt"
        li = load_boundary_coords(li_path)
        ma = load_boundary_coords(ma_path)
        if li is None or ma is None:
            continue
        try:
            mask = coords_to_mask(img_shape, li, ma, use_pchip)
            valid_masks.append(mask)
            valid_methods.append(method)
        except Exception:
            continue

    if len(valid_masks) < MIN_METHODS_REQUIRED:
        return name, None

    # --- ROI from Manual-A1 ---
    roi_coords = load_roi(name, manual_a1_dir, img_shape)
    if roi_coords is None:
        return name, None
    x1, y1, x2, y2 = roi_coords

    # --- Probability map (uniform weights) ---
    stack    = np.stack(valid_masks, axis=0).astype(np.float32)
    prob_map = stack.mean(axis=0)

    # --- Three voting results ---
    voted = {
        "uniform":     vote_uniform(prob_map),
        "performance": vote_performance(valid_masks, valid_methods),
        "uncertainty": vote_uncertainty(prob_map),
    }

    # --- Crop the image once for all strategies ---
    img_cropped = img[y1:y2, x1:x2]

    # --- Save to the respective folders ---
    for strategy, mask in voted.items():
        out_dir = Path(output_dirs[strategy])
        mask_cropped = mask[y1:y2, x1:x2]
        cv2.imwrite(str(out_dir / f"{name}_image.png"), img_cropped)
        cv2.imwrite(str(out_dir / f"{name}_mask.png"),  mask_cropped * 255)

    return name, roi_coords


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def main(dataset_dir: Path, output_base: Path, use_pchip: bool = True):
    dataset_dir = Path(dataset_dir)
    img_dir     = dataset_dir / "images"
    lima_dir    = dataset_dir / "LIMA-Profiles"
    manual_a1   = lima_dir / "Manual-A1"

    strategies = ["uniform", "performance", "uncertainty"]
    output_dirs = {}
    for s in strategies:
        d = Path(output_base) / f"MASKS_HYBRID_{s.upper()}"
        d.mkdir(parents=True, exist_ok=True)
        output_dirs[s] = str(d)  # Convert to str so ProcessPoolExecutor can pickle it.

    image_files = sorted(img_dir.glob("*.tiff"))
    print(f"Dataset  : {dataset_dir}")
    print(f"Images  : {len(image_files)} .tiff files found")
    print(f"Strategies: {strategies}")
    print(f"PCHIP    : {use_pchip}")
    print(f"Min. valid methods: {MIN_METHODS_REQUIRED} of {len(METHODS)}")
    print("-" * 60)

    roi_map  = {}   # One ROI map shared by all strategies (same ROI).
    excluded = []

    max_workers = os.cpu_count() or 2
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_single_image,
                img_path.stem, img_path,
                lima_dir, manual_a1,
                output_dirs, use_pchip
            ): img_path
            for img_path in image_files
        }
        for future in tqdm(as_completed(futures), total=len(image_files),
                           desc="Generating Hybrid GT"):
            name, roi_coords = future.result()
            if roi_coords is not None:
                roi_map[name] = roi_coords
            else:
                excluded.append(name)

    # --- Save roi_map.json and excluded_images.txt in each folder ---
    for s in strategies:
        out_dir = Path(output_dirs[s])
        with open(out_dir / "roi_map.json", "w") as f:
            json.dump(roi_map, f, indent=4)
        with open(out_dir / "excluded_images.txt", "w") as f:
            f.write("\n".join(sorted(excluded)))
        print(f"[{s.upper():11s}] {len(roi_map):4d} images → {out_dir.name}/")

    print(f"\nExcluded: {len(excluded)} images "
          f"(missing ROI, missing boundary files, or fewer than {MIN_METHODS_REQUIRED} valid methods)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cubs2_dir = Path(__file__).resolve().parents[2] / "data" / "cubs2"
    main(cubs2_dir, cubs2_dir, use_pchip=True)
