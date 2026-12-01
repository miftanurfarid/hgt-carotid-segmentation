# File: code/scripts/preprocess_staple_cubs2.py
# Generate STAPLE ground truth from the outputs of seven CUBS2 algorithms using SimpleITK.
# STAPLE (Simultaneous Truth and Performance Level Estimation) estimates
# probabilistic ground truth and the sensitivity and specificity of each
# "annotator" (in this case, each segmentation algorithm).

import os
import json
import numpy as np
import cv2
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import SimpleITK as sitk

# ─── Local paths ───────────────────────────────────────────────────────────────
CUBS2_DIR   = Path(__file__).resolve().parents[2] / "data" / "cubs2"
IMG_DIR     = CUBS2_DIR / "images"
LIMA_DIR    = CUBS2_DIR / "LIMA-Profiles"
MANUAL_A1   = LIMA_DIR / "Manual-A1"
OUT_DIR     = CUBS2_DIR / "MASKS_STAPLE"
# ───────────────────────────────────────────────────────────────────────────────

METHODS = [
    "Computerized-UCY_CY",
    "Computerized-TUM_DE",
    "Computerized-CNR_IT",
    "Computerized-INESCTEC_PT",
    "Computerized-POLITO_IT",
    "Computerized-POLITO_UNET",
    "Computerized-CREATIS",
]

MIN_METHODS = 4   # Exclude images with fewer than this many valid methods.
STAPLE_THRESHOLD = 0.5


def interpolate_pchip(coords, num_points=500):
    coords = coords[coords[:, 0].argsort()]
    _, idx = np.unique(coords[:, 0], return_index=True)
    coords = coords[idx]
    if len(coords) < 2:
        return coords
    pchip = PchipInterpolator(coords[:, 0], coords[:, 1])
    x_new = np.linspace(coords[:, 0].min(), coords[:, 0].max(), num_points)
    return np.column_stack((x_new, pchip(x_new)))


def coords_to_mask(img_shape, li, ma):
    h, w = img_shape[:2]
    li_f = interpolate_pchip(li)
    ma_f = interpolate_pchip(ma)
    polygon = np.vstack((li_f, ma_f[::-1]))
    pts = np.round(polygon).astype(np.int32).reshape((-1, 1, 2))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def load_boundary(filepath):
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


def load_roi(name, roi_dir, img_shape):
    h, w = img_shape[:2]
    roi_file = roi_dir / f"{name}_rect.txt"
    if not roi_file.exists():
        return None
    try:
        roi = np.loadtxt(roi_file)
        if roi.size < 4:
            return None
        x1, y1 = int(roi[0]), int(roi[1])
        x2, y2 = int(roi[0] + roi[2]), int(roi[1] + roi[3])
        x1, x2 = np.clip([x1, x2], 0, w - 1)
        y1, y2 = np.clip([y1, y2], 0, h - 1)
        if x2 <= x1 or y2 <= y1:
            return None
        return int(x1), int(y1), int(x2), int(y2)
    except Exception:
        return None


def apply_staple(masks_np):
    """
    Run STAPLE on a list of binary NumPy masks (values 0 or 1).
    Return a NumPy float64 probability map.
    Inputs must be uint8; STAPLE does not support floating-point inputs in 2D.
    """
    vec = sitk.VectorOfImage()
    for m in masks_np:
        vec.push_back(sitk.GetImageFromArray(m.astype(np.uint8)))
    # foregroundValue=1.0 and confidenceWeight=1.0 are passed as positional arguments.
    staple_img = sitk.STAPLE(vec, 1.0, 1.0)
    return sitk.GetArrayFromImage(staple_img)


def process_single_image(img_path, lima_dir, manual_a1_dir, output_dir):
    name = img_path.stem
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return name, None
    img_shape = img.shape

    # Collect masks from each algorithm.
    valid_masks = []
    for method in METHODS:
        li = load_boundary(lima_dir / method / f"{name}-LI.txt")
        ma = load_boundary(lima_dir / method / f"{name}-MA.txt")
        if li is None or ma is None:
            continue
        try:
            valid_masks.append(coords_to_mask(img_shape, li, ma))
        except Exception:
            continue

    if len(valid_masks) < MIN_METHODS:
        return name, None

    roi_coords = load_roi(name, manual_a1_dir, img_shape)
    if roi_coords is None:
        return name, None
    x1, y1, x2, y2 = roi_coords

    # Run STAPLE and threshold the resulting probability map.
    prob_map   = apply_staple(valid_masks)
    staple_mask = (prob_map >= STAPLE_THRESHOLD).astype(np.uint8)

    mask_cropped = staple_mask[y1:y2, x1:x2]
    img_cropped  = img[y1:y2, x1:x2]

    cv2.imwrite(str(output_dir / f"{name}_mask.png"),  mask_cropped * 255)
    cv2.imwrite(str(output_dir / f"{name}_image.png"), img_cropped)

    return name, roi_coords


def main(img_dir=IMG_DIR, lima_dir=LIMA_DIR, manual_a1=MANUAL_A1,
         output_dir=OUT_DIR):
    img_dir    = Path(img_dir)
    lima_dir   = Path(lima_dir)
    manual_a1  = Path(manual_a1)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(img_dir.glob("*.tiff"))
    print(f"Generating STAPLE ground truth from {len(METHODS)} CUBS2 algorithms...")
    print(f"Total images: {len(image_files)}")
    print(f"Threshold: {STAPLE_THRESHOLD}")
    print(f"Minimum valid methods: {MIN_METHODS}")

    roi_dict = {}
    excluded = []

    # STAPLE uses thread-safe SimpleITK, but we limit the number of workers
    # to avoid pickling issues.
    max_workers = min(os.cpu_count() or 2, 4)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_single_image,
                img_path, lima_dir, manual_a1, output_dir
            ): img_path
            for img_path in image_files
        }
        for future in tqdm(as_completed(futures), total=len(image_files),
                           desc="STAPLE GT"):
            name, roi_coords = future.result()
            if roi_coords is not None:
                roi_dict[name] = roi_coords
            else:
                excluded.append(name)

    with open(output_dir / "roi_map.json", "w") as f:
        json.dump(roi_dict, f, indent=4)
    with open(output_dir / "excluded_images.txt", "w") as f:
        f.write("\n".join(sorted(excluded)))

    print(f"\nProcessed {len(roi_dict)} images. Output folder: {output_dir.name}")
    print(f"Excluded {len(excluded)} images.")


if __name__ == "__main__":
    main()
