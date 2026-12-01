# File: code/scripts/preprocessing/preprocess_manual_consensus_cubs2.py
# Generate consensus masks from three manual CUBS2 readings:
# Manual-A1, Manual-A1' (repeat reading), and Manual-A2.
# When all three readings are available, at least two must vote for foreground.

import os
import json
import numpy as np
import cv2
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# ─── Local paths ───────────────────────────────────────────────────────────────
CUBS2_DIR = Path(__file__).resolve().parents[2] / "data" / "cubs2"
IMG_DIR   = CUBS2_DIR / "images"
ROI_DIR   = CUBS2_DIR / "LIMA-Profiles" / "Manual-A1"   # Use the Manual-A1 ROI across experiments.
LABEL_DIRS = [
    CUBS2_DIR / "LIMA-Profiles" / "Manual-A1",
    CUBS2_DIR / "LIMA-Profiles" / "Manual-A1'",
    CUBS2_DIR / "LIMA-Profiles" / "Manual-A2",
]
OUT_DIR   = CUBS2_DIR / "MASKS_PCHIP_MAN_CONSENSUS"
# ───────────────────────────────────────────────────────────────────────────────


def interpolate_pchip(coords, num_points=500):
    if len(coords) < 2:
        return coords
    coords = coords[coords[:, 0].argsort()]
    _, unique_indices = np.unique(coords[:, 0], return_index=True)
    coords = coords[unique_indices]
    pchip = PchipInterpolator(coords[:, 0], coords[:, 1])
    x_new = np.linspace(coords[:, 0].min(), coords[:, 0].max(), num_points)
    return np.column_stack((x_new, pchip(x_new)))


def make_mask(img_shape, li, ma):
    h, w = img_shape[:2]
    li_interp = interpolate_pchip(li)
    ma_interp = interpolate_pchip(ma)
    polygon = np.vstack((li_interp, ma_interp[::-1]))
    pts = np.round(polygon).astype(np.int32).reshape((-1, 1, 2))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def load_roi(name, roi_dir, img_shape):
    h, w = img_shape[:2]
    roi_file = roi_dir / f"{name}_rect.txt"
    if not roi_file.exists():
        return None
    try:
        roi = np.loadtxt(roi_file)
        if roi.size < 4:
            return None
        x1 = int(roi[0])
        y1 = int(roi[1])
        x2 = int(roi[0] + roi[2])
        y2 = int(roi[1] + roi[3])
        x1, x2 = np.clip([x1, x2], 0, w - 1)
        y1, y2 = np.clip([y1, y2], 0, h - 1)
        return int(x1), int(y1), int(x2), int(y2)
    except (OSError, ValueError):
        return None


def process_single_image(img_path, label_dirs, roi_dir, output_dir):
    name = img_path.stem
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return name, None
    img_shape = img.shape

    roi_coords = load_roi(name, roi_dir, img_shape)
    if roi_coords is None:
        return name, None

    x1, y1, x2, y2 = roi_coords

    # Collect masks from the available manual readings.
    masks = []
    for lbl_dir in label_dirs:
        li_file = lbl_dir / f"{name}-LI.txt"
        ma_file = lbl_dir / f"{name}-MA.txt"
        if not li_file.exists() or not ma_file.exists():
            continue
        try:
            li = np.loadtxt(li_file)
            ma = np.loadtxt(ma_file)
            masks.append(make_mask(img_shape, li, ma))
        except (OSError, ValueError):
            continue

    # Require at least two manual readings for consensus voting.
    if len(masks) < 2:
        return name, None

    # Mark a pixel as foreground if it receives at least ceil(N/2) votes.
    N = len(masks)
    vote_sum = np.sum(masks, axis=0)            # 0..N per pixel
    threshold = int(np.ceil(N / 2))             # 2 for N=3; 1 for N=2
    consensus_mask = (vote_sum >= threshold).astype(np.uint8) * 255

    mask_cropped = consensus_mask[y1:y2, x1:x2]
    img_cropped  = img[y1:y2, x1:x2]

    cv2.imwrite(str(output_dir / f"{name}_mask.png"), mask_cropped)
    cv2.imwrite(str(output_dir / f"{name}_image.png"), img_cropped)

    return name, roi_coords


def main(img_dir=IMG_DIR, label_dirs=LABEL_DIRS, roi_dir=ROI_DIR,
         output_dir=OUT_DIR):
    img_dir    = Path(img_dir)
    label_dirs = [Path(d) for d in label_dirs]
    roi_dir    = Path(roi_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(list(img_dir.glob("*.tiff")))
    print(f"Generating consensus masks from {len(LABEL_DIRS)} manual readings...")
    print(f"Voting rule: foreground if votes >= ceil(N/2)")
    print(f"Manual readings: {[d.name for d in label_dirs]}")
    print(f"Total images: {len(image_files)}")

    roi_dict = {}
    excluded = []

    max_workers = os.cpu_count() or 2
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_single_image, img_path, label_dirs, roi_dir, output_dir
            ): img_path
            for img_path in image_files
        }
        for future in tqdm(as_completed(futures), total=len(image_files),
                           desc="Consensus Masks"):
            name, roi_coords = future.result()
            if roi_coords is not None:
                roi_dict[name] = roi_coords
            else:
                excluded.append(name)

    with open(output_dir / "roi_map.json", 'w') as f:
        json.dump(roi_dict, f, indent=4)
    with open(output_dir / "excluded_images.txt", 'w') as f:
        f.write("\n".join(sorted(excluded)))

    print(f"\nProcessed {len(roi_dict)} images. Output: {output_dir}")
    print(f"Excluded images: {len(excluded)}")


if __name__ == "__main__":
    main()
