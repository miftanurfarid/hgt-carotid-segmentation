# File: code/scripts/preprocess_masks.py
import os
import json
import numpy as np
import cv2
from pathlib import Path
from scipy.interpolate import PchipInterpolator
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def interpolate_pchip(coords, num_points=500):
    if len(coords) < 2: return coords
    coords = coords[coords[:, 0].argsort()]
    _, unique_indices = np.unique(coords[:, 0], return_index=True)
    coords = coords[unique_indices]
    pchip = PchipInterpolator(coords[:, 0], coords[:, 1])
    x_new = np.linspace(coords[:, 0].min(), coords[:, 0].max(), num_points)
    return np.column_stack((x_new, pchip(x_new)))

def create_mask_array_fast(img_shape, li, ma, use_pchip=True):
    h, w = img_shape[:2]
    if use_pchip:
        li_final = interpolate_pchip(li)
        ma_final = interpolate_pchip(ma)
    else:
        li_final = li
        ma_final = ma
    polygon = np.vstack((li_final, ma_final[::-1]))
    pts = np.round(polygon).astype(np.int32).reshape((-1, 1, 2))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask

def load_dataset_roi(name, path_roi, img_shape):
    """
    Read the ROI from a CUBS dataset file.
    Supported filenames:
      - {name}_rect.txt
      - {name}-ROI.txt
    File contents: [x_start, y_start, width, height]
    Return (x1, y1, x2, y2), or None if the file is missing or invalid.
    """
    h, w = img_shape[:2]

    # Use the first existing ROI file.
    candidates = [
        path_roi / f"{name}_rect.txt",
        path_roi / f"{name}-ROI.txt",
    ]
    roi_file = None
    for candidate in candidates:
        if candidate.exists():
            roi_file = candidate
            break

    if roi_file is None:
        return None  # Neither ROI file exists.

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

def process_single_image(img_path, path_labels, path_roi, output_dir, use_pchip):
    name = img_path.stem
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    img_shape = img.shape

    try:
        li = np.loadtxt(path_labels / f"{name}-LI.txt")
        ma = np.loadtxt(path_labels / f"{name}-MA.txt")

        roi_coords = load_dataset_roi(name, path_roi, img_shape)
        if roi_coords is None:
            return name, None

        x1, y1, x2, y2 = roi_coords

        # Crop mask
        mask_full = create_mask_array_fast(img_shape, li, ma, use_pchip)
        mask_cropped = mask_full[y1:y2, x1:x2]
        cv2.imwrite(str(output_dir / f"{name}_mask.png"), mask_cropped)

        # Crop and save the image as well.
        img_cropped = img[y1:y2, x1:x2]
        cv2.imwrite(str(output_dir / f"{name}_image.png"), img_cropped)

        return name, roi_coords

    except OSError as e:
        print(f"Warning: Could not read or write a file for {name}: {e}")
        return name, None

def main(path_images, path_labels, path_roi, output_dir, use_pchip=True):
    path_images = Path(path_images)
    path_labels = Path(path_labels)
    path_roi    = Path(path_roi)
    output_dir  = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    image_files = sorted(list(path_images.glob("*.tiff")))
    print(f"Generating masks for {len(image_files)} images with multiprocessing...")
    print(f"ROI files: {path_roi}")
    
    roi_dict = {}
    excluded = []

    max_workers = os.cpu_count() or 2
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_single_image, img_path, path_labels, path_roi, output_dir, use_pchip): img_path
            for img_path in image_files
        }
        for future in tqdm(as_completed(futures), total=len(image_files), desc="Processing Masks"):
            name, roi_coords = future.result()
            if roi_coords is not None:
                roi_dict[name] = roi_coords
            else:
                excluded.append(name)

    roi_json_path = output_dir / "roi_map.json"
    with open(roi_json_path, 'w') as f:
        json.dump(roi_dict, f, indent=4)

    excluded_path = output_dir / "excluded_images.txt"
    with open(excluded_path, 'w') as f:
        f.write("\n".join(sorted(excluded)))

    print(f"Successfully processed {len(roi_dict)} images.")
    print(f"Excluded images: {len(excluded)} (list saved to {excluded_path})")
    print(f"Output saved to {output_dir}")
