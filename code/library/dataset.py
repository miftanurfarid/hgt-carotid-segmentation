# File: code/library/dataset.py
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2
from pathlib import Path
import re
import json

# Helper function for Calibration Factor (CF)
def parse_cf_file(cf_path: Path) -> float:
    try:
        text = cf_path.read_text(errors="ignore").strip()
        m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)
        if not m: return None
        return float(m.group(0))
    except Exception:
        return None

def build_cf_map(path_cf: Path, image_files):
    cf_map = {}
    print("Building CF Map...")
    for img_path in image_files:
        stem = img_path.stem
        cf_file = path_cf / f"{stem}_CF.txt"
        if cf_file.exists():
            cf_map[stem] = parse_cf_file(cf_file)
        else:
            cf_map[stem] = None
    return cf_map

class CarotidDataset(Dataset):
    def __init__(self, path_images, path_labels, path_masks, path_cf=None,
             target_size=(256, 256), transform=None, path_ref_masks=None):
        self.path_images     = Path(path_images)
        self.path_labels     = Path(path_labels)
        self.path_masks      = Path(path_masks)
        # path_ref_masks points to MASKS_PCHIP_MAN_A1, the clinical reference for MAE.
        # If it is None, MAE uses the training ground truth. This is valid only
        # for the Manual-A1 baseline, where the training target is Manual-A1.
        self.path_ref_masks  = Path(path_ref_masks) if path_ref_masks else None
        self.target_size     = target_size
        self.transform       = transform

        # Load the ROI map first.
        roi_path = self.path_masks / "roi_map.json"
        if roi_path.exists():
            with open(roi_path, 'r') as f:
                self.roi_map = json.load(f)
            print(f"Loaded {len(self.roi_map)} ROI bounding boxes into memory.")
        else:
            print("Warning: roi_map.json not found.")
            self.roi_map = {}

        all_files = sorted(list(self.path_images.glob("*.tiff")))

        if not all_files and self.roi_map:
            # Original TIFFs may be unavailable (e.g., Colab with only the preprocessed archive).
            # Use the ROI map keys as image IDs; __getitem__ still reads from path_masks.
            self.image_files = [Path(stem) for stem in sorted(self.roi_map.keys())]
            print(f"Dataset ready: {len(self.image_files)} valid images (from the ROI map).")
        elif self.roi_map:
            self.image_files = [f for f in all_files if f.stem in self.roi_map]
            n_excluded = len(all_files) - len(self.image_files)
            print(f"Dataset ready: {len(self.image_files)} valid images, {n_excluded} excluded.")
        else:
            self.image_files = all_files

        if path_cf:
            self.cf_map = build_cf_map(Path(path_cf), self.image_files)
        else:
            self.cf_map = {}

    def __len__(self):
        return len(self.image_files)

    # The _compute_auto_roi method has been removed from this class.

    def __getitem__(self, idx):
        name = self.image_files[idx].stem

        # Load the pre-cropped image and mask.
        img_path = self.path_masks / f"{name}_image.png"
        image = np.array(Image.open(img_path).convert("L"))

        mask_path = self.path_masks / f"{name}_mask.png"
        mask = (np.array(Image.open(mask_path).convert("L")) / 255).astype(np.uint8)

        # Load the MAE reference (Manual-A1). If path_ref_masks is not set,
        # use the training ground truth (valid only for the Manual-A1 baseline).
        if self.path_ref_masks is not None:
            ref_mask_path = self.path_ref_masks / f"{name}_mask.png"
            if ref_mask_path.exists():
                ref_mask = (np.array(Image.open(ref_mask_path).convert("L")) / 255).astype(np.uint8)
            else:
                ref_mask = mask  # Fallback if the reference file is missing.
        else:
            ref_mask = mask  # within-GT (Manual-A1 baseline)

        # Read the original ROI dimensions from roi_map for MAE calculation in engine.py.
        if name in self.roi_map:
            x1, y1, x2, y2 = self.roi_map[name]
            original_h = y2 - y1
            original_w = x2 - x1
        else:
            original_h, original_w = image.shape  # fallback

        # The inputs are already cropped; make their arrays contiguous.
        roi_img = np.ascontiguousarray(image)
        roi_msk = np.ascontiguousarray(mask)
        roi_ref = np.ascontiguousarray(ref_mask)

        if self.transform:
            augmented = self.transform(image=roi_img, mask=roi_msk)
            img_processed = augmented['image']
            msk_processed = augmented['mask']
            # Do not augment the reference mask; keep the Manual-A1 reference fixed.
            target_s = self.target_size[0]
            scale = target_s / max(original_h, original_w)
            new_h, new_w = int(original_h * scale), int(original_w * scale)
            ref_resized = cv2.resize(roi_ref, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            ref_processed = np.zeros((target_s, target_s), dtype=roi_ref.dtype)
            ref_processed[:new_h, :new_w] = ref_resized
        else:
            target_s = self.target_size[0]
            scale = target_s / max(original_h, original_w)
            new_h, new_w = int(original_h * scale), int(original_w * scale)

            img_resized = cv2.resize(roi_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            msk_resized = cv2.resize(roi_msk, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            ref_resized = cv2.resize(roi_ref, (new_w, new_h), interpolation=cv2.INTER_NEAREST)

            img_processed = np.zeros((target_s, target_s), dtype=roi_img.dtype)
            msk_processed = np.zeros((target_s, target_s), dtype=roi_msk.dtype)
            ref_processed = np.zeros((target_s, target_s), dtype=roi_ref.dtype)

            img_processed[:new_h, :new_w] = img_resized
            msk_processed[:new_h, :new_w] = msk_resized
            ref_processed[:new_h, :new_w] = ref_resized

        x   = torch.from_numpy(img_processed).float().unsqueeze(0) / 255.0
        y   = torch.from_numpy(msk_processed).float().unsqueeze(0)
        ref = torch.from_numpy(ref_processed).float().unsqueeze(0)
        cf  = self.cf_map.get(name, None)

        return {
            "name":     name,
            "image":    x,
            "mask":     y,
            "ref_mask": ref,   # Manual-A1 is the clinical reference for MAE.
            "roi_hw":   torch.tensor([original_h, original_w], dtype=torch.int32),
            "cf":       -1.0 if cf is None else float(cf)
        }


# Backward-compatible alias for older notebooks/imports.
Cubs1_CarotidDataset = CarotidDataset