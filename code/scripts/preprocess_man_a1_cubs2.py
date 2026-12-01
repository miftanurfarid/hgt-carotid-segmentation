# File: code/scripts/preprocess_man_a1_cubs2.py
"""
Generate MASKS_PCHIP_MAN_A1 for CUBS2 using Manual-A1 annotations.

Output (same format as MASKS_PCHIP_MAN_A1 for CUBS1):
  {output_base}/MASKS_PCHIP_MAN_A1/
    ├── {name}_image.png   (cropped grayscale image)
    ├── {name}_mask.png    (binary mask from PCHIP-interpolated boundaries: 0 or 255)
    ├── roi_map.json
    └── excluded_images.txt

CUBS2 paths compared with CUBS1:
  - Images: cubs2/images/
  - Annotations: cubs2/LIMA-Profiles/Manual-A1/
  - Output: cubs2/MASKS_PCHIP_MAN_A1/
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from preprocess_masks import main


if __name__ == "__main__":
    BASE_DIR = Path(__file__).resolve().parents[2] / "data"
    CUBS2_DIR = BASE_DIR / "cubs2"

    IMG_DIR = CUBS2_DIR / "images"
    LBL_DIR = CUBS2_DIR / "LIMA-Profiles" / "Manual-A1"
    ROI_DIR = LBL_DIR
    OUT_DIR = CUBS2_DIR / "MASKS_PCHIP_MAN_A1"

    print(f"Dataset    : {CUBS2_DIR}")
    print(f"Images     : {IMG_DIR}")
    print(f"Annotations: {LBL_DIR}")
    print(f"Output     : {OUT_DIR}")
    print("-" * 60)

    main(IMG_DIR, LBL_DIR, ROI_DIR, OUT_DIR, use_pchip=True)
