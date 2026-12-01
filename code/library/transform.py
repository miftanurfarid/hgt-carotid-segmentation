# File: code/library/transform.py
import albumentations as A
import cv2


def get_train_transforms(img_size=256, active_augs=None):
    if active_augs is None:
        active_augs = []
    transforms_list = []

    # Resize and pad to the target size before applying any augmentation.
    # This gives all augmentations a consistent input size.
    transforms_list.append(A.LongestMaxSize(max_size=img_size))
    transforms_list.append(A.PadIfNeeded(
        min_height=img_size,
        min_width=img_size,
        border_mode=cv2.BORDER_CONSTANT,
        fill=0,
        fill_mask=0,
        position='top_left'
    ))

    if "clahe" in active_augs:
        transforms_list.append(A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.2))

    if "flip" in active_augs:
        transforms_list.append(A.HorizontalFlip(p=0.5))
        transforms_list.append(A.VerticalFlip(p=0.5))

    if "affine" in active_augs:
        transforms_list.append(A.Affine(scale=(0.8, 1.2), translate_percent=(-0.2, 0.2), rotate=(-30, 30), shear=(-30, 30), p=0.5))

    if "elastic" in active_augs:
        transforms_list.append(A.ElasticTransform(alpha=10, sigma=5, p=0.5))

    if "grid_distortion" in active_augs:
        transforms_list.append(A.GridDistortion(num_steps=5, distort_limit=0.2, p=0.5))

    if "random_crop" in active_augs:
        transforms_list.append(A.Sequential([
            A.RandomCrop(height=128, width=128),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_CONSTANT, value=0)
        ], p=0.5))
    
    if "noise_lemah" in active_augs:
        transforms_list.append(A.GaussNoise(var_limit=(160.0, 160.0), mean=0, p=0.5))

    if "noise_moderat" in active_augs:
        transforms_list.append(A.GaussNoise(var_limit=(650.0, 650.0), mean=0, p=0.5))

    if "noise_kuat" in active_augs:
        transforms_list.append(A.GaussNoise(var_limit=(1460.0, 1460.0), mean=0, p=0.5))

    if "noise_ekstrem" in active_augs:
        transforms_list.append(A.GaussNoise(var_limit=(2600.0, 2600.0), mean=0, p=0.5))
    
    if "speckle_lemah" in active_augs:
        transforms_list.append(A.MultiplicativeNoise(multiplier=(0.95, 1.05), elementwise=True, p=0.5))

    if "speckle_moderat" in active_augs:
        transforms_list.append(A.MultiplicativeNoise(multiplier=(0.9, 1.1), elementwise=True, p=0.5))

    if "speckle_kuat" in active_augs:
        transforms_list.append(A.MultiplicativeNoise(multiplier=(0.85, 1.15), elementwise=True, p=0.5))

    if "speckle_ekstrem" in active_augs:
        transforms_list.append(A.MultiplicativeNoise(multiplier=(0.8, 1.2), elementwise=True, p=0.5))
    
    if "blur_lemah" in active_augs:
        transforms_list.append(A.GaussianBlur(blur_limit=(3, 3), p=0.5))

    if "blur_moderat" in active_augs:
        transforms_list.append(A.GaussianBlur(blur_limit=(5, 5), p=0.5))

    if "blur_kuat" in active_augs:
        transforms_list.append(A.GaussianBlur(blur_limit=(7, 7), p=0.5))

    if "blur_ekstrem" in active_augs:
        transforms_list.append(A.GaussianBlur(blur_limit=(11, 11), p=0.5))

    if "motion_blur_lemah" in active_augs:
        transforms_list.append(A.MotionBlur(blur_limit=(3, 3), p=0.5))

    if "motion_blur_moderat" in active_augs:
        transforms_list.append(A.MotionBlur(blur_limit=(5, 5), p=0.5))

    if "motion_blur_kuat" in active_augs:
        transforms_list.append(A.MotionBlur(blur_limit=(7, 7), p=0.5))

    if "motion_blur_ekstrem" in active_augs:
        transforms_list.append(A.MotionBlur(blur_limit=(11, 11), p=0.5))
    
    if "brightness_lemah" in active_augs:
        transforms_list.append(A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.0, p=0.5))

    if "brightness_moderat" in active_augs:
        transforms_list.append(A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.0, p=0.5))

    if "brightness_kuat" in active_augs:
        transforms_list.append(A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.0, p=0.5))

    if "brightness_ekstrem" in active_augs:
        transforms_list.append(A.RandomBrightnessContrast(brightness_limit=0.5, contrast_limit=0.0, p=0.5))
    
    if "clahe_lemah" in active_augs:
        transforms_list.append(A.CLAHE(clip_limit=(2.0, 2.0), tile_grid_size=(8, 8), p=0.5))

    if "clahe_moderat" in active_augs:
        transforms_list.append(A.CLAHE(clip_limit=(4.0, 4.0), tile_grid_size=(8, 8), p=0.5))

    if "clahe_kuat" in active_augs:
        transforms_list.append(A.CLAHE(clip_limit=(8.0, 8.0), tile_grid_size=(8, 8), p=0.5))

    if "clahe_ekstrem" in active_augs:
        transforms_list.append(A.CLAHE(clip_limit=(16.0, 16.0), tile_grid_size=(8, 8), p=0.5))

    if "median_blur_lemah" in active_augs:
        transforms_list.append(A.MedianBlur(blur_limit=(3, 3), p=0.5))

    if "median_blur_moderat" in active_augs:
        transforms_list.append(A.MedianBlur(blur_limit=(5, 5), p=0.5))

    if "median_blur_kuat" in active_augs:
        transforms_list.append(A.MedianBlur(blur_limit=(7, 7), p=0.5))

    if "median_blur_ekstrem" in active_augs:
        transforms_list.append(A.MedianBlur(blur_limit=(11, 11), p=0.5))

    if "contrast_lemah" in active_augs:
        transforms_list.append(A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=0.1, p=0.5))

    if "contrast_moderat" in active_augs:
        transforms_list.append(A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=0.2, p=0.5))

    if "contrast_kuat" in active_augs:
        transforms_list.append(A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=0.35, p=0.5))

    if "contrast_ekstrem" in active_augs:
        transforms_list.append(A.RandomBrightnessContrast(brightness_limit=0.0, contrast_limit=0.5, p=0.5))

    if "equalize" in active_augs:
        transforms_list.append(A.Equalize(p=0.5))

    if "dropout" in active_augs:
        transforms_list.append(A.CoarseDropout(
            num_holes_range=(2, 8),
            hole_height_range=(8, 32),
            hole_width_range=(8, 32),
            fill=0,
            fill_mask=0,
            p=0.5
        ))

    if "us_physics" in active_augs:
        transforms_list.append(A.OneOf([
            A.MultiplicativeNoise(multiplier=(0.85, 1.15), elementwise=True, p=1.0),
            A.CoarseDropout(
                num_holes_range=(1, 2),
                hole_height_range=(img_size // 2, img_size - 1),  # Subtract 1 from the upper bound.
                hole_width_range=(10, 25),
                fill=0,
                fill_mask=0,
                p=1.0
            )
        ], p=0.5))

    return A.Compose(transforms_list)

def get_val_transforms(img_size=256):
    """
    Returns only the necessary transformations for validation/test data.
    """
    return A.Compose([
        A.LongestMaxSize(max_size=img_size),
        A.PadIfNeeded(
            min_height=img_size, 
            min_width=img_size, 
            border_mode=cv2.BORDER_CONSTANT, 
            fill=0, 
            fill_mask=0,
            position='top_left'
        )
    ])