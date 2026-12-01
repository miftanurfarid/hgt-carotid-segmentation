# code/library/utils.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import random
import os
from scipy.interpolate import PchipInterpolator # Import Pchip for precision metrics


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6

def _to_uint8_mask(x):
    x = np.asarray(x)
    if x.dtype != np.uint8 and x.dtype != np.bool_:
        x = (x > 0.5)
    return x.astype(np.uint8)

def column_thickness_pchip(mask):
    """
    Calculates CIMT thickness using PCHIP interpolation for sub-pixel accuracy.
    Instead of counting pixels, it fits curves to the boundaries and calculates 
    the continuous distance between them.
    """
    mask = _to_uint8_mask(mask)
    H, W = mask.shape
    
    # 1. Extract boundary coordinates (Top and Bottom) from the binary mask
    li_points = []
    ma_points = []
    
    for x in range(W):
        ys = np.where(mask[:, x] == 1)[0]
        if len(ys) >= 2: # Need at least 2 points to define a thickness
            li_points.append([x, ys.min()])
            ma_points.append([x, ys.max()])
            
    if len(li_points) < 2:
        return np.full(W, np.nan, dtype=np.float32)

    li_points = np.array(li_points)
    ma_points = np.array(ma_points)

    # 2. Fit PCHIP Interpolators for both boundaries
    # This creates a continuous mathematical function for the walls
    try:
        pchip_li = PchipInterpolator(li_points[:, 0], li_points[:, 1])
        pchip_ma = PchipInterpolator(ma_points[:, 0], ma_points[:, 1])
        
        # 3. Calculate thickness at every integer column using the continuous curves
        x_range = np.arange(W)
        # Only calculate for columns that originally had data to avoid extrapolation
        valid_mask = (x_range >= li_points[:, 0].min()) & (x_range <= li_points[:, 0].max())
        
        t = np.full(W, np.nan, dtype=np.float32)
        # Thickness = |Y_ma - Y_li| at sub-pixel precision
        t[valid_mask] = np.abs(pchip_ma(x_range[valid_mask]) - pchip_li(x_range[valid_mask]))
        return t
    except:
        # Fallback to linear if PCHIP fails due to insufficient data points
        return column_thickness(mask)
    
def column_thickness(mask):
    """Original discrete pixel-counting method (as backup)."""
    mask = _to_uint8_mask(mask)
    H, W = mask.shape
    t = np.full(W, np.nan, dtype=np.float32)
    for x in range(W):
        ys = np.where(mask[:, x] == 1)[0]
        if len(ys) > 0:
            t[x] = float(ys.max() - ys.min())
    return t

def mae_cimt_pixel(pred_roi, gt_roi):
    """
    Calculates MAE using the PCHIP-based sub-pixel thickness method.
    """
    # Now using the improved PCHIP thickness calculation
    gt_t = column_thickness_pchip(gt_roi)
    pr_t = column_thickness_pchip(pred_roi)
    
    valid = ~np.isnan(gt_t)
    if valid.sum() == 0:
        return np.nan
        
    # Replace NaNs in prediction where GT exists with 0.0 (penalty for missing segmentation)
    pr_t_filled = np.copy(pr_t)
    pr_t_filled[np.isnan(pr_t_filled) & valid] = 0.0
    
    return float(np.mean(np.abs(pr_t_filled[valid] - gt_t[valid])))

def mae_cimt_mm(pred_roi, gt_roi, cf):
    mae_px = mae_cimt_pixel(pred_roi, gt_roi)
    if cf is None or cf <= 0 or np.isnan(mae_px):
        return np.nan
    return float(mae_px * float(cf))

def save_plots(history, path_models, filename="training_unet_history.png"):
    epochs = range(1, len(history['train_loss']) + 1)
    
    val_dice = [m['mean'] for m in history['val_dice']]
    val_iou  = [m['mean'] for m in history['val_iou']]
    val_mae  = [m['mean'] for m in history['val_mae_mm']]

    plt.figure(figsize=(18, 5))

    # Plot Loss
    plt.subplot(1, 3, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    plt.title('Loss')
    plt.legend()

    # Plot Dice & IoU
    plt.subplot(1, 3, 2)
    plt.plot(epochs, val_dice, 'g-', label='Val Dice')
    plt.plot(epochs, val_iou, 'orange', label='Val IoU')
    plt.title('Segmentation Metrics')
    plt.legend()
    
    # Plot MAE (mm)
    plt.subplot(1, 3, 3)
    plt.plot(epochs, val_mae, 'purple', label='Val MAE (mm)')
    plt.title('MAE CIMT (mm)')
    plt.legend()

    plt.tight_layout()
    plot_path = path_models / filename
    plt.savefig(plot_path)
    print(f"Plot saved to {plot_path}")

def set_global_seed(seed=42):
    # 1. Python built-in random
    random.seed(seed)
    
    # 2. OS Environment
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # 3. Numpy
    np.random.seed(seed)
    
    # 4. PyTorch CPU
    torch.manual_seed(seed)
    
    # 5. PyTorch GPU
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed) # for multi-GPU
    
    # 6. CuDNN determinism
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"Global seed set to {seed} for reproducibility.")