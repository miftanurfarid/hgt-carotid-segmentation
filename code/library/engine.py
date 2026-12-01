# File: code/library/engine.py
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset # Import Subset for dataset splits.
from tqdm import tqdm
import numpy as np
import time
import cv2
from utils import (
    mae_cimt_mm, save_plots, count_parameters
)
from sklearn.model_selection import KFold
from model_factory import get_model
from losses import HybridPatchDiceLoss, M3MultiTaskLoss # Import custom loss functions.

def rand_bbox(size, lam):
    """Generate a random bounding box for CutMix."""
    H = size[2]
    W = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # Choose a random center point.
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2

# Train the model for one epoch.
def train_one_epoch(model, loader, criterion, optimizer, device, active_augs=None):
    if active_augs is None:
        active_augs = []
        
    apply_cutmix = "cutmix" in active_augs
    model.train()
    total_loss = 0
    
    for batch in tqdm(loader, desc="Training", leave=False):
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        # =====================================================================
        # Scenario 4: Apply CutMix with a 50% probability per batch.
        # =====================================================================
        if apply_cutmix and np.random.rand() < 0.5:
            # Sample the mixing ratio (lam) from a beta distribution.
            lam = np.random.beta(1.0, 1.0)
            
            # Shuffle sample indices within the batch.
            rand_index = torch.randperm(images.size()[0]).to(device)
            
            # Get the bounding-box coordinates.
            bbx1, bby1, bbx2, bby2 = rand_bbox(images.size(), lam)
            
            # Replace the selected region in each image and mask with the corresponding region from a shuffled sample.
            images[:, :, bby1:bby2, bbx1:bbx2] = images[rand_index, :, bby1:bby2, bbx1:bbx2]
            masks[:, :, bby1:bby2, bbx1:bbx2] = masks[rand_index, :, bby1:bby2, bbx1:bbx2]

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        
    return total_loss / len(loader.dataset)

def validate_medical(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    
    # Collect per-image metric values.
    metrics = {
        "dice": [], "iou": [], "acc": [], "recall": [], "mae_mm": []
    }
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation", leave=False):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            
            # Forward pass
            # For M3-UNet, request a dictionary (return_dict=True) so the multitask
            # loss (foreground, background, boundary) can be computed in evaluation mode.
            # For models that do not accept this argument, use the standard tensor output.
            try:
                outputs = model(images, return_dict=True)
            except TypeError:
                outputs = model(images)
            if isinstance(outputs, dict):
                loss = criterion(outputs, masks)
                seg_logits = outputs["fg"][0]      # Final foreground logits.
            else:
                loss = criterion(outputs, masks)
                seg_logits = outputs
            total_loss += loss.item() * images.size(0)

            # ========================================================
            # 1. VECTORIZED GPU METRICS
            # Compute metrics for the entire batch without a Python loop.
            # ========================================================
            probs = torch.sigmoid(seg_logits)
            preds = (probs > 0.5).float()
            
            # Operate on the spatial dimensions (height, width) at dim=(2, 3).
            intersection = (preds * masks).sum(dim=(2, 3))
            union = preds.sum(dim=(2, 3)) + masks.sum(dim=(2, 3))
            
            # Compute the basic metrics.
            dice_batch = (2. * intersection + 1e-8) / (union + 1e-8)
            iou_batch = (intersection + 1e-8) / (union - intersection + 1e-8)
            
            correct = (preds == masks).float().sum(dim=(2, 3))
            total_pixels = preds.size(2) * preds.size(3)
            acc_batch = correct / total_pixels
            
            tp = intersection
            fn = (masks * (1 - preds)).sum(dim=(2, 3))
            recall_batch = (tp + 1e-8) / (tp + fn + 1e-8)
            
            # Transfer each batch of metric values to the CPU and append them to the lists.
            metrics["dice"].extend(dice_batch.cpu().numpy())
            metrics["iou"].extend(iou_batch.cpu().numpy())
            metrics["acc"].extend(acc_batch.cpu().numpy())
            metrics["recall"].extend(recall_batch.cpu().numpy())

            # ========================================================
            # 2. CPU METRICS (PCHIP-based clinical MAE)
            # Compute MAE against ref_mask (Manual-A1), not the training ground truth.
            # ========================================================
            pred_cpu = preds.cpu().numpy()
            ref_cpu  = batch["ref_mask"].cpu().numpy()

            bs = images.size(0)
            for i in range(bs):
                pred_img = pred_cpu[i, 0].astype(np.uint8)
                ref_img  = ref_cpu[i, 0].astype(np.uint8)

                roi_hw = batch["roi_hw"][i]
                H0, W0 = int(roi_hw[0]), int(roi_hw[1])
                cf_val = float(batch["cf"][i])
                cf = None if cf_val <= 0 else cf_val

                # Compute the unpadded image dimensions within the 256 x 256 canvas.
                scale = 256.0 / max(H0, W0)
                new_h, new_w = int(H0 * scale), int(W0 * scale)

                # Remove the black padding on the right and bottom.
                pred_cropped = pred_img[:new_h, :new_w]
                ref_cropped  = ref_img[:new_h, :new_w]

                # Resize the unpadded masks to the original ROI resolution.
                pred_roi = cv2.resize(pred_cropped, (W0, H0), interpolation=cv2.INTER_NEAREST)
                ref_roi  = cv2.resize(ref_cropped,  (W0, H0), interpolation=cv2.INTER_NEAREST)

                mae_mm = mae_cimt_mm(pred_roi, ref_roi, cf)
                if not np.isnan(mae_mm):
                    metrics["mae_mm"].append(mae_mm)

    avg_loss = total_loss / len(loader.dataset)
    
    # Compute the mean and standard deviation for each metric.
    results = {}
    for k, v in metrics.items():
        results[k] = {
            "mean": np.mean(v) if v else 0.0,
            "std": np.std(v) if v else 0.0
        }
    
    return avg_loss, results

def validate_medical_ensemble(models, loader, device):
    for m in models:
        m.eval()
        
    metrics = {
        "dice": [], "iou": [], "acc": [], "recall": [], "mae_mm": []
    }
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Ensemble Test Eval", leave=False):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            
            # ========================================================
            # ENSEMBLE FORWARD PASS (MEAN PROBABILITIES)
            # ========================================================
            ensemble_probs = torch.zeros_like(masks, dtype=torch.float32)
            for model in models:
                outputs = model(images)
                ensemble_probs += torch.sigmoid(outputs)
            
            # Average the probabilities across all K models.
            ensemble_probs /= len(models)
            
            # Threshold the averaged probabilities.
            preds = (ensemble_probs > 0.5).float()
            
            # ========================================================
            # Compute the remaining metrics as in validate_medical.
            # ========================================================
            intersection = (preds * masks).sum(dim=(2, 3))
            union = preds.sum(dim=(2, 3)) + masks.sum(dim=(2, 3))
            
            dice_batch = (2. * intersection + 1e-8) / (union + 1e-8)
            iou_batch = (intersection + 1e-8) / (union - intersection + 1e-8)
            
            correct = (preds == masks).float().sum(dim=(2, 3))
            total_pixels = preds.size(2) * preds.size(3)
            acc_batch = correct / total_pixels
            
            tp = intersection
            fn = (masks * (1 - preds)).sum(dim=(2, 3))
            recall_batch = (tp + 1e-8) / (tp + fn + 1e-8)
            
            metrics["dice"].extend(dice_batch.cpu().numpy())
            metrics["iou"].extend(iou_batch.cpu().numpy())
            metrics["acc"].extend(acc_batch.cpu().numpy())
            metrics["recall"].extend(recall_batch.cpu().numpy())

            pred_cpu = preds.cpu().numpy()
            ref_cpu  = batch["ref_mask"].cpu().numpy()
            
            bs = images.size(0)
            for i in range(bs):
                pred_img = pred_cpu[i, 0].astype(np.uint8)
                ref_img  = ref_cpu[i, 0].astype(np.uint8)
                
                roi_hw = batch["roi_hw"][i]
                H0, W0 = int(roi_hw[0]), int(roi_hw[1])
                cf_val = float(batch["cf"][i])
                cf = None if cf_val <= 0 else cf_val

                # Compute the unpadded dimensions before restoring the original ROI size.
                scale = 256.0 / max(H0, W0)
                new_h, new_w = int(H0 * scale), int(W0 * scale)
                
                pred_cropped = pred_img[:new_h, :new_w]
                ref_cropped  = ref_img[:new_h, :new_w]

                pred_roi = cv2.resize(pred_cropped, (W0, H0), interpolation=cv2.INTER_NEAREST)
                ref_roi  = cv2.resize(ref_cropped,  (W0, H0), interpolation=cv2.INTER_NEAREST)

                mae_mm = mae_cimt_mm(pred_roi, ref_roi, cf)
                if not np.isnan(mae_mm):
                    metrics["mae_mm"].append(mae_mm)

    results = {}
    for k, v in metrics.items():
        results[k] = {
            "mean": np.mean(v) if v else 0.0,
            "std": np.std(v) if v else 0.0
        }
    
    return results

def run_kfold_training(dataset, cfg, train_transform=None, val_transform=None):
    print(f"K-Fold Training started on {cfg['device']}")
    print("-" * 60)
    
    total_len = len(dataset)
    ratios = cfg.get('split_ratios', [0.85, 0.15]) 
    test_size = int(ratios[1] * total_len)
    cv_size = total_len - test_size
    
    # 1. Split the data into K-fold cross-validation and holdout test sets.
    generator = torch.Generator().manual_seed(42)
    cv_split, test_split = random_split(
        dataset, [cv_size, test_size], generator=generator
    )
    
    # Prepare the same holdout test set for all folds.
    test_dataset = copy.deepcopy(dataset)
    test_dataset.transform = val_transform
    test_data = Subset(test_dataset, test_split.indices)
    test_loader = DataLoader(test_data, batch_size=cfg['batch_size']*2, shuffle=False, num_workers=cfg['num_workers'], pin_memory=True)
    
    print(f"Data split: {cv_size} for K-fold cross-validation, {test_size} for holdout testing.")
    
    # 2. Initialize K-fold cross-validation.
    k_folds = cfg.get('k_folds', 5)
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    cv_indices = cv_split.indices
    
    fold_results = [] # Store the best metrics from each fold.
    
    for fold, (train_idx_rel, val_idx_rel) in enumerate(kf.split(cv_indices)):
        print(f"\n{'='*40}")
        print(f"Starting fold {fold + 1}/{k_folds}")
        print(f"{'='*40}")
        
        # Map fold-relative indices back to the original dataset indices.
        train_idx = [cv_indices[i] for i in train_idx_rel]
        val_idx = [cv_indices[i] for i in val_idx_rel]
        
        train_dataset = copy.deepcopy(dataset)
        val_dataset = copy.deepcopy(dataset)
        train_dataset.transform = train_transform
        val_dataset.transform = val_transform
        
        train_data = Subset(train_dataset, train_idx)
        val_data = Subset(val_dataset, val_idx)
        
        train_loader = DataLoader(train_data, batch_size=cfg['batch_size'], shuffle=True, num_workers=cfg['num_workers'], pin_memory=True)
        val_loader = DataLoader(val_data, batch_size=cfg['batch_size']*2, shuffle=False, num_workers=cfg['num_workers'], pin_memory=True)
        
        # Initialize a new model for each fold to prevent weights from carrying over.
        model = get_model(cfg['model_name']).to(cfg['device'])
        loss_name = cfg.get('loss_function', 'bce')
        if loss_name == 'm3_multitask':
            criterion = M3MultiTaskLoss()
        elif loss_name == 'hybrid_patch_dice':
            criterion = HybridPatchDiceLoss(patch_size=16, bce_weight=0.5, dice_weight=0.5)
        else:
            criterion = nn.BCEWithLogitsLoss()

        # By default, use Adam with ReduceLROnPlateau.
        # AdamW and cosine annealing are optional (the M3-UNet paper uses both).
        optim_name = cfg.get('optimizer', 'adam').lower()
        sched_name = cfg.get('scheduler', 'plateau').lower()
        if optim_name == 'adamw':
            optimizer = optim.AdamW(model.parameters(), lr=cfg['lr'])
        else:
            optimizer = optim.Adam(model.parameters(), lr=cfg['lr'])

        if sched_name == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=1e-6)
        else:
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, min_lr=1e-6)
        
        best_dice = -1.0
        best_epoch = 0
        epochs_no_improve = 0
        model_path = cfg['path_models'] / f"{cfg['yaml_filename']}_Fold{fold+1}_Best.pth"

        history = {
            'train_loss': [],
            'val_loss': [],
            'val_dice': [],
            'val_iou': [],
            'val_mae_mm': []
        }
        
        for epoch in range(1, cfg['epochs'] + 1):
            t_loss = train_one_epoch(model, train_loader, criterion, optimizer, cfg['device'],
                                     active_augs=cfg.get('augmentations', []))
            
            v_loss, v_metrics = validate_medical(model, val_loader, criterion, cfg['device'])

            history['train_loss'].append(t_loss)
            history['val_loss'].append(v_loss)
            history['val_dice'].append(v_metrics['dice'])
            history['val_iou'].append(v_metrics['iou'])
            history['val_mae_mm'].append(v_metrics['mae_mm'])
            
            current_dice = v_metrics['dice']['mean']

            if sched_name == 'cosine':
                scheduler.step()
            else:
                scheduler.step(current_dice)

            if current_dice > best_dice:
                best_dice = current_dice
                best_epoch = epoch
                epochs_no_improve = 0
                torch.save(model.state_dict(), model_path)
            else:
                epochs_no_improve += 1
                
            if epochs_no_improve >= cfg['patience']:
                print(f"   Early stopping at epoch {epoch} (Best Dice: {best_dice:.4f} @ Ep {best_epoch})")
                break

        plot_filename = f"{cfg['yaml_filename']}_Fold{fold+1}_metrics.png"
        save_plots(history, cfg['path_models'], filename=plot_filename)
        
        # Store the best validation Dice and checkpoint path for this fold.
        fold_results.append({
            'fold': fold + 1,
            'best_val_dice': best_dice,
            'model_path': model_path
        })
        
    # 3. Summarize cross-validation results.
    print("\n" + "="*60)
    print("K-FOLD CROSS-VALIDATION SUMMARY")
    
    # Collect the best validation Dice scores from all folds.
    all_fold_dice = [res['best_val_dice'] for res in fold_results]
    
    # Compute the mean and standard deviation.
    avg_dice = np.mean(all_fold_dice)
    std_dice = np.std(all_fold_dice)
    
    for res in fold_results:
        print(f"Fold {res['fold']}: Best Val Dice = {res['best_val_dice']:.4f}")
        
    # Report the result as mean ± standard deviation.
    print(f"Mean cross-validation Dice: {avg_dice:.4f} ± {std_dice:.4f}")
    print("="*60)
    
    # 4. Evaluate the holdout test set using an ensemble of all folds.
    print(f"\nEvaluating the holdout test set with an ensemble of {k_folds} folds...")
    
    # Load the best checkpoint from each fold.
    ensemble_models = []
    for res in fold_results:
        model = get_model(cfg['model_name']).to(cfg['device'])
        model.load_state_dict(torch.load(res['model_path']))
        ensemble_models.append(model)
    
    # Run ensemble inference on the holdout test set.
    test_metrics = validate_medical_ensemble(ensemble_models, test_loader, cfg['device'])
    
    print(f"\nTest Data Evaluation Results (ENSEMBLE):")
    print(f"\n   Test Dice      : {test_metrics['dice']['mean']:.4f} ± {test_metrics['dice']['std']:.4f}")
    print(f"\n   Test IoU       : {test_metrics['iou']['mean']:.4f} ± {test_metrics['iou']['std']:.4f}") # Report the test IoU.
    print(f"\n   Test MAE (mm)  : {test_metrics['mae_mm']['mean']:.4f} ± {test_metrics['mae_mm']['std']:.4f}")
    print("="*60)

    # Return summary metrics for the caller to save or aggregate.
    return {
        'cv_dice_mean': float(avg_dice),
        'cv_dice_std': float(std_dice),
        'cv_fold_dice': [float(res['best_val_dice']) for res in fold_results],
        'test_dice_mean': float(test_metrics['dice']['mean']),
        'test_dice_std': float(test_metrics['dice']['std']),
        'test_iou_mean': float(test_metrics['iou']['mean']),
        'test_iou_std': float(test_metrics['iou']['std']),
        'test_mae_mm_mean': float(test_metrics['mae_mm']['mean']),
        'test_mae_mm_std': float(test_metrics['mae_mm']['std']),
    }