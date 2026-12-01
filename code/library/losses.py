# code/library/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class HybridPatchDiceLoss(nn.Module):
    def __init__(self, patch_size=16, bce_weight=0.5, dice_weight=0.5):
        """
        Combine global BCE and patch-wise Dice loss using maximum aggregation.
        (Following the MSEUnet approach for carotid IMC segmentation.)
        """
        super().__init__()
        self.patch_size = patch_size
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        
        # BCEWithLogitsLoss is more numerically stable than a manual calculation.
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        # 1. Compute global BCE loss for pixel-wise classification.
        bce_loss = self.bce(logits, targets)

        # 2. Compute patch-wise Dice loss.
        probs = torch.sigmoid(logits)
        B, C, H, W = probs.shape
        p = self.patch_size
        
        # Check that the image dimensions are divisible by patch_size.
        assert H % p == 0 and W % p == 0, f"Image dimensions ({H}x{W}) are not divisible by patch_size ({p})"

        # Reshape the tensors to extract patches of shape (B, num_patches, p, p).
        # Split height and width into a grid of patches.
        probs_patches = probs.view(B, C, H // p, p, W // p, p)
        targets_patches = targets.view(B, C, H // p, p, W // p, p)
        
        # Permute and flatten the tensors to group pixels by patch.
        probs_patches = probs_patches.permute(0, 1, 2, 4, 3, 5).reshape(B, -1, p, p)
        targets_patches = targets_patches.permute(0, 1, 2, 4, 3, 5).reshape(B, -1, p, p)

        # Compute Dice for each patch.
        smooth = 1e-8
        intersection = (probs_patches * targets_patches).sum(dim=(2, 3))
        union = probs_patches.sum(dim=(2, 3)) + targets_patches.sum(dim=(2, 3))
        
        dice_per_patch = (2. * intersection + smooth) / (union + smooth)
        
        # Convert each Dice score to a loss (1 - Dice).
        loss_per_patch = 1.0 - dice_per_patch 

        # --- HARD NEGATIVE MINING (MAX AGGREGATION) ---
        # Select the patch with the highest loss in each image.
        patch_dice_loss = loss_per_patch.max(dim=1)[0].mean()

        # 3. Combine BCE and patch-wise Dice into the hybrid loss.
        total_loss = (self.bce_weight * bce_loss) + (self.dice_weight * patch_dice_loss)
        
        return total_loss


# ============================================================================
# M3-UNet multi-task loss (Wang et al. 2026, Sec 3.5, eq 13-18)
# ============================================================================
def _dice_loss(logits, target, smooth=1e-6):
    """Compute region loss Lp = 1 - Dice (Eqs. 14–15) from logits and a binary target."""
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(2, 3))
    union = probs.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2. * inter + smooth) / (union + smooth)
    return 1. - dice.mean()


def _tversky_loss(logits, target, n=0.6, p=0.4, smooth=1e-6):
    """Compute Tversky loss = 1 - TI (Eqs. 17–18), with n weighting false negatives and p weighting false positives."""
    probs = torch.sigmoid(logits)
    tp = (probs * target).sum(dim=(2, 3))
    fn = (target * (1 - probs)).sum(dim=(2, 3))
    fp = ((1 - target) * probs).sum(dim=(2, 3))
    ti = (tp + smooth) / (tp + n * fn + p * fp + smooth)
    return 1. - ti.mean()


def make_boundary_gt(mask, thickness=1):
    """
    Derive the ground-truth boundary Gb from the binary foreground mask.
    The boundary band is the dilated mask minus the eroded mask.
    thickness (px) controls the boundary band through the pooling kernel size.
    """
    m = mask.float()
    k = 2 * thickness + 1
    # Use min pooling for erosion (-maxpool(-x)) and max pooling for dilation.
    dil = F.max_pool2d(m, kernel_size=k, stride=1, padding=thickness)
    ero = -F.max_pool2d(-m, kernel_size=k, stride=1, padding=thickness)
    boundary = (dil - ero).clamp(0, 1)
    return boundary


class M3MultiTaskLoss(nn.Module):
    """
    Total M3-UNet loss (Eq. 13):
      L = lam_fg * sum_i Lp(Gp, Pf_i)              (foreground, deep supervision at three layers)
        + lam_bg * sum_i Lp(1-Gp, Pb_i)            (background,  deep supervision at three layers)
        + lam_b  * Lb(Gb, Pb)                       (boundary, hybrid Dice+Tversky)

    Lp     = Dice loss (eq 14-15)
    Lb     = beta*Dice + gamma*Tversky (eq 16), Tversky n=0.6,p=0.4 (eq 18)
    Optimal weights reported in the paper: lam_fg=lam_bg=lam_b=1, beta=0.8, gamma=0.2.

    The boundary target is derived from the foreground mask during training; no dataset changes are needed.
    The model must return a dictionary {"fg":[...], "bg":[...], "boundary":tensor}
    during training (see m3unet.py).
    """
    def __init__(self, lam_fg=1.0, lam_bg=1.0, lam_b=1.0,
                 beta=0.8, gamma=0.2, tversky_n=0.6, tversky_p=0.4,
                 boundary_thickness=1):
        super().__init__()
        self.lam_fg, self.lam_bg, self.lam_b = lam_fg, lam_bg, lam_b
        self.beta, self.gamma = beta, gamma
        self.tn, self.tp = tversky_n, tversky_p
        self.bt = boundary_thickness

    def _boundary_loss(self, logits, gb):
        return self.beta * _dice_loss(logits, gb) + \
               self.gamma * _tversky_loss(logits, gb, self.tn, self.tp)

    def forward(self, outputs, mask):
        # mask = Gp (foreground GT), binary [B, 1, H, W] tensor
        gp = mask
        gbg = 1.0 - mask
        gb = make_boundary_gt(mask, self.bt)

        fg_logits = outputs["fg"]          # List of three logit tensors.
        bg_logits = outputs["bg"]          # List of three logit tensors.
        b_logits = outputs["boundary"]     # One logit tensor.

        loss_fg = sum(_dice_loss(pf, gp) for pf in fg_logits)
        loss_bg = sum(_dice_loss(pb, gbg) for pb in bg_logits)
        loss_b = self._boundary_loss(b_logits, gb)

        return self.lam_fg * loss_fg + self.lam_bg * loss_bg + self.lam_b * loss_b