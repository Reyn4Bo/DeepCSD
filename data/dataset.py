import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
from utils.sh_utils import dwi_to_sh, compute_csd, load_nifti, validate_bvec_distribution
from dipy.core.gradients import gradient_table


class PatchDataset(Dataset):
    def __init__(self, sh_signals, fodf_gt, wm_mask, patch_size=3, indices=None):
        self.sh_signals = sh_signals
        self.fodf_gt = fodf_gt
        self.wm_mask = wm_mask
        self.patch_size = patch_size
        self.pad = patch_size // 2

        if indices is None:
            coords = np.argwhere(wm_mask > 0)
            self.coords = coords
        else:
            self.coords = indices

        self._pad_volumes()

    def _pad_volumes(self):
        p = self.pad
        self.sh_padded = np.pad(self.sh_signals,
                                ((p, p), (p, p), (p, p), (0, 0)),
                                mode='constant', constant_values=0)
        self.fodf_padded = np.pad(self.fodf_gt,
                                  ((p, p), (p, p), (p, p), (0, 0)),
                                  mode='constant', constant_values=0)

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        x, y, z = self.coords[idx]
        p = self.pad
        xp, yp, zp = x + p, y + p, z + p

        patch = self.sh_padded[xp - p:xp + p + 1,
                               yp - p:yp + p + 1,
                               zp - p:zp + p + 1, :]
        target = self.fodf_padded[xp, yp, zp, :]

        patch = torch.FloatTensor(patch).permute(3, 0, 1, 2)  # (C, D, H, W)
        target = torch.FloatTensor(target)
        return patch, target


class VoxelDataset(Dataset):
    def __init__(self, sh_signals, fodf_gt, wm_mask, indices=None):
        self.sh_signals = sh_signals
        self.fodf_gt = fodf_gt

        if indices is None:
            coords = np.argwhere(wm_mask > 0)
            self.coords = coords
        else:
            self.coords = indices

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        x, y, z = self.coords[idx]
        signal = torch.FloatTensor(self.sh_signals[x, y, z, :])
        target = torch.FloatTensor(self.fodf_gt[x, y, z, :])
        return signal, target


class ScanRescanPatchDataset(Dataset):
    def __init__(self, sh_signals_a, fodf_gt_a, sh_scan, sh_rescan, wm_mask_a, wm_mask_b, patch_size=3):
        self.patch_size = patch_size
        self.pad = patch_size // 2

        self.sh_a = sh_signals_a
        self.fodf_a = fodf_gt_a
        self.sh_scan = sh_scan
        self.sh_rescan = sh_rescan

        coords_a = np.argwhere(wm_mask_a > 0)
        coords_b = np.argwhere(wm_mask_b > 0)

        self.coords_a = coords_a
        min_len = min(len(coords_a), len(coords_b))
        self.coords_b = coords_b[:min_len]
        self.coords_a = coords_a[:min_len]

        self._pad_all()

    def _pad_all(self):
        p = self.pad
        self.sh_a_pad = np.pad(self.sh_a, ((p,p),(p,p),(p,p),(0,0)), mode='constant')
        self.fodf_a_pad = np.pad(self.fodf_a, ((p,p),(p,p),(p,p),(0,0)), mode='constant')
        self.sh_scan_pad = np.pad(self.sh_scan, ((p,p),(p,p),(p,p),(0,0)), mode='constant')
        self.sh_rescan_pad = np.pad(self.sh_rescan, ((p,p),(p,p),(p,p),(0,0)), mode='constant')

    def __len__(self):
        return len(self.coords_a)

    def _extract_patch(self, vol, coord):
        p = self.pad
        x, y, z = coord + p
        return vol[x-p:x+p+1, y-p:y+p+1, z-p:z+p+1, :]

    def __getitem__(self, idx):
        ca = self.coords_a[idx]
        cb = self.coords_b[idx % len(self.coords_b)]

        patch_a = self._extract_patch(self.sh_a_pad, ca)
        target_a = self.fodf_a_pad[ca[0]+self.pad, ca[1]+self.pad, ca[2]+self.pad, :]

        patch_b1 = self._extract_patch(self.sh_scan_pad, cb)
        patch_b2 = self._extract_patch(self.sh_rescan_pad, cb)

        patch_a = torch.FloatTensor(patch_a).permute(3, 0, 1, 2)
        target_a = torch.FloatTensor(target_a)
        patch_b1 = torch.FloatTensor(patch_b1).permute(3, 0, 1, 2)
        patch_b2 = torch.FloatTensor(patch_b2).permute(3, 0, 1, 2)

        return patch_a, target_a, patch_b1, patch_b2


class ScanRescanVoxelDataset(Dataset):
    def __init__(self, sh_signals_a, fodf_gt_a, sh_scan, sh_rescan, wm_mask_a, wm_mask_b):
        coords_a = np.argwhere(wm_mask_a > 0)
        coords_b = np.argwhere(wm_mask_b > 0)

        min_len = min(len(coords_a), len(coords_b))
        self.coords_a = coords_a[:min_len]
        self.coords_b = coords_b[:min_len]

        self.sh_a = sh_signals_a
        self.fodf_a = fodf_gt_a
        self.sh_scan = sh_scan
        self.sh_rescan = sh_rescan

    def __len__(self):
        return len(self.coords_a)

    def __getitem__(self, idx):
        xa, ya, za = self.coords_a[idx]
        xb, yb, zb = self.coords_b[idx % len(self.coords_b)]

        signal_a = torch.FloatTensor(self.sh_a[xa, ya, za, :])
        target_a = torch.FloatTensor(self.fodf_a[xa, ya, za, :])
        signal_b1 = torch.FloatTensor(self.sh_scan[xb, yb, zb, :])
        signal_b2 = torch.FloatTensor(self.sh_rescan[xb, yb, zb, :])

        return signal_a, target_a, signal_b1, signal_b2


def apply_direction_dropout(dwi_data, bvals, bvecs, min_directions=45, n_keep=None):
    b0_mask = bvals < 50
    dwi_mask = ~b0_mask
    dwi_indices = np.where(dwi_mask)[0]
    n_dwi = len(dwi_indices)

    if n_keep is None:
        n_keep = np.random.randint(min_directions, n_dwi + 1)
    n_keep = max(min_directions, min(n_keep, n_dwi))

    for _ in range(100):
        keep = np.random.choice(dwi_indices, size=n_keep, replace=False)
        kept_bvecs = bvecs[keep]
        if validate_bvec_distribution(kept_bvecs):
            break

    all_keep = np.sort(np.concatenate([np.where(b0_mask)[0], keep]))
    dwi_dropped = dwi_data[..., all_keep]
    bvals_dropped = bvals[all_keep]
    bvecs_dropped = bvecs[all_keep]
    return dwi_dropped, bvals_dropped, bvecs_dropped


def prepare_data(dwi_path, bval_path, bvec_path, mask_path, sh_order=8, b_value=None):
    dwi_data, affine, _ = load_nifti(dwi_path)
    bvals = np.loadtxt(bval_path)
    bvecs = np.loadtxt(bvec_path)
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T

    mask_data, _, _ = load_nifti(mask_path)

    if b_value is not None:
        sel = (bvals < 50) | (np.abs(bvals - b_value) < 100)
        dwi_data = dwi_data[..., sel]
        bvals = bvals[sel]
        bvecs = bvecs[sel]

    gtab = gradient_table(bvals, bvecs)
    sh_signal = dwi_to_sh(dwi_data, gtab, sh_order=sh_order)
    fodf_gt, response = compute_csd(dwi_data, gtab, sh_order=sh_order, mask=mask_data)

    return sh_signal, fodf_gt, mask_data, affine, gtab
