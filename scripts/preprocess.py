import os
import sys
import argparse
import numpy as np
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.sh_utils import load_nifti, save_nifti, dwi_to_sh, compute_csd
from dipy.core.gradients import gradient_table
from data.dataset import apply_direction_dropout


def preprocess_subject(dwi_path, bval_path, bvec_path, mask_path, output_dir,
                       sh_order=8, b_value=None):
    os.makedirs(output_dir, exist_ok=True)

    dwi_data, affine, header = load_nifti(dwi_path)
    bvals = np.loadtxt(bval_path)
    bvecs = np.loadtxt(bvec_path)
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T
    mask, _, _ = load_nifti(mask_path)

    if b_value is not None:
        sel = (bvals < 50) | (np.abs(bvals - b_value) < 100)
        dwi_data = dwi_data[..., sel]
        bvals = bvals[sel]
        bvecs = bvecs[sel]

    gtab = gradient_table(bvals, bvecs)

    print("Computing SH signal ODF...")
    sh_signal = dwi_to_sh(dwi_data, gtab, sh_order=sh_order)
    save_nifti(sh_signal.astype(np.float32), affine,
               os.path.join(output_dir, 'sh_signal.nii.gz'))

    print("Computing CSD fODF (ground truth)...")
    fodf_gt, response = compute_csd(dwi_data, gtab, sh_order=sh_order, mask=mask)
    save_nifti(fodf_gt.astype(np.float32), affine,
               os.path.join(output_dir, 'fodf_csd.nii.gz'))

    print(f"Saved preprocessed data to {output_dir}")
    return sh_signal, fodf_gt


def preprocess_with_augmentation(dwi_path, bval_path, bvec_path, mask_path, output_dir,
                                  sh_order=8, b_value=None, n_augments=5, min_directions=45):
    os.makedirs(output_dir, exist_ok=True)

    dwi_data, affine, _ = load_nifti(dwi_path)
    bvals = np.loadtxt(bval_path)
    bvecs = np.loadtxt(bvec_path)
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T
    mask, _, _ = load_nifti(mask_path)

    if b_value is not None:
        sel = (bvals < 50) | (np.abs(bvals - b_value) < 100)
        dwi_data = dwi_data[..., sel]
        bvals = bvals[sel]
        bvecs = bvecs[sel]

    gtab_full = gradient_table(bvals, bvecs)
    fodf_full, _ = compute_csd(dwi_data, gtab_full, sh_order=sh_order, mask=mask)
    save_nifti(fodf_full.astype(np.float32), affine,
               os.path.join(output_dir, 'fodf_full.nii.gz'))

    for i in range(n_augments):
        dwi_drop, bvals_drop, bvecs_drop = apply_direction_dropout(
            dwi_data, bvals, bvecs, min_directions=min_directions)
        gtab_drop = gradient_table(bvals_drop, bvecs_drop)
        sh_drop = dwi_to_sh(dwi_data[..., :len(bvals_drop)], gtab_drop, sh_order=sh_order)
        save_nifti(sh_drop.astype(np.float32), affine,
                   os.path.join(output_dir, f'sh_signal_aug{i}.nii.gz'))

    print(f"Generated {n_augments} augmented SH signals with full-direction CSD label")


def main(args):
    preprocess_subject(
        args.dwi, args.bval, args.bvec, args.mask, args.output,
        sh_order=args.sh_order, b_value=args.b_value
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dwi', type=str, required=True)
    parser.add_argument('--bval', type=str, required=True)
    parser.add_argument('--bvec', type=str, required=True)
    parser.add_argument('--mask', type=str, required=True)
    parser.add_argument('--output', type=str, required=True)
    parser.add_argument('--sh_order', type=int, default=8)
    parser.add_argument('--b_value', type=int, default=None)
    args = parser.parse_args()
    main(args)
