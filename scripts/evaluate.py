import os
import sys
import argparse
import yaml
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_model
from utils.metrics import (angular_correlation_coefficient, angular_correlation_coefficient_batch,
                           compute_scan_rescan_consistency, wilcoxon_test)
from utils.sh_utils import load_nifti, compute_csd, dwi_to_sh
from utils.visualization import plot_acc_histogram, plot_acc_spatial_map
from scripts.inference import predict_volume, predict_volume_voxelwise
from dipy.core.gradients import gradient_table


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def evaluate_accuracy(fodf_pred, fodf_gt, wm_mask):
    coords = np.argwhere(wm_mask > 0)
    pred_vals = np.array([fodf_pred[x, y, z, :] for x, y, z in coords])
    gt_vals = np.array([fodf_gt[x, y, z, :] for x, y, z in coords])
    mean_acc, std_acc = angular_correlation_coefficient_batch(pred_vals, gt_vals)
    return mean_acc, std_acc


def evaluate_scan_rescan(fodf_scan, fodf_rescan, wm_mask):
    coords = np.argwhere(wm_mask > 0)
    scan_vals = np.array([fodf_scan[x, y, z, :] for x, y, z in coords])
    rescan_vals = np.array([fodf_rescan[x, y, z, :] for x, y, z in coords])
    mean_acc, std_acc = angular_correlation_coefficient_batch(scan_vals, rescan_vals)
    return mean_acc, std_acc


def compute_acc_spatial_map(fodf_a, fodf_b, wm_mask):
    acc_map = np.zeros(wm_mask.shape, dtype=np.float32)
    coords = np.argwhere(wm_mask > 0)
    for x, y, z in coords:
        acc_map[x, y, z] = angular_correlation_coefficient(
            fodf_a[x, y, z, :], fodf_b[x, y, z, :])
    return acc_map


def evaluate_direction_dropout(model, dwi_data, bvals, bvecs, gtab_full, wm_mask,
                               fodf_gt, config, device, n_repeats=10):
    from data.dataset import apply_direction_dropout
    n_coeffs = config['data']['n_coeffs']
    sh_order = config['data']['sh_order']
    patch_size = config['data']['patch_size']
    model_type = config['model']['type']

    direction_counts = list(range(45, 96, 5))
    results = {'n_dirs': [], 'acc_csd_mean': [], 'acc_csd_std': [],
               'acc_dl_mean': [], 'acc_dl_std': []}

    for n_dirs in direction_counts:
        acc_csd_list = []
        acc_dl_list = []

        for _ in range(n_repeats):
            dwi_drop, bvals_drop, bvecs_drop = apply_direction_dropout(
                dwi_data, bvals, bvecs, n_keep=n_dirs)
            gtab_drop = gradient_table(bvals_drop, bvecs_drop)

            sh_drop = dwi_to_sh(dwi_data[..., :len(bvals_drop)], gtab_drop, sh_order=sh_order)
            fodf_csd, _ = compute_csd(dwi_data[..., :len(bvals_drop)], gtab_drop,
                                      sh_order=sh_order, mask=wm_mask)

            if model_type == 'patchwise':
                fodf_dl = predict_volume(model, sh_drop, wm_mask, patch_size, n_coeffs, device)
            else:
                fodf_dl = predict_volume_voxelwise(model, sh_drop, wm_mask, n_coeffs, device)

            acc_csd, _ = evaluate_accuracy(fodf_csd, fodf_gt, wm_mask)
            acc_dl, _ = evaluate_accuracy(fodf_dl, fodf_gt, wm_mask)

            acc_csd_list.append(acc_csd)
            acc_dl_list.append(acc_dl)

        results['n_dirs'].append(n_dirs)
        results['acc_csd_mean'].append(np.mean(acc_csd_list))
        results['acc_csd_std'].append(np.std(acc_csd_list))
        results['acc_dl_mean'].append(np.mean(acc_dl_list))
        results['acc_dl_std'].append(np.std(acc_dl_list))

    return results


def main(args):
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print("Evaluation script. Provide paths to test data for full evaluation.")
    print("Usage: modify this script to load your specific test data.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    args = parser.parse_args()
    main(args)
