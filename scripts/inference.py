import os
import sys
import argparse
import yaml
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_model
from utils.sh_utils import dwi_to_sh, load_nifti, save_nifti
from dipy.core.gradients import gradient_table


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def predict_volume(model, sh_signal, wm_mask, patch_size, n_coeffs, device, batch_size=1024):
    model.eval()
    pad = patch_size // 2
    sh_padded = np.pad(sh_signal, ((pad,pad),(pad,pad),(pad,pad),(0,0)), mode='constant')

    coords = np.argwhere(wm_mask > 0)
    output = np.zeros((*sh_signal.shape[:3], n_coeffs), dtype=np.float32)

    for start in tqdm(range(0, len(coords), batch_size), desc='Predicting'):
        end = min(start + batch_size, len(coords))
        batch_coords = coords[start:end]
        patches = []
        for (x, y, z) in batch_coords:
            xp, yp, zp = x + pad, y + pad, z + pad
            patch = sh_padded[xp-pad:xp+pad+1, yp-pad:yp+pad+1, zp-pad:zp+pad+1, :]
            patches.append(patch)

        patches = np.array(patches)
        patches = torch.FloatTensor(patches).permute(0, 4, 1, 2, 3).to(device)

        with torch.no_grad():
            preds = model(patches).cpu().numpy()

        for i, (x, y, z) in enumerate(batch_coords):
            output[x, y, z, :] = preds[i]

    return output


def predict_volume_voxelwise(model, sh_signal, wm_mask, n_coeffs, device, batch_size=4096):
    model.eval()
    coords = np.argwhere(wm_mask > 0)
    output = np.zeros((*sh_signal.shape[:3], n_coeffs), dtype=np.float32)

    for start in tqdm(range(0, len(coords), batch_size), desc='Predicting'):
        end = min(start + batch_size, len(coords))
        batch_coords = coords[start:end]
        signals = np.array([sh_signal[x, y, z, :] for x, y, z in batch_coords])
        signals = torch.FloatTensor(signals).to(device)

        with torch.no_grad():
            preds = model(signals).cpu().numpy()

        for i, (x, y, z) in enumerate(batch_coords):
            output[x, y, z, :] = preds[i]

    return output


def main(args):
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = build_model(config).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    dwi_data, affine, _ = load_nifti(args.input)
    bvals = np.loadtxt(args.bval)
    bvecs = np.loadtxt(args.bvec)
    if bvecs.shape[0] == 3:
        bvecs = bvecs.T
    mask_data, _, _ = load_nifti(args.mask)

    b_value = config['data'].get('b_value')
    if b_value:
        sel = (bvals < 50) | (np.abs(bvals - b_value) < 100)
        dwi_data = dwi_data[..., sel]
        bvals = bvals[sel]
        bvecs = bvecs[sel]

    gtab = gradient_table(bvals, bvecs)
    sh_signal = dwi_to_sh(dwi_data, gtab, sh_order=config['data']['sh_order'])

    model_type = config['model']['type']
    n_coeffs = config['data']['n_coeffs']

    if model_type == 'patchwise':
        fodf_pred = predict_volume(model, sh_signal, mask_data,
                                   config['data']['patch_size'], n_coeffs, device)
    else:
        fodf_pred = predict_volume_voxelwise(model, sh_signal, mask_data, n_coeffs, device)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    save_nifti(fodf_pred, affine, args.output)
    print(f"Saved fODF prediction to {args.output}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--input', type=str, required=True, help='DWI nifti file')
    parser.add_argument('--bval', type=str, required=True)
    parser.add_argument('--bvec', type=str, required=True)
    parser.add_argument('--mask', type=str, required=True, help='WM mask')
    parser.add_argument('--output', type=str, required=True, help='Output fODF nifti')
    args = parser.parse_args()
    main(args)
