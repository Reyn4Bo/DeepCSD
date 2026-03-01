import os
import sys
import argparse
import yaml
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_model, DeepCSDLoss
from data import PatchDataset, VoxelDataset, ScanRescanPatchDataset, ScanRescanVoxelDataset
from utils.metrics import angular_correlation_coefficient_batch
from utils.visualization import plot_training_curves


def load_config(path):
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def train_epoch(model, loader, criterion, optimizer, device, use_scan_rescan=False):
    model.train()
    total_loss = 0
    total_l1 = 0
    total_l2 = 0
    n_batches = 0

    for batch in loader:
        if use_scan_rescan:
            patch_a, target_a, patch_b1, patch_b2 = [b.to(device) for b in batch]
            pred_a = model(patch_a)
            pred_b1 = model(patch_b1)
            pred_b2 = model(patch_b2)
            loss, l1, l2 = criterion(pred_a, target_a, pred_b1, pred_b2)
        else:
            inputs, targets = batch[0].to(device), batch[1].to(device)
            preds = model(inputs)
            loss, l1, l2 = criterion(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_l1 += l1
        total_l2 += l2
        n_batches += 1

    return total_loss / n_batches, total_l1 / n_batches, total_l2 / n_batches


def validate(model, loader, criterion, device, use_scan_rescan=False):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            if use_scan_rescan:
                patch_a, target_a, patch_b1, patch_b2 = [b.to(device) for b in batch]
                pred_a = model(patch_a)
                pred_b1 = model(patch_b1)
                pred_b2 = model(patch_b2)
                loss, _, _ = criterion(pred_a, target_a, pred_b1, pred_b2)
                all_preds.append(pred_a.cpu())
                all_targets.append(target_a.cpu())
            else:
                inputs, targets = batch[0].to(device), batch[1].to(device)
                preds = model(inputs)
                loss, _, _ = criterion(preds, targets)
                all_preds.append(preds.cpu())
                all_targets.append(targets.cpu())

            total_loss += loss.item()
            n_batches += 1

    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_targets = torch.cat(all_targets, dim=0).numpy()
    acc_mean, acc_std = angular_correlation_coefficient_batch(all_preds, all_targets)

    return total_loss / n_batches, acc_mean, acc_std


def main(args):
    config = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    os.makedirs(config['output']['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['output']['log_dir'], exist_ok=True)

    # --- Build model ---
    model = build_model(config).to(device)

    if config['training'].get('finetune') and config['training'].get('pretrained_checkpoint'):
        checkpoint = torch.load(config['training']['pretrained_checkpoint'], map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        for name, param in model.named_parameters():
            if not any(layer in name for layer in config['training'].get('finetune_layers', [])):
                param.requires_grad = False
        print("Loaded pretrained model, finetuning last layers.")

    # --- Loss & optimizer ---
    alpha = config['training']['alpha']
    beta = config['training']['beta'] if config['training']['use_scan_rescan'] else 0.0
    criterion = DeepCSDLoss(alpha=alpha, beta=beta)

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = optim.Adam(trainable_params, lr=config['training']['lr'],
                           weight_decay=config['training']['weight_decay'])
    scheduler = optim.lr_scheduler.StepLR(optimizer,
                                          step_size=config['training']['scheduler_step'],
                                          gamma=config['training']['scheduler_gamma'])

    # --- Data loading (placeholder - users implement their loading logic) ---
    print("=" * 60)
    print("DATA LOADING")
    print("Implement your data loading here based on your file structure.")
    print("See data/dataset.py for dataset classes.")
    print("Example usage below with synthetic data for demonstration.")
    print("=" * 60)

    n_coeffs = config['data']['n_coeffs']
    patch_size = config['data']['patch_size']
    vol_shape = (40, 50, 40)

    sh_signal = np.random.randn(*vol_shape, n_coeffs).astype(np.float32)
    fodf_gt = np.random.randn(*vol_shape, n_coeffs).astype(np.float32)
    wm_mask = np.ones(vol_shape, dtype=np.float32)

    use_sr = config['training']['use_scan_rescan']
    model_type = config['model']['type']

    if use_sr and model_type == 'patchwise':
        sh_scan = np.random.randn(*vol_shape, n_coeffs).astype(np.float32)
        sh_rescan = np.random.randn(*vol_shape, n_coeffs).astype(np.float32)
        train_dataset = ScanRescanPatchDataset(sh_signal, fodf_gt, sh_scan, sh_rescan,
                                               wm_mask, wm_mask, patch_size=patch_size)
        val_dataset = ScanRescanPatchDataset(sh_signal, fodf_gt, sh_scan, sh_rescan,
                                             wm_mask, wm_mask, patch_size=patch_size)
    elif use_sr and model_type == 'voxelwise':
        sh_scan = np.random.randn(*vol_shape, n_coeffs).astype(np.float32)
        sh_rescan = np.random.randn(*vol_shape, n_coeffs).astype(np.float32)
        train_dataset = ScanRescanVoxelDataset(sh_signal, fodf_gt, sh_scan, sh_rescan,
                                               wm_mask, wm_mask)
        val_dataset = ScanRescanVoxelDataset(sh_signal, fodf_gt, sh_scan, sh_rescan,
                                             wm_mask, wm_mask)
    elif model_type == 'patchwise':
        train_dataset = PatchDataset(sh_signal, fodf_gt, wm_mask, patch_size=patch_size)
        val_dataset = PatchDataset(sh_signal, fodf_gt, wm_mask, patch_size=patch_size)
    else:
        train_dataset = VoxelDataset(sh_signal, fodf_gt, wm_mask)
        val_dataset = VoxelDataset(sh_signal, fodf_gt, wm_mask)

    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'],
                              shuffle=True, num_workers=config['training']['num_workers'],
                              pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'],
                            shuffle=False, num_workers=config['training']['num_workers'],
                            pin_memory=True)

    # --- Training loop ---
    best_val_loss = float('inf')
    train_losses, val_losses = [], []

    for epoch in range(config['training']['epochs']):
        train_loss, l1, l2 = train_epoch(model, train_loader, criterion, optimizer, device,
                                         use_scan_rescan=use_sr)
        val_loss, val_acc, val_acc_std = validate(model, val_loader, criterion, device,
                                                  use_scan_rescan=use_sr)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch {epoch+1}/{config['training']['epochs']} | "
              f"Train Loss: {train_loss:.6f} (L1: {l1:.6f}, L2: {l2:.6f}) | "
              f"Val Loss: {val_loss:.6f} | Val ACC: {val_acc:.4f}±{val_acc_std:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'config': config,
            }, os.path.join(config['output']['checkpoint_dir'], 'best.pth'))

    torch.save({
        'epoch': config['training']['epochs'],
        'model_state_dict': model.state_dict(),
        'config': config,
    }, os.path.join(config['output']['checkpoint_dir'], 'last.pth'))

    plot_training_curves(train_losses, val_losses,
                         save_path=os.path.join(config['output']['log_dir'], 'training_curves.png'))
    print(f"Training complete. Best val loss: {best_val_loss:.6f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    args = parser.parse_args()
    main(args)
