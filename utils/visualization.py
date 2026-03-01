import numpy as np
import matplotlib.pyplot as plt
from dipy.viz import actor, window
from dipy.data import get_sphere


def plot_acc_histogram(acc_csd, acc_dl, subject_name='', save_path=None):
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.hist(acc_csd.flatten(), bins=50, alpha=0.6, label=f'CSD (Mean={np.mean(acc_csd):.3f})')
    ax.hist(acc_dl.flatten(), bins=50, alpha=0.6, label=f'DL (Mean={np.mean(acc_dl):.3f})')
    ax.set_xlabel('Angular Correlation Coefficient')
    ax.set_ylabel('Number of voxels')
    ax.set_title(f'ACC Histogram - {subject_name}')
    ax.legend()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_acc_spatial_map(acc_map, slice_idx, title='', save_path=None):
    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    im = ax.imshow(acc_map[:, :, slice_idx].T, cmap='hot', vmin=0.5, vmax=1.0, origin='lower')
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label='ACC')
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_direction_dropout_curve(n_dirs_list, acc_csd_list, acc_dl_list, std_csd=None, std_dl=None, save_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(n_dirs_list, acc_csd_list, 'b--o', label='CSD reconstruction')
    ax1.plot(n_dirs_list, acc_dl_list, 'r--o', label='DL prediction')
    if std_csd is not None:
        ax1.fill_between(n_dirs_list,
                         np.array(acc_csd_list) - np.array(std_csd),
                         np.array(acc_csd_list) + np.array(std_csd), alpha=0.2, color='blue')
    if std_dl is not None:
        ax1.fill_between(n_dirs_list,
                         np.array(acc_dl_list) - np.array(std_dl),
                         np.array(acc_dl_list) + np.array(std_dl), alpha=0.2, color='red')
    ax1.set_xlabel('Number of diffusion directions')
    ax1.set_ylabel('ACC')
    ax1.set_title('Compared with silver standard')
    ax1.legend()

    ax2.set_xlabel('Number of diffusion directions')
    ax2.set_ylabel('ACC')
    ax2.set_title('Compared with self estimation from full direction signal')
    ax2.legend()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_curves(train_losses, val_losses, save_path=None):
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(train_losses, label='Train Loss')
    ax.plot(val_losses, label='Val Loss')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Training Curves')
    ax.legend()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
