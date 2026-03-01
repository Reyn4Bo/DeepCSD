import numpy as np
import torch


def angular_correlation_coefficient(u, v):
    """ACC between two sets of SH coefficients. Excludes 0th order (k=0)."""
    if isinstance(u, torch.Tensor):
        u = u.detach().cpu().numpy()
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu().numpy()

    u_high = u[..., 1:]
    v_high = v[..., 1:]

    num = np.sum(u_high * v_high, axis=-1)
    denom = np.sqrt(np.sum(u_high ** 2, axis=-1)) * np.sqrt(np.sum(v_high ** 2, axis=-1))
    denom = np.maximum(denom, 1e-10)
    acc = num / denom
    return acc


def angular_correlation_coefficient_batch(u, v):
    """Batch ACC computation."""
    if isinstance(u, torch.Tensor):
        u = u.detach().cpu().numpy()
    if isinstance(v, torch.Tensor):
        v = v.detach().cpu().numpy()

    acc_vals = angular_correlation_coefficient(u, v)
    return np.mean(acc_vals), np.std(acc_vals)


def mse_sh(u, v):
    if isinstance(u, torch.Tensor):
        return torch.mean((u - v) ** 2).item()
    return np.mean((u - v) ** 2)


def compute_scan_rescan_consistency(pred_scan, pred_rescan):
    return angular_correlation_coefficient_batch(pred_scan, pred_rescan)


def compute_accuracy(pred, gt):
    return angular_correlation_coefficient_batch(pred, gt)


def wilcoxon_test(acc_model, acc_baseline):
    from scipy.stats import wilcoxon
    stat, pvalue = wilcoxon(acc_model, acc_baseline)
    return stat, pvalue
