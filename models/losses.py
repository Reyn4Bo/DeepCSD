import torch
import torch.nn as nn


class DeepCSDLoss(nn.Module):
    """Combined loss: accuracy (L1) + reproducibility (L2).

    Loss = alpha * MSE(y_true, y_pred) + beta * MSE(P_B1, P_B2)
    """

    def __init__(self, alpha=1.0, beta=1.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.mse = nn.MSELoss()

    def forward(self, y_pred, y_true, p_b1=None, p_b2=None):
        loss1 = self.mse(y_pred, y_true)

        if p_b1 is not None and p_b2 is not None:
            loss2 = self.mse(p_b1, p_b2)
            total = self.alpha * loss1 + self.beta * loss2
            return total, loss1.item(), loss2.item()

        return self.alpha * loss1, loss1.item(), 0.0


class AccuracyLoss(nn.Module):
    """MSE loss between predicted and ground truth SH coefficients."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, y_pred, y_true):
        return self.mse(y_pred, y_true)


class ReproducibilityLoss(nn.Module):
    """MSE loss between scan/rescan predictions (expects 0 difference)."""

    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()

    def forward(self, p_scan, p_rescan):
        return self.mse(p_scan, p_rescan)
