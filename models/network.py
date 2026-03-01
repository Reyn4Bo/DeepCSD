import torch
import torch.nn as nn
import torch.nn.functional as F


class VoxelMLP(nn.Module):
    """Voxel-wise MLP baseline (Nath et al. 2019)."""

    def __init__(self, n_coeffs=45):
        super().__init__()
        self.fc1 = nn.Linear(n_coeffs, 400)
        self.fc2 = nn.Linear(400, n_coeffs)
        self.fc3 = nn.Linear(n_coeffs, 200)
        self.fc4 = nn.Linear(200, n_coeffs)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x


class ResidualBlock3D(nn.Module):
    def __init__(self, n_filters):
        super().__init__()
        self.conv1 = nn.Conv3d(n_filters, n_filters, kernel_size=1, padding=0)
        self.bn1 = nn.BatchNorm3d(n_filters)
        self.conv2 = nn.Conv3d(n_filters, n_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(n_filters)
        self.conv3 = nn.Conv3d(n_filters, n_filters, kernel_size=3, padding=0)
        self.bn3 = nn.BatchNorm3d(n_filters)

    def forward(self, x):
        identity = x

        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if identity.shape == out.shape:
            out = out + identity

        out = F.relu(out)
        return out


class PatchCNN(nn.Module):
    """3D Patch-wise CNN for fODF estimation (proposed method)."""

    def __init__(self, n_coeffs=45, n_dense_hidden=200):
        super().__init__()
        self.n_coeffs = n_coeffs

        self.conv1 = nn.Conv3d(n_coeffs, n_coeffs, kernel_size=1, padding=0)
        self.bn1 = nn.BatchNorm3d(n_coeffs)
        self.conv2 = nn.Conv3d(n_coeffs, n_coeffs, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(n_coeffs)
        self.conv3 = nn.Conv3d(n_coeffs, n_coeffs, kernel_size=3, padding=0)
        self.bn3 = nn.BatchNorm3d(n_coeffs)

        self.dense1 = nn.Linear(n_coeffs, n_dense_hidden)
        self.dense2 = nn.Linear(n_dense_hidden, n_coeffs)

    def forward(self, x):
        # x: (B, C=45, 3, 3, 3)
        identity = x

        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        # shortcut connection: need to reduce identity spatially
        # conv3 with k=3, p=0 on 3x3x3 -> 1x1x1
        # identity is (B, C, 3, 3, 3), pool to (B, C, 1, 1, 1)
        identity_pooled = F.adaptive_avg_pool3d(identity, 1)
        out = F.relu(out + identity_pooled)

        out = out.view(out.size(0), -1)  # (B, n_coeffs)
        out = F.relu(self.dense1(out))
        out = self.dense2(out)
        return out


class PatchCNN5(nn.Module):
    """5x5x5 variant for ablation study."""

    def __init__(self, n_coeffs=45, n_dense_hidden=200):
        super().__init__()
        self.n_coeffs = n_coeffs

        self.conv1 = nn.Conv3d(n_coeffs, n_coeffs, kernel_size=1, padding=0)
        self.bn1 = nn.BatchNorm3d(n_coeffs)
        self.conv2 = nn.Conv3d(n_coeffs, n_coeffs, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm3d(n_coeffs)
        self.conv3 = nn.Conv3d(n_coeffs, n_coeffs, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm3d(n_coeffs)
        self.conv4 = nn.Conv3d(n_coeffs, n_coeffs, kernel_size=3, padding=0)
        self.bn4 = nn.BatchNorm3d(n_coeffs)
        self.conv5 = nn.Conv3d(n_coeffs, n_coeffs, kernel_size=3, padding=0)
        self.bn5 = nn.BatchNorm3d(n_coeffs)

        self.dense1 = nn.Linear(n_coeffs, n_dense_hidden)
        self.dense2 = nn.Linear(n_dense_hidden, n_coeffs)

    def forward(self, x):
        identity = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = F.relu(self.bn3(self.conv3(out)))
        out = F.relu(self.bn4(self.conv4(out)))
        out = self.bn5(self.conv5(out))

        identity_pooled = F.adaptive_avg_pool3d(identity, 1)
        out = F.relu(out + identity_pooled)

        out = out.view(out.size(0), -1)
        out = F.relu(self.dense1(out))
        out = self.dense2(out)
        return out


def build_model(config):
    model_type = config['model']['type']
    n_coeffs = config['data']['n_coeffs']
    n_dense = config['model']['n_dense']

    if model_type == 'voxelwise':
        return VoxelMLP(n_coeffs=n_coeffs)
    elif model_type == 'patchwise':
        patch_size = config['data'].get('patch_size', 3)
        if patch_size == 5:
            return PatchCNN5(n_coeffs=n_coeffs, n_dense_hidden=n_dense[0])
        return PatchCNN(n_coeffs=n_coeffs, n_dense_hidden=n_dense[0])
    else:
        raise ValueError(f"Unknown model type: {model_type}")
