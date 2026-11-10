"""Minimal GelSight Mini depth reconstruction derived from new/gelsight/gs3drecon.py."""

import math

import numpy as np
import torch
from scipy import fftpack
from torch import nn
from torch.nn import functional as F


def poisson_dct_neumaan(gx, gy):
    gxx = 1 * (
        gx[:, list(range(1, gx.shape[1])) + [gx.shape[1] - 1]]
        - gx[:, [0] + list(range(gx.shape[1] - 1))]
    )
    gyy = 1 * (
        gy[list(range(1, gx.shape[0])) + [gx.shape[0] - 1], :]
        - gy[[0] + list(range(gx.shape[0] - 1)), :]
    )
    f = gxx + gyy
    b = np.zeros(gx.shape)
    b[0, 1:-2] = -gy[0, 1:-2]
    b[-1, 1:-2] = gy[-1, 1:-2]
    b[1:-2, 0] = -gx[1:-2, 0]
    b[1:-2, -1] = gx[1:-2, -1]
    b[0, 0] = 1 / np.sqrt(2) * (-gy[0, 0] - gx[0, 0])
    b[0, -1] = 1 / np.sqrt(2) * (-gy[0, -1] + gx[0, -1])
    b[-1, -1] = 1 / np.sqrt(2) * (gy[-1, -1] + gx[-1, -1])
    b[-1, 0] = 1 / np.sqrt(2) * (gy[-1, 0] - gx[-1, 0])
    f[0, 1:-2] = f[0, 1:-2] - b[0, 1:-2]
    f[-1, 1:-2] = f[-1, 1:-2] - b[-1, 1:-2]
    f[1:-2, 0] = f[1:-2, 0] - b[1:-2, 0]
    f[1:-2, -1] = f[1:-2, -1] - b[1:-2, -1]
    f[0, -1] = f[0, -1] - np.sqrt(2) * b[0, -1]
    f[-1, -1] = f[-1, -1] - np.sqrt(2) * b[-1, -1]
    f[-1, 0] = f[-1, 0] - np.sqrt(2) * b[-1, 0]
    f[0, 0] = f[0, 0] - np.sqrt(2) * b[0, 0]
    tt = fftpack.dct(f, norm="ortho")
    fcos = fftpack.dct(tt.T, norm="ortho").T
    x, y = np.meshgrid(range(1, f.shape[1] + 1), range(1, f.shape[0] + 1), copy=True)
    denom = 4 * (
        np.sin(0.5 * math.pi * x / f.shape[1]) ** 2 + np.sin(0.5 * math.pi * y / f.shape[0]) ** 2
    )
    f = -fcos / denom
    tt = fftpack.idct(f, norm="ortho")
    img_tt = fftpack.idct(tt.T, norm="ortho").T
    img_tt = img_tt.mean() + img_tt
    return img_tt


class RGB2NormNet(nn.Module):
    def __init__(self):
        super(RGB2NormNet, self).__init__()
        input_size = 5
        self.fc1 = nn.Linear(input_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 64)
        self.fc4 = nn.Linear(64, 2)
        self.drop_layer = nn.Dropout(p=0.05)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.drop_layer(x)
        x = F.relu(self.fc2(x))
        x = self.drop_layer(x)
        x = F.relu(self.fc3(x))
        x = self.drop_layer(x)
        x = self.fc4(x)
        return x


class DepthReconstructor:
    def __init__(self, weights, device="cpu", baseline_frames=50):
        self.device = device
        self.net = RGB2NormNet().float().to(device)
        checkpoint = torch.load(weights, map_location=device, weights_only=True)
        self.net.load_state_dict(checkpoint["state_dict"])
        self.net.eval()
        self.baseline_frames = baseline_frames
        self.reset()

    def reset(self):
        self.count = 0
        self.baseline = None

    @property
    def ready(self):
        return self.count >= self.baseline_frames

    def get_depthmap(self, frame):
        h, w = frame.shape[:2]
        coords = np.indices((h, w)).reshape(2, -1).T
        # Preserve the source implementation's integer coordinate features.
        coords[:, 0], coords[:, 1] = coords[:, 0] / h, coords[:, 1] / w
        features = np.column_stack((frame.reshape(-1, 3) / 255.0, coords))
        with torch.inference_mode():
            normals = (
                self.net(torch.from_numpy(features).float().to(self.device))
                .cpu()
                .numpy()
                .astype(np.float64)
            )
        nx, ny = normals[:, 0].reshape(h, w), normals[:, 1].reshape(h, w)
        with np.errstate(invalid="ignore"):
            nz = np.sqrt(1 - nx**2 - ny**2)
        valid = np.isfinite(nz)
        if not valid.any():
            raise RuntimeError("Depth reconstruction failed: invalid surface normals")
        nz[~valid] = nz[valid].mean()
        nz = np.maximum(nz, 1e-6)
        depth = poisson_dct_neumaan(-nx / nz, -ny / nz)
        if not np.isfinite(depth).all():
            raise RuntimeError("Depth reconstruction produced non-finite values")
        if self.baseline is None:
            self.baseline = np.zeros_like(depth)
        if not self.ready:
            self.baseline += depth / self.baseline_frames
            self.count += 1
            return None
        return depth - self.baseline
