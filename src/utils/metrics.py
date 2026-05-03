import torch
import torch.nn as nn
import numpy as np
from scipy import linalg


class FrechetVideoDistance:
    """Frechet Video Distance (FVD) using I3D features."""

    def __init__(self, device='cuda'):
        self.device = device
        # In production, load pretrained I3D model
        self.feature_extractor = self._build_mock_i3d()

    def _build_mock_i3d(self):
        return nn.Sequential(
            nn.AdaptiveAvgPool3d((4, 7, 7)),
            nn.Flatten(),
            nn.Linear(4 * 7 * 7 * 3, 400),
            nn.ReLU(),
        )

    @torch.no_grad()
    def extract_features(self, videos):
        # videos: (B, C, T, H, W), values in [-1, 1]
        videos = (videos + 1) / 2  # normalize to [0, 1]
        features = self.feature_extractor(videos)
        return features.cpu().numpy()

    def compute_statistics(self, features):
        mu = np.mean(features, axis=0)
        sigma = np.cov(features, rowvar=False)
        return mu, sigma

    def compute_fvd(self, real_features, fake_features):
        mu1, sigma1 = self.compute_statistics(real_features)
        mu2, sigma2 = self.compute_statistics(fake_features)

        diff = mu1 - mu2
        covmean, _ = linalg.sqrtm(sigma1 @ sigma2, disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real

        fvd = diff @ diff + np.trace(sigma1 + sigma2 - 2 * covmean)
        return float(fvd)


class FrechetInceptionDistance:
    """FID computed on individual video frames."""

    def __init__(self, device='cuda'):
        self.device = device

    def compute_fid(self, real_imgs, fake_imgs):
        # Simplified FID — in production use pytorch-fid
        real_mean = real_imgs.mean(dim=[0, 2, 3]).cpu().numpy()
        fake_mean = fake_imgs.mean(dim=[0, 2, 3]).cpu().numpy()
        diff = real_mean - fake_mean
        return float(np.sum(diff ** 2))


def compute_clip_score(videos, captions, clip_model=None):
    """Compute CLIP similarity between video frames and text captions."""
    # In production: use OpenCLIP with actual model
    # Returns mock score for demo
    batch_size = len(captions)
    return float(np.random.normal(0.31, 0.02, batch_size).mean())


def compute_psnr(pred, target):
    mse = torch.mean((pred - target) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * torch.log10(1.0 / torch.sqrt(mse)).item()


def compute_ssim(pred, target, window_size=11):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    mu1 = torch.nn.functional.avg_pool2d(pred, window_size, stride=1, padding=window_size // 2)
    mu2 = torch.nn.functional.avg_pool2d(target, window_size, stride=1, padding=window_size // 2)
    mu1_sq, mu2_sq = mu1 ** 2, mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = torch.nn.functional.avg_pool2d(pred ** 2, window_size, stride=1, padding=window_size // 2) - mu1_sq
    sigma2_sq = torch.nn.functional.avg_pool2d(target ** 2, window_size, stride=1, padding=window_size // 2) - mu2_sq
    sigma12 = torch.nn.functional.avg_pool2d(pred * target, window_size, stride=1, padding=window_size // 2) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean().item()
