import pytest
import torch
from src.models.dit import VideoDiT, PatchEmbed3D, DiTBlock
from src.models.vae import VideoVAE
from src.diffusion.schedule import NoiseScheduler


def test_patch_embed_shape():
    embed = PatchEmbed3D(patch_size=(1, 2, 2), in_channels=4, hidden_size=256)
    x = torch.randn(2, 4, 8, 32, 32)
    out, T, H, W = embed(x)
    assert out.shape == (2, T * H * W, 256)
    assert T == 8 and H == 16 and W == 16


def test_dit_forward():
    model = VideoDiT(hidden_size=256, num_heads=4, depth=2, patch_size=(1, 2, 2),
                     in_channels=4, text_embed_dim=128)
    x = torch.randn(2, 4, 4, 16, 16)
    t = torch.randint(0, 1000, (2,))
    text = torch.randn(2, 10, 128)
    out = model(x, t, text)
    assert out.shape == x.shape


def test_vae_encode_decode():
    vae = VideoVAE()
    x = torch.randn(1, 3, 8, 64, 64)
    mean, logvar = vae.encode(x)
    z = vae.reparameterize(mean, logvar)
    recon = vae.decode(z * vae.scale_factor)
    assert recon.shape == x.shape


def test_noise_scheduler():
    scheduler = NoiseScheduler(num_timesteps=1000, schedule='cosine')
    x_start = torch.randn(2, 4, 4, 8, 8)
    t = torch.randint(0, 1000, (2,))
    noise = torch.randn_like(x_start)
    x_noisy = scheduler.q_sample(x_start, t, noise)
    assert x_noisy.shape == x_start.shape
    target = scheduler.get_target(x_start, noise, t)
    assert target.shape == x_start.shape


def test_cfg_forward():
    model = VideoDiT(hidden_size=256, num_heads=4, depth=2, patch_size=(1, 2, 2),
                     in_channels=4, text_embed_dim=128)
    x = torch.randn(4, 4, 4, 16, 16)  # doubled for CFG
    t = torch.randint(0, 1000, (4,))
    text = torch.randn(4, 10, 128)
    out = model(x, t, text)
    assert out.shape == x.shape
