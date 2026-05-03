import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv3D(nn.Module):
    """Time-causal 3D convolution: no future frames leak into past."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        kt = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
        ks = kernel_size if isinstance(kernel_size, int) else kernel_size[1]
        self.time_pad = kt - 1
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride)

    def forward(self, x):
        # Pad only the time dimension on the left (causal)
        x = F.pad(x, (0, 0, 0, 0, self.time_pad, 0))
        return self.conv(x)


class ResBlock3D(nn.Module):
    def __init__(self, channels, dropout=0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return x + h


class Downsample3D(nn.Module):
    def __init__(self, channels, temporal=False):
        super().__init__()
        stride = (2, 2, 2) if temporal else (1, 2, 2)
        self.conv = nn.Conv3d(channels, channels, 3, stride=stride, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample3D(nn.Module):
    def __init__(self, channels, temporal=False):
        super().__init__()
        self.temporal = temporal
        self.conv = nn.Conv3d(channels, channels, 3, padding=1)

    def forward(self, x):
        scale = (2, 2, 2) if self.temporal else (1, 2, 2)
        x = F.interpolate(x, scale_factor=scale, mode='nearest')
        return self.conv(x)


class VideoEncoder(nn.Module):
    """Encodes video to latent space with 4x temporal, 8x spatial compression."""

    def __init__(self, in_channels=3, latent_channels=4, base_channels=128):
        super().__init__()
        ch = base_channels
        self.conv_in = nn.Conv3d(in_channels, ch, 3, padding=1)

        self.down_blocks = nn.ModuleList([
            nn.Sequential(ResBlock3D(ch), ResBlock3D(ch), Downsample3D(ch)),           # 2x spatial
            nn.Sequential(ResBlock3D(ch * 2), ResBlock3D(ch * 2), Downsample3D(ch * 2)),  # 2x spatial
            nn.Sequential(ResBlock3D(ch * 4), ResBlock3D(ch * 4), Downsample3D(ch * 4)),  # 2x spatial
            nn.Sequential(ResBlock3D(ch * 4), ResBlock3D(ch * 4), Downsample3D(ch * 4, temporal=True)),  # 4x temporal
        ])
        self.channel_projs = nn.ModuleList([
            nn.Conv3d(ch, ch * 2, 1),
            nn.Conv3d(ch * 2, ch * 4, 1),
            nn.Identity(),
            nn.Identity(),
        ])

        self.mid = nn.Sequential(ResBlock3D(ch * 4), ResBlock3D(ch * 4))
        self.norm_out = nn.GroupNorm(32, ch * 4)
        self.conv_out = nn.Conv3d(ch * 4, latent_channels * 2, 3, padding=1)  # mean + logvar

    def forward(self, x):
        x = self.conv_in(x)
        for block, proj in zip(self.down_blocks, self.channel_projs):
            x = block(x)
            x = proj(x)
        x = self.mid(x)
        x = self.conv_out(F.silu(self.norm_out(x)))
        return x.chunk(2, dim=1)  # mean, logvar


class VideoDecoder(nn.Module):
    """Decodes latents back to video frames."""

    def __init__(self, out_channels=3, latent_channels=4, base_channels=128):
        super().__init__()
        ch = base_channels
        self.conv_in = nn.Conv3d(latent_channels, ch * 4, 3, padding=1)
        self.mid = nn.Sequential(ResBlock3D(ch * 4), ResBlock3D(ch * 4))

        self.up_blocks = nn.ModuleList([
            nn.Sequential(Upsample3D(ch * 4, temporal=True), ResBlock3D(ch * 4), ResBlock3D(ch * 4)),
            nn.Sequential(Upsample3D(ch * 4), ResBlock3D(ch * 4), ResBlock3D(ch * 4)),
            nn.Sequential(Upsample3D(ch * 2), ResBlock3D(ch * 2), ResBlock3D(ch * 2)),
            nn.Sequential(Upsample3D(ch), ResBlock3D(ch), ResBlock3D(ch)),
        ])
        self.channel_projs = nn.ModuleList([
            nn.Identity(),
            nn.Conv3d(ch * 4, ch * 2, 1),
            nn.Conv3d(ch * 2, ch, 1),
            nn.Identity(),
        ])

        self.norm_out = nn.GroupNorm(32, ch)
        self.conv_out = nn.Conv3d(ch, out_channels, 3, padding=1)

    def forward(self, z):
        x = self.conv_in(z)
        x = self.mid(x)
        for block, proj in zip(self.up_blocks, self.channel_projs):
            x = block(x)
            x = proj(x)
        x = self.conv_out(F.silu(self.norm_out(x)))
        return torch.tanh(x)


class VideoVAE(nn.Module):
    """Video Variational Autoencoder with KL regularization."""

    def __init__(self, in_channels=3, latent_channels=4, base_channels=128):
        super().__init__()
        self.encoder = VideoEncoder(in_channels, latent_channels, base_channels)
        self.decoder = VideoDecoder(in_channels, latent_channels, base_channels)
        self.scale_factor = 0.18215

    def encode(self, x):
        mean, logvar = self.encoder(x)
        logvar = torch.clamp(logvar, -30.0, 20.0)
        return mean, logvar

    def reparameterize(self, mean, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def decode(self, z):
        z = z / self.scale_factor
        return self.decoder(z)

    def forward(self, x):
        mean, logvar = self.encode(x)
        z = self.reparameterize(mean, logvar)
        recon = self.decode(z * self.scale_factor)
        return recon, mean, logvar

    def kl_loss(self, mean, logvar):
        return -0.5 * torch.mean(1 + logvar - mean.pow(2) - logvar.exp())

    @torch.no_grad()
    def encode_video(self, x):
        mean, _ = self.encode(x)
        return mean * self.scale_factor
