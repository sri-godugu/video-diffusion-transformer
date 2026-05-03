import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_size, freq_embed_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(freq_embed_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.freq_embed_size = freq_embed_size

    @staticmethod
    def sinusoidal_embedding(t, dim):
        half = dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.sinusoidal_embedding(t, self.freq_embed_size)
        return self.mlp(t_freq)


class PatchEmbed3D(nn.Module):
    """Embed spatiotemporal video patches into tokens."""

    def __init__(self, patch_size=(1, 2, 2), in_channels=4, hidden_size=1152):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels, hidden_size,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: (B, C, T, H, W)
        x = self.proj(x)  # (B, D, T', H', W')
        B, D, T, H, W = x.shape
        x = rearrange(x, 'b d t h w -> b (t h w) d')
        return x, T, H, W


class RotaryEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)

    def forward(self, seq_len, device):
        t = torch.arange(seq_len, device=device).type_as(self.inv_freq)
        freqs = torch.einsum('i,j->ij', t, self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb[None, None, :, :]  # (1, 1, T, D)


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(q, k, rope):
    q = (q * rope.cos()) + (rotate_half(q) * rope.sin())
    k = (k * rope.cos()) + (rotate_half(k) * rope.sin())
    return q, k


class SpatiotemporalAttention(nn.Module):
    def __init__(self, hidden_size, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x, T, H, W):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # each: (B, heads, N, head_dim)

        rope = self.rope(N, x.device)
        q, k = apply_rotary_emb(q, k, rope)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(x)


class CrossAttention(nn.Module):
    def __init__(self, hidden_size, context_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(hidden_size, hidden_size, bias=False)
        self.kv = nn.Linear(context_dim, hidden_size * 2, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x, context):
        B, N, D = x.shape
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv(context).reshape(B, -1, 2, self.num_heads, self.head_dim)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(x)


class AdaLNZero(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size, 6 * hidden_size)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, c):
        c = self.linear(F.silu(c))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = c.chunk(6, dim=-1)
        return self.norm(x), shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp


class FeedForward(nn.Module):
    def __init__(self, hidden_size, mult=4):
        super().__init__()
        inner = int(hidden_size * mult)
        self.net = nn.Sequential(
            nn.Linear(hidden_size, inner),
            nn.GELU(approximate='tanh'),
            nn.Linear(inner, hidden_size),
        )

    def forward(self, x):
        return self.net(x)


class DiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, context_dim=None):
        super().__init__()
        self.adaLN = AdaLNZero(hidden_size)
        self.attn = SpatiotemporalAttention(hidden_size, num_heads)
        self.cross_attn = CrossAttention(hidden_size, context_dim, num_heads) if context_dim else None
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.ff = FeedForward(hidden_size)
        self.norm_cross = nn.LayerNorm(hidden_size) if context_dim else None

    def forward(self, x, c, T, H, W, context=None):
        x_norm, shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(x, c)
        x_norm = modulate(x_norm, shift_msa, scale_msa)
        x = x + gate_msa.unsqueeze(1) * self.attn(x_norm, T, H, W)

        if self.cross_attn is not None and context is not None:
            x = x + self.cross_attn(self.norm_cross(x), context)

        x_norm2 = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.ff(x_norm2)
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.linear = nn.Linear(hidden_size, patch_size[0] * patch_size[1] * patch_size[2] * out_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = modulate(self.norm(x), shift, scale)
        return self.linear(x)


class VideoDiT(nn.Module):
    """Spatiotemporal Diffusion Transformer for video generation."""

    def __init__(
        self,
        hidden_size=1152,
        num_heads=16,
        depth=28,
        patch_size=(1, 2, 2),
        num_frames=16,
        frame_size=256,
        in_channels=4,
        out_channels=4,
        text_embed_dim=768,
        learn_sigma=False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels * 2 if learn_sigma else out_channels
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.patch_embed = PatchEmbed3D(patch_size, in_channels, hidden_size)
        self.timestep_embed = TimestepEmbedding(hidden_size)
        self.text_proj = nn.Linear(text_embed_dim, hidden_size)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, context_dim=hidden_size)
            for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)

        self._initialize_weights()

    def _initialize_weights(self):
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.apply(_basic_init)

    def unpatchify(self, x, T, H, W):
        pt, ph, pw = self.patch_size
        x = x.reshape(x.shape[0], T, H, W, pt, ph, pw, self.out_channels)
        x = torch.einsum('bthwfgoc->bctfhgw', x)  # reorder dims
        B, C = x.shape[0], x.shape[1]
        x = x.reshape(B, C, T * pt, H * ph, W * pw)
        return x

    def forward(self, x, t, text_embeds, cfg_scale=None):
        """
        x: (B, C, T, H, W) noisy latent
        t: (B,) timestep
        text_embeds: (B, L, text_embed_dim) CLIP/T5 text features
        """
        x, T, H, W = self.patch_embed(x)
        c = self.timestep_embed(t)
        context = self.text_proj(text_embeds)

        for block in self.blocks:
            x = block(x, c, T, H, W, context=context)

        x = self.final_layer(x, c)
        x = self.unpatchify(x, T, H, W)
        return x

    def forward_with_cfg(self, x, t, text_embeds, cfg_scale=7.5):
        """Classifier-free guidance: run conditional and unconditional forward passes."""
        half = x.shape[0] // 2
        combined = torch.cat([x, x], dim=0)
        eps = self.forward(combined, t, text_embeds)
        cond_eps, uncond_eps = eps[:half], eps[half:]
        return uncond_eps + cfg_scale * (cond_eps - uncond_eps)

    @property
    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())
