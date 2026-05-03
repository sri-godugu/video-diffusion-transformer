import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class TemporalAttention(nn.Module):
    """Self-attention operating only across the time axis."""

    def __init__(self, hidden_size, num_heads, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm = nn.LayerNorm(hidden_size)
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

        self.pos_bias = nn.Embedding(512, num_heads)  # relative position bias

    def forward(self, x, T, H, W):
        # x: (B, T*H*W, D)
        B, N, D = x.shape
        x = rearrange(x, 'b (t h w) d -> (b h w) t d', t=T, h=H, w=W)
        BHW, T_, D_ = x.shape

        h = self.norm(x)
        qkv = self.qkv(h).reshape(BHW, T_, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # Add relative temporal position bias
        positions = torch.arange(T_, device=x.device)
        rel_pos = positions[:, None] - positions[None, :]  # (T, T)
        rel_pos = rel_pos.clamp(-255, 255) + 255
        bias = self.pos_bias(rel_pos).permute(2, 0, 1).unsqueeze(0)  # (1, heads, T, T)
        attn = attn + bias

        attn = self.dropout(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(BHW, T_, D_)
        out = self.proj(out)

        out = rearrange(out, '(b h w) t d -> b (t h w) d', b=B, h=H, w=W)
        return x + out


class TemporalTransformerBlock(nn.Module):
    """Transformer block operating only along the time dimension."""

    def __init__(self, hidden_size, num_heads, ff_mult=4):
        super().__init__()
        self.temporal_attn = TemporalAttention(hidden_size, num_heads)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.norm2 = nn.LayerNorm(hidden_size)
        inner = int(hidden_size * ff_mult)
        self.ff = nn.Sequential(
            nn.Linear(hidden_size, inner),
            nn.GELU(approximate='tanh'),
            nn.Linear(inner, hidden_size),
        )

    def forward(self, x, T, H, W):
        x = x + self.temporal_attn(self.norm1(x), T, H, W)
        x = x + self.ff(self.norm2(x))
        return x


class TemporalUNet(nn.Module):
    """Stack of temporal transformer blocks interspersed with spatial attention."""

    def __init__(self, hidden_size, num_heads, depth=4):
        super().__init__()
        self.blocks = nn.ModuleList([
            TemporalTransformerBlock(hidden_size, num_heads)
            for _ in range(depth)
        ])

    def forward(self, x, T, H, W):
        for block in self.blocks:
            x = block(x, T, H, W)
        return x
