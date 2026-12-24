"""One-layer transformer with no LayerNorm, following Nanda et al. (2023).

Shapes: B = batch size, T = 3 tokens (a, b, =), C = d_model = 128.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.h = n_heads
        self.d = d_model // n_heads  # size of each head
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape

        def split(z):  # (B, T, C) -> (B, heads, T, d)
            return z.view(B, T, self.h, self.d).transpose(1, 2)

        q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))

        # A dot product of d terms has a spread of about sqrt(d). Dividing by
        # that keeps the softmax from saturating, which would kill gradients.
        scores = q @ k.transpose(-2, -1) / self.d ** 0.5  # (B, heads, T, T)

        # Causal mask: a token can only look at itself and earlier tokens.
        # A score of -inf becomes a weight of exactly 0 after the softmax.
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
        scores = scores.masked_fill(mask, float("-inf"))

        out = scores.softmax(dim=-1) @ v  # (B, heads, T, d)
        return self.o(out.transpose(1, 2).reshape(B, T, C))  # join the heads


class Transformer(nn.Module):
    def __init__(self, p, d_model=128, n_heads=4, d_mlp=512):
        super().__init__()
        # p numbers plus the "=" token
        self.tok = nn.Parameter(torch.randn(p + 1, d_model) / d_model ** 0.5)
        self.pos = nn.Parameter(torch.randn(3, d_model) / d_model ** 0.5)
        self.attn = Attention(d_model, n_heads)
        self.up = nn.Linear(d_model, d_mlp)
        self.down = nn.Linear(d_mlp, d_model)
        self.unembed = nn.Linear(d_model, p, bias=False)

    def forward(self, x):
        h = self.tok[x] + self.pos  # (B, 3, C)
        h = (h + self.attn(h))[:, -1]  # only the "=" position predicts: (B, C)
        h = h + self.down(F.relu(self.up(h)))  # (B, C)
        return self.unembed(h)  # one score per possible answer: (B, p)
