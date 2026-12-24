"""One-layer transformer, no LayerNorm. TODO: write this yourself.

B = batch size, T = 3 tokens (a, b, =).

Step               What it does                                      Output shape
Embed              look up each token, add a learned position vector B, 3, 128
Q, K, V            three linear maps, each split into 4 heads of 32  B, 4, 3, 32
Scores             Q @ K^T / sqrt(32), mask the future, softmax      B, 4, 3, 3
Attention output   scores @ V, join heads, linear map, add to input  B, 3, 128
Keep last token    only the "=" position predicts                    B, 128
MLP                128 -> 512, ReLU, 512 -> 128, add to input        B, 128
Unembed            one score per possible answer                     B, p

The other files rely on these names:
  Transformer(p)   the whole model; model(x) takes (B, 3) token ids
  model.attn       the attention layer, WITHOUT the residual add
  model.tok        nn.Parameter of shape (p + 1, 128), the token embeddings
  model.unembed    nn.Linear(128, p, bias=False)

Check it with: python test_setup.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        raise NotImplementedError("write Attention.__init__")

    def forward(self, x):
        raise NotImplementedError("write Attention.forward")


class Transformer(nn.Module):
    def __init__(self, p, d_model=128, n_heads=4, d_mlp=512):
        super().__init__()
        raise NotImplementedError("write Transformer.__init__")

    def forward(self, x):
        raise NotImplementedError("write Transformer.forward")
