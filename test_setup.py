import torch

from data import make_split
from model import Transformer

p = 59
for split, leak in [("random", 0), ("block", 0), ("sums", 0), ("sums", 3)]:
    xtr, ytr, xte, yte = make_split(p, split, 0.6, 0, leak)
    train = {tuple(r) for r in xtr.tolist()}
    test = {tuple(r) for r in xte.tolist()}
    assert not train & test, "a pair is in both sets"
    assert len(train) + len(test) == p * p, "a pair is missing"
    assert ((xtr[:, 0] + xtr[:, 1]) % p == ytr).all()
    if split == "sums":
        for c in yte.unique():
            assert (ytr == c).sum() == leak

model = Transformer(p)
logits = model(xtr[:8])
assert logits.shape == (8, p)

# the causal mask: changing "b" must not affect position 0 of attention
h = torch.randn(1, 3, 128)
h2 = h.clone()
h2[:, 1] += 1.0
a, a2 = model.attn(h), model.attn(h2)
assert torch.allclose(a[:, 0], a2[:, 0])
assert not torch.allclose(a[:, 1], a2[:, 1])
print("all checks passed")
