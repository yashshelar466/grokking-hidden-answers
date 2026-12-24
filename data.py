import torch


def make_split(p, split, frac, seed, leak=0):
    """Return train and test pairs for (a + b) mod p.

    split: "random" hides random pairs
           "block"  hides a square: a in A and b in B
           "sums"   hides every pair whose answer is in a chosen set,
                    except `leak` pairs per hidden answer, kept for training
    """
    g = torch.Generator().manual_seed(seed)
    a, b = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a, b = a.flatten(), b.flatten()
    y = (a + b) % p
    n_test = round((1 - frac) * p * p)

    if split == "random":
        hidden = torch.zeros(p * p, dtype=torch.bool)
        hidden[torch.randperm(p * p, generator=g)[:n_test]] = True
    elif split == "block":
        k = round(n_test ** 0.5)
        in_a = torch.zeros(p, dtype=torch.bool)
        in_b = torch.zeros(p, dtype=torch.bool)
        in_a[torch.randperm(p, generator=g)[:k]] = True
        in_b[torch.randperm(p, generator=g)[:k]] = True
        hidden = in_a[a] & in_b[b]
    elif split == "sums":
        k = round(n_test / p)
        in_y = torch.zeros(p, dtype=torch.bool)
        in_y[torch.randperm(p, generator=g)[:k]] = True
        hidden = in_y[y]
        for c in torch.where(in_y)[0]:
            idx = torch.where(y == c)[0]
            keep = idx[torch.randperm(p, generator=g)[:leak]]
            hidden[keep] = False
    else:
        raise ValueError(split)

    eq = torch.full_like(a, p)  # the "=" token has id p
    x = torch.stack([a, b, eq], dim=1)
    return x[~hidden], y[~hidden], x[hidden], y[hidden]
