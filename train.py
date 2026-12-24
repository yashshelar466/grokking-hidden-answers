import argparse
import json
import pathlib

import torch
import torch.nn.functional as F

from data import make_split
from model import Transformer


@torch.no_grad()
def evaluate(model, x, y):
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    acc = (logits.argmax(-1) == y).float().mean().item()
    return loss, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=113)
    ap.add_argument("--split", default="random",
                    choices=["random", "block", "sums"])
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--leak", type=int, default=0)
    ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_flush_denormal(True)  # avoids slow CPU steps
    torch.manual_seed(args.seed)
    data = make_split(args.p, args.split, args.frac, args.seed,
                      args.leak)
    xtr, ytr, xte, yte = [t.to(device) for t in data]

    model = Transformer(args.p).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.98), weight_decay=args.wd)
    log = []
    for step in range(args.steps + 1):
        if step % args.log_every == 0:
            trl, tra = evaluate(model, xtr, ytr)
            tel, tea = evaluate(model, xte, yte)
            log.append(dict(step=step, train_loss=trl, train_acc=tra,
                            test_loss=tel, test_acc=tea))
            if step % (10 * args.log_every) == 0:
                print(f"{step:6d}  train {tra:.3f}  test {tea:.3f}",
                      flush=True)
        loss = F.cross_entropy(model(xtr), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()

    out = pathlib.Path(args.out)
    out.mkdir(exist_ok=True)
    name = (f"{args.split}_p{args.p}_f{args.frac}_k{args.leak}"
            f"_wd{args.wd}_s{args.seed}")
    (out / f"{name}.json").write_text(
        json.dumps(dict(config=vars(args), n_train=len(ytr),
                        n_test=len(yte), log=log)))
    torch.save(model.state_dict(), out / f"{name}.pt")


if __name__ == "__main__":
    main()
