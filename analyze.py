import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

folder = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
fig_dir = pathlib.Path("figures")
fig_dir.mkdir(exist_ok=True)
runs = {f.stem: json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))}


def first_step(log, key, level=0.99):
    return next((r["step"] for r in log if r[key] >= level), None)


# 1. summary table, plus one curve and one frequency plot per run
for name, run in runs.items():
    log = run["log"]
    print(f"{name:42s} fit {str(first_step(log, 'train_acc')):>6s}"
          f"  grok {str(first_step(log, 'test_acc')):>6s}"
          f"  final test {log[-1]['test_acc']:.3f}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.5))
    steps = [max(r["step"], 1) for r in log]
    left.plot(steps, [r["train_acc"] for r in log], label="train")
    left.plot(steps, [r["test_acc"] for r in log], label="hidden")
    left.set(xscale="log", xlabel="step", ylabel="accuracy")
    left.legend()

    p = run["config"]["p"]
    emb = torch.load(folder / f"{name}.pt", map_location="cpu")["tok"][:p]
    power = torch.fft.rfft(emb, dim=0).abs().pow(2).sum(1)[1:]
    right.bar(range(1, len(power) + 1), power / power.sum())
    right.set(xlabel="frequency k", ylabel="share of embedding power")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}.png", dpi=150)
    plt.close(fig)

# 2. the main figure: hidden accuracy against pairs kept per answer
points = {}
for run in runs.values():
    c = run["config"]
    if c["split"] == "sums":
        points.setdefault(c["leak"], []).append(run["log"][-1]["test_acc"])
if points:
    ks = sorted(points)
    mean = np.array([np.mean(points[k]) for k in ks])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, mean, marker="o")
    for k in ks:
        ax.scatter([k] * len(points[k]), points[k], color="gray", s=12)
    ax.set(xlabel="training pairs kept per hidden answer",
           ylabel="accuracy on hidden pairs", ylim=(-0.05, 1.05))
    fig.tight_layout()
    fig.savefig(fig_dir / "leak_curve.png", dpi=150)
