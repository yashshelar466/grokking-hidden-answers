import pathlib
import subprocess
import sys

P, FRAC, WD, STEPS = 59, 0.6, 1.0, 10000
SEEDS = range(5)
LEAKS = [0, 1, 3, 5, 10, 15, 20, 30]

jobs = [("random", 0), ("block", 0)] + [("sums", k) for k in LEAKS]
for seed in SEEDS:
    for split, leak in jobs:
        name = f"{split}_p{P}_f{FRAC}_k{leak}_wd{WD}_s{seed}"
        if pathlib.Path(f"runs/{name}.json").exists():
            continue  # already done, so a restarted sweep picks up here
        print(name, flush=True)
        subprocess.run([sys.executable, "train.py", "--p", str(P),
                        "--frac", str(FRAC), "--wd", str(WD),
                        "--steps", str(STEPS), "--split", split,
                        "--leak", str(leak), "--seed", str(seed)], check=True)
