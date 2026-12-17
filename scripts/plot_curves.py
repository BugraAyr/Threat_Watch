"""results/<model>/history.csv -> results/curves.png (loss ve acc, iki model aynı grafikte)."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent.parent / "results"
MODELS = {"baseline": "#8aa0a8", "gru": "#f2c230"}


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {k: [float(r[k]) for r in rows] for k in rows[0]}


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, title in ((axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")):
        for name, color in MODELS.items():
            h = read(RESULTS / name / "history.csv")
            ax.plot(h["epoch"], h[f"train_{key}"], color=color, ls="--", label=f"{name} train")
            ax.plot(h["epoch"], h[f"val_{key}"], color=color, ls="-", label=f"{name} val")
        ax.set_title(title); ax.set_xlabel("epoch"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout()
    out = RESULTS / "curves.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
