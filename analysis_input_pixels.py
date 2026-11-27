from __future__ import annotations

import argparse
import csv
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import load_npz
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent / "figures"))
import thesis_style  # noqa: E402

CONDITIONS = {
    "Fixed random (ε=20)": ("results_repro/fashion_fixprob", 500),
    "SET (end of training)": ("results_repro/fashion_set_fresh", 500),
    "SET (after final prune)": ("results_repro/fashion_set_fresh", 501),
    "Magnitude prune 125k": ("results_repro/fashion_prune_125k", 500),
    "Magnitude prune 91k": ("results_repro/fashion_prune_91k", 500),
}
PAIRS = [
    ("SET (end of training)", "Magnitude prune 125k"),
    ("SET (after final prune)", "Magnitude prune 91k"),
    ("Fixed random (ε=20)", "Magnitude prune 125k"),
    ("SET (end of training)", "Fixed random (ε=20)"),
]
RUNS = range(5)


def pixel_fanout(directory: str, epoch: int, run_id: int) -> np.ndarray:
    path = Path(directory) / f"run{run_id:03d}_epoch{epoch:04d}" / "layer0.npz"
    return np.asarray(load_npz(path).sum(axis=1)).ravel()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    if out.exists():
        raise SystemExit(f"{out} already exists; choose a new --out-dir rather than overwrite it")
    out.mkdir(parents=True)

    fanout = {label: np.array([pixel_fanout(d, e, r) for r in RUNS])
              for label, (d, e) in CONDITIONS.items()}

    rows = []
    for label, a in fanout.items():
        seeds = [spearmanr(a[i], a[j])[0] for i, j in combinations(RUNS, 2)]
        rows.append({"comparison": f"{label}: seed vs seed", "spearman_mean": np.mean(seeds),
                     "spearman_min": np.min(seeds), "spearman_max": np.max(seeds),
                     "edges_mean": a.sum(1).mean(), "pixel_cv": (a.std(1) / a.mean(1)).mean(),
                     "zero_pixels": (a == 0).sum(1).mean()})
    for x, y in PAIRS:
        same_seed = [spearmanr(fanout[x][r], fanout[y][r])[0] for r in RUNS]
        rows.append({"comparison": f"{x} vs {y} (same seed)", "spearman_mean": np.mean(same_seed),
                     "spearman_min": np.min(same_seed), "spearman_max": np.max(same_seed)})
    with open(out / "input_pixels.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['comparison']:<62} ρ = {row['spearman_mean']:.2f}")

    labels = [k for k in CONDITIONS if k != "Magnitude prune 91k"]
    thesis_style.apply()
    fig, axes = plt.subplots(1, len(labels), figsize=(thesis_style.TEXT_WIDTH, 1.75))
    for ax, label in zip(axes, labels):
        mean = fanout[label].mean(0).reshape(28, 28)
        im = ax.imshow(mean, cmap="viridis")
        ax.set_title(thesis_style.DISPLAY[label].replace(", ", ",\n", 1), fontsize=8)
        ax.axis("off")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=6.5)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out / "input_pixels.pdf")
    fig.savefig(out / "input_pixels.png", dpi=150)


if __name__ == "__main__":
    main()
